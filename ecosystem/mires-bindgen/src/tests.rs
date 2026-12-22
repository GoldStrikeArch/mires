use super::*;

/// Parses the full generated Rust file with `syn::parse_file` AND recursively parses the
/// contents of every `js_bindings! { ... }` block using the exact `js_bindings!` grammar so
/// tests guarantee 100% valid Rust and macro syntax.
fn assert_valid_generated_rust(code: &str) {
    let file = syn::parse_file(code)
        .unwrap_or_else(|err| panic!("generated Rust failed `syn::parse_file`: {err}\n\n{code}"));
    validate_items(&file.items, code);
}

fn validate_items(items: &[syn::Item], full_code: &str) {
    for item in items {
        match item {
            syn::Item::Macro(item_macro) if item_macro.mac.path.is_ident("js_bindings") => {
                syn::parse2::<BindingsSyntaxCheck>(item_macro.mac.tokens.clone()).unwrap_or_else(
                    |err| panic!("invalid `js_bindings!` inner syntax: {err}\n\n{full_code}"),
                );
            }
            syn::Item::Macro(item_macro)
                if item_macro
                    .mac
                    .path
                    .segments
                    .last()
                    .is_some_and(|s| s.ident == "extern_components") =>
            {
                syn::parse2::<ExternComponentsSyntaxCheck>(item_macro.mac.tokens.clone())
                    .unwrap_or_else(|err| {
                        panic!("invalid `extern_components!` inner syntax: {err}\n\n{full_code}")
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
                    let syn::Fields::Named(named) = &item_struct.fields else {
                        panic!(
                            "#[js_interface] struct `{}` must have named fields\n\n{full_code}",
                            item_struct.ident
                        );
                    };
                    for field in &named.named {
                        assert_no_empty_js_rename(
                            &field.attrs,
                            &format!(
                                "#[js_interface] field `{}.{}`",
                                item_struct.ident,
                                field
                                    .ident
                                    .as_ref()
                                    .map_or_else(String::new, ToString::to_string)
                            ),
                            full_code,
                        );
                    }
                }
            }
            syn::Item::Enum(item_enum) => {
                for variant in &item_enum.variants {
                    if !matches!(variant.fields, syn::Fields::Unit) {
                        assert_no_empty_js_rename(
                            &variant.attrs,
                            &format!(
                                "non-unit enum variant `{}::{}`",
                                item_enum.ident, variant.ident
                            ),
                            full_code,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn assert_no_empty_js_rename(attrs: &[syn::Attribute], context: &str, full_code: &str) {
    for attr in attrs {
        if !attr.path().is_ident("js") {
            continue;
        }
        let tokens = match &attr.meta {
            syn::Meta::List(list) => list.tokens.to_string(),
            _ => continue,
        };
        assert!(
            !tokens.contains(r#"rename = """#),
            "{context} emitted invalid empty `#[js(rename = \"\")]`\n\n{full_code}"
        );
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

/// Minimal `syn::parse::Parse` mirror of `mires-react-macro`'s `extern_components!` grammar.
struct ExternComponentsSyntaxCheck;

impl syn::parse::Parse for ExternComponentsSyntaxCheck {
    fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        while input.peek(syn::Ident) && input.peek2(syn::Token![=]) {
            let key: syn::Ident = input.parse()?;
            if key != "module" && key != "rename_props" {
                return Err(syn::Error::new(
                    key.span(),
                    "expected `module = \"..\";` or `rename_props = \"..\";`",
                ));
            }
            let _ = input.parse::<syn::Token![=]>()?;
            let _ = input.parse::<syn::LitStr>()?;
            let _ = input.parse::<syn::Token![;]>()?;
        }
        while !input.is_empty() {
            let _attrs = input.call(syn::Attribute::parse_outer)?;
            let _vis: syn::Visibility = input.parse()?;
            let sig: syn::Signature = input.parse()?;
            if sig
                .generics
                .params
                .iter()
                .any(|p| matches!(p, syn::GenericParam::Lifetime(_)))
            {
                return Err(syn::Error::new(
                    sig.ident.span(),
                    "`extern_components!` does not support lifetime parameters",
                ));
            }
            for input_arg in &sig.inputs {
                if let syn::FnArg::Typed(pat_ty) = input_arg {
                    for attr in &pat_ty.attrs {
                        if attr.path().is_ident("js") {
                            if let syn::Meta::List(list) = &attr.meta {
                                if list.tokens.to_string().contains(r#"rename = """#) {
                                    return Err(syn::Error::new(
                                        sig.ident.span(),
                                        "`extern_components!` parameter must not emit empty `#[js(rename = \"\")]`",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            let _ = input.parse::<syn::Token![;]>()?;
        }
        Ok(Self)
    }
}

#[test]
fn include_retains_named_types_in_inlined_arrays_and_repeated_unions() {
    let out = generate_from_dts(
        "export interface Row { name: string }
         export type Rows = Row[];
         export interface Selection { index: number }
         export interface Data { rows: Rows; selected: Selection | Selection }
         export function read(): Data;",
        &BindgenOptions {
            include: vec!["read".to_owned()],
            ..Default::default()
        },
    )
    .unwrap();
    for expected in [
        "pub struct Row {",
        "pub struct Selection {",
        "pub rows: JsArray<Row>",
        "pub selected: Selection",
    ] {
        assert!(
            out.code.contains(expected),
            "missing {expected} in {}",
            out.code
        );
    }
}

#[test]
fn reports_unresolved_react_prop_types_on_the_selected_surface() {
    let out = generate_from_dts(
        r#"import * as React from "react";
           export declare const Action: React.FC<{ variant?: MissingUnion<"a" | "b"> }>;
           export declare const Other: React.FC<{ hidden: MissingType }>;"#,
        &BindgenOptions {
            use_mires_react: true,
            include: vec!["Action".to_owned()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.stats.degraded_types, 1);
    assert!(out
        .warnings
        .iter()
        .any(|w| w.contains("Action.variant") && w.contains("MissingUnion")));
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
            use_mires_react: false,
            emit_header: true,
            source_name: Some("chart.js/dist/types/index.d.ts".to_owned()),
            follow_imports: true,
            ts_resolve: true,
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
    assert!(
        out.code.contains(
            "#[derive(Clone, Copy, Debug, PartialEq, Eq, ToJs, FromJs)]\npub enum ChartType"
        ) && out.code.contains(r#"#[js(rename = "bar")]"#)
            && out.code.contains("Bar,")
            && out.code.contains(r#"#[js(rename = "doughnut")]"#)
            && out.code.contains("Doughnut,"),
        "{}",
        out.code
    );
    assert!(out.code.contains("pub r#type: JsString,"), "{}", out.code);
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
        out.code.contains(
            "#[js(extends = BaseWidget)]\n    pub type Chart<TType = JsString, TData = JsArray<f64>>;"
        ),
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
            type_aliases: 0,
            enums: 1,
            components: 0,
            degraded_types: 0,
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
                .contains("pub fn use_(extensions: &[MarkedOptions]);"),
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

fn make_temp_test_dir(tag: &str) -> PathBuf {
    let unique = format!(
        "mires-bindgen-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn multi_file_imports_reexports_aliases_namespaces_and_scope_isolation() {
    let root = make_temp_test_dir("multifile");
    let pkg_dir = root.join("node_modules").join("multi-kit");
    let dist = pkg_dir.join("dist");
    std::fs::create_dir_all(&dist).expect("create dist dir");

    std::fs::write(
        pkg_dir.join("package.json"),
        r#"{
            "name": "multi-kit",
            "version": "1.0.0",
            "type": "module",
            "exports": {
                ".": {
                    "import": {
                        "types": "./dist/index.d.mts",
                        "default": "./dist/index.mjs"
                    }
                },
                "./extra": {
                    "types": "./dist/extra.d.ts",
                    "default": "./dist/extra.js"
                }
            }
        }"#,
    )
    .expect("write package.json");

    std::fs::write(
        dist.join("index.d.mts"),
        r#"
            import type { InternalOpts, InternalHandle } from "./internal.js";
            import { RenamedHelper as LocalHelper } from "./helpers.js";
            export * from "./types.js";
            export { buildThing as createThing } from "./builder.js";
            export * as MathOps from "./math.js";
            export function launch(opts: InternalOpts, helper: LocalHelper): InternalHandle;
        "#,
    )
    .expect("write index.d.mts");

    std::fs::write(
        dist.join("internal.d.ts"),
        r#"
            export interface DeepConfig { retries: number; }
            export interface InternalOpts { secret: string; nested: DeepConfig; }
            export class InternalHandle {
                constructor();
                value(): number;
                static createInternal(): InternalHandle;
            }
            export function internalOnlyFn(): void;
            export const INTERNAL_SECRET: number;
        "#,
    )
    .expect("write internal.d.ts");

    std::fs::write(
        dist.join("types.d.ts"),
        r#"
            export type Mode = "fast" | "safe";
            export interface Widget { id: string; mode: Mode; }
        "#,
    )
    .expect("write types.d.ts");

    std::fs::write(
        dist.join("helpers.d.ts"),
        r#"
            export interface RenamedHelper { label: string; }
            export function unusedHelperFn(): void;
        "#,
    )
    .expect("write helpers.d.ts");

    std::fs::write(
        dist.join("builder.d.ts"),
        r#"
            export function buildThing(name: string): string;
            export function hiddenBuilderHelper(): void;
        "#,
    )
    .expect("write builder.d.ts");

    std::fs::write(
        dist.join("math.d.ts"),
        r#"
            export function add(a: number, b: number): number;
        "#,
    )
    .expect("write math.d.ts");

    std::fs::write(
        dist.join("extra.d.ts"),
        r#"
            export function extraPing(): boolean;
        "#,
    )
    .expect("write extra.d.ts");

    // 1. Resolve bare package specifier from nested subdirectory.
    let nested_cwd = root.join("apps").join("web");
    std::fs::create_dir_all(&nested_cwd).expect("create nested cwd");
    let entry = resolve_entry_point_from("multi-kit", &nested_cwd).expect("resolve bare package");
    assert_eq!(entry.inferred_module.as_deref(), Some("multi-kit"));
    assert!(entry.dts_path.ends_with("dist/index.d.mts"));

    // 2. Resolve subpath export.
    let sub_entry =
        resolve_entry_point_from("multi-kit/extra", &nested_cwd).expect("resolve subpath export");
    assert_eq!(
        sub_entry.inferred_module.as_deref(),
        Some("multi-kit/extra")
    );
    assert!(sub_entry.dts_path.ends_with("dist/extra.d.ts"));

    // 3. Resolve package directory directly.
    let dir_entry =
        resolve_entry_point_from(pkg_dir.to_str().unwrap(), &root).expect("resolve package dir");
    assert_eq!(dir_entry.inferred_module.as_deref(), Some("multi-kit"));
    assert!(dir_entry.dts_path.ends_with("dist/index.d.mts"));

    // 4. Multi-file generation with follow_imports = true.
    let out = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: entry.inferred_module.clone(),
            emit_header: true,
            follow_imports: true,
            ..BindgenOptions::default()
        },
    )
    .expect("multi-file bindgen succeeds");
    assert_valid_generated_rust(&out.code);

    for expected in [
        r#"module = "multi-kit";"#,
        "pub enum Mode",
        "pub struct Widget",
        "pub struct InternalOpts",
        "pub struct DeepConfig",
        "pub struct RenamedHelper",
        "pub type LocalHelper = RenamedHelper;",
        "pub type InternalHandle;",
        "pub fn value(&self) -> f64;",
        r#"#[js(call = "createThing")]"#,
        "pub fn create_thing(name: &str) -> JsString;",
        "pub mod math_ops {",
        r#"#[js(call = "MathOps.add")]"#,
        "pub fn add(a: f64, b: f64) -> f64;",
        "pub fn launch(opts: InternalOpts, helper: LocalHelper) -> InternalHandle;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // Internal-only functions, constants, and non-exported class constructors/statics must NOT leak!
    for forbidden in [
        "internal_only_fn",
        "internal_secret",
        "unused_helper_fn",
        "hidden_builder_helper",
        "create_internal",
        "#[js(constructor)]",
    ] {
        assert!(
            !out.code.contains(forbidden),
            "unexpected internal symbol `{forbidden}` leaked into entry module:\n{}",
            out.code
        );
    }

    // 5. Single-file mode (`follow_imports: false` / `--no-follow`) does NOT pull sibling files.
    let no_follow = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: entry.inferred_module.clone(),
            follow_imports: false,
            ..BindgenOptions::default()
        },
    )
    .expect("single-file mode succeeds");
    assert_valid_generated_rust(&no_follow.code);
    assert!(
        no_follow.code.contains("pub fn launch("),
        "{}",
        no_follow.code
    );
    assert!(
        !no_follow.code.contains("pub enum Mode"),
        "{}",
        no_follow.code
    );
    assert!(
        !no_follow.code.contains("pub struct InternalOpts"),
        "{}",
        no_follow.code
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn multi_file_cycles_triple_slash_and_definitely_typed_lookup() {
    let root = make_temp_test_dir("cycles");
    let dt_pkg = root.join("node_modules").join("@types").join("acme__graph");
    std::fs::create_dir_all(&dt_pkg).expect("create @types dir");
    std::fs::write(
        dt_pkg.join("package.json"),
        r#"{ "name": "@types/acme__graph", "types": "index.d.ts" }"#,
    )
    .expect("write package.json");
    std::fs::write(
        dt_pkg.join("ambient.d.ts"),
        "export declare function ambientPing(): boolean;\n",
    )
    .expect("write ambient.d.ts");
    std::fs::write(
        dt_pkg.join("index.d.ts"),
        r#"
            /// <reference path="./ambient.d.ts" />
            import type { NodeB } from "./b.js";
            export * from "./b.js";
            export interface NodeA { b?: NodeB; }
        "#,
    )
    .expect("write index.d.ts");
    std::fs::write(
        dt_pkg.join("b.d.ts"),
        r#"
            import type { NodeA } from "./index.js";
            export * from "./index.js";
            export interface NodeB { a?: NodeA; }
        "#,
    )
    .expect("write b.d.ts");

    let cwd = root.join("work").join("nested");
    std::fs::create_dir_all(&cwd).expect("create cwd");

    let (entry, out) = generate_from_entry_in(
        "@acme/graph",
        &cwd,
        &BindgenOptions {
            module: Some("@acme/graph".to_owned()),
            emit_header: true,
            follow_imports: true,
            ..BindgenOptions::default()
        },
    )
    .expect("cyclic @types package resolves and generates cleanly");

    assert_eq!(entry.inferred_module.as_deref(), Some("@acme/graph"));
    assert_valid_generated_rust(&out.code);
    assert!(out.code.contains("pub struct NodeA"), "{}", out.code);
    assert!(out.code.contains("pub struct NodeB"), "{}", out.code);
    assert!(
        out.code.contains("pub fn ambient_ping() -> bool;"),
        "{}",
        out.code
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn parser_hardening_rollup_infer_this_asserts_tuples_negatives_and_paired_ctor() {
    let dts = r#"
        type MakeAsync<Function_> = Function_ extends (
            this: infer This,
            ...parameters: infer Arguments
        ) => infer Return
            ? (this: This, ...parameters: Arguments) => Return | Promise<Return>
            : never;

        type ConstrainedInfer<T> = T extends Array<infer U extends string | number> ? U : never;
        type IndexedTypeof = typeof RawData[Key];

        export type EventPattern = `on${string}` | "click";
        export type SignedStep = -1 | -0.5 | 0 | 1;
        export type LabeledTuple = readonly [name: string, count?: number, ...rest: boolean[]];

        export function assertPresent(v: unknown): asserts v;
        export function assertString(v: unknown): asserts v is string;
        export function isString(v: unknown): v is string;
        export function bindClick(this: unknown, cb: (this: unknown, x: number) => void): void;

        export interface Box {
            readonly size: number;
            label(): string;
        }
        export interface BoxConstructor {
            new (size: number): Box;
            readonly prototype: Box;
            fromLabel(name: string): Box;
        }
        export declare const Box: BoxConstructor;

        export interface Pair {
            left: number;
        }
        export declare var Pair: {
            new (left: number): Pair;
            zero(): Pair;
        };
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("hardened".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("hardened syntax parses cleanly");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("pub type EventPattern = JsString;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub type SignedStep = f64;"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("pub type LabeledTuple = JsArray<JsValue>;"),
        "{}",
        out.code
    );
    // `asserts x` and `asserts x is T` return void (`()`), while `x is T` returns `bool`.
    assert!(
        out.code.contains("pub fn assert_present(v: JsValue);")
            && out.code.contains("pub fn assert_string(v: JsValue);")
            && out.code.contains("pub fn is_string(v: JsValue) -> bool;"),
        "{}",
        out.code
    );
    // `this` parameter stripped from both function and callback signature.
    assert!(
        out.code
            .contains("pub fn bind_click(cb: JsFn<(f64,), ()>);"),
        "{}",
        out.code
    );
    // Paired `interface Box` + `declare const Box: BoxConstructor` promoted to class with ctor + static.
    assert!(
        out.code.contains("pub type Box;")
            && out.code.contains("pub fn new(size: f64) -> Self;")
            && out.code.contains(r#"#[js(static_method = "fromLabel")]"#)
            && out.code.contains("pub fn from_label(name: &str) -> Self;")
            && !out.code.contains("pub struct Box {"),
        "{}",
        out.code
    );
    // Paired `interface Pair` + inline constructor object promoted cleanly.
    assert!(
        out.code.contains("pub type Pair;")
            && out.code.contains("pub fn new(left: f64) -> Self;")
            && out.code.contains(r#"#[js(static_method = "zero")]"#),
        "{}",
        out.code
    );
}

#[test]
fn named_string_literal_union_enums_and_variant_sanitization() {
    let dts = r#"
        export type ChartType = 'line' | 'bar' | 'pie';
        export type Order = 'pre' | 'post' | null;
        export type WeirdMode = "2d" | "line-chart" | "" | "type" | "a-b" | "a_b" | "Self" | "*";
        export type OpenString = 'auto' | string;
        export type BrandedString = 'auto' | (string & {});

        export interface PlotConfig {
            kind: ChartType;
            order?: Order;
            align?: 'left' | 'right';
            open: OpenString;
            branded: BrandedString;
        }

        export function setChart(kind: ChartType): Order;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("enums-pkg".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("string-literal union enums succeed");

    assert_valid_generated_rust(&out.code);
    for expected in [
        "#[derive(Clone, Copy, Debug, PartialEq, Eq, ToJs, FromJs)]\npub enum ChartType {",
        r#"#[js(rename = "line")]"#,
        "Line,",
        "pub const fn as_str(self) -> &'static str",
        "pub fn from_js_str(value: &str) -> ::core::option::Option<Self>",
        "pub enum Order {",
        "Pre,",
        "Post,",
        "pub enum WeirdMode {",
        "V2d,",
        "LineChart,",
        "Empty,",
        "Type,",
        "AB,",
        "AB2,",
        "Self_,",
        "Star,",
        // Mixed unions stay JsString aliases (not enums).
        "pub type OpenString = JsString;",
        "pub type BrandedString = JsString;",
        // Nullable string-union enum return attaches `#[js(nullable, ...)]`, while enum param
        // is wired directly via an inline typed wrapper around the private raw binding.
        r#"#[js(nullable, call = "setChart")]"#,
        "fn __mires_raw_set_chart(kind: &str) -> Option<JsString>;",
        "pub fn set_chart(kind: ChartType) -> Option<JsString>",
        "__mires_raw_set_chart(kind.as_str())",
        // Anonymous inline union stays `Option<JsString>` with no synthetic enum.
        "pub align: Option<JsString>,",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
    assert_eq!(out.stats.enums, 3);
}

#[test]
fn local_utility_type_expansion_partial_required_readonly_pick_omit() {
    let dts = r#"
        export interface BaseOpts {
            id: string;
        }

        export interface WidgetOptions extends BaseOpts {
            readonly name: string;
            count?: number;
            secret: string;
            onDone?(ok: boolean): void;
        }

        export type PartialWidget = Partial<WidgetOptions>;
        export type RequiredWidget = Required<WidgetOptions>;
        export type ReadonlyWidget = Readonly<WidgetOptions>;
        export type PickedWidget = Pick<WidgetOptions, "id" | "name">;
        export type OmittedWidget = Omit<WidgetOptions, "secret" | "onDone">;
        export type RefinedWidget = Omit<WidgetOptions, "count" | "secret" | "onDone"> & {
            count: string;
        };
        export type UnknownPartial = Partial<SomeExternalType>;

        export function updateInline(patch: Partial<WidgetOptions>): void;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("utils-pkg".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("utility type expansion succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("pub struct PartialWidget {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct RequiredWidget {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct ReadonlyWidget {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct PickedWidget {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct OmittedWidget {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct RefinedWidget {"),
        "{}",
        out.code
    );
    // Unknown target falls back cleanly to `JsObject`.
    assert!(
        out.code.contains("pub type UnknownPartial = JsObject;"),
        "{}",
        out.code
    );
    // Inline `Partial<WidgetOptions>` stays clean `JsObject`.
    assert!(
        out.code.contains("pub fn update_inline(patch: JsObject);"),
        "{}",
        out.code
    );

    // Verify PickedWidget only has `id` and `name`.
    let picked_start = out.code.find("pub struct PickedWidget {").unwrap();
    let picked_end = out.code[picked_start..].find("}\n").unwrap() + picked_start;
    let picked_block = &out.code[picked_start..picked_end];
    assert!(picked_block.contains("pub id: JsString,"), "{picked_block}");
    assert!(
        picked_block.contains("pub name: JsString,"),
        "{picked_block}"
    );
    assert!(!picked_block.contains("secret"), "{picked_block}");
    assert!(!picked_block.contains("count"), "{picked_block}");

    // Verify OmittedWidget dropped `secret` and `on_done`.
    let omitted_start = out.code.find("pub struct OmittedWidget {").unwrap();
    let omitted_end = out.code[omitted_start..].find("}\n").unwrap() + omitted_start;
    let omitted_block = &out.code[omitted_start..omitted_end];
    assert!(
        omitted_block.contains("pub id: JsString,"),
        "{omitted_block}"
    );
    assert!(
        omitted_block.contains("pub count: Option<f64>,"),
        "{omitted_block}"
    );
    assert!(!omitted_block.contains("secret"), "{omitted_block}");
    assert!(!omitted_block.contains("on_done"), "{omitted_block}");

    // Verify PartialWidget made required fields optional.
    let partial_start = out.code.find("pub struct PartialWidget {").unwrap();
    let partial_end = out.code[partial_start..].find("}\n").unwrap() + partial_start;
    let partial_block = &out.code[partial_start..partial_end];
    assert!(
        partial_block.contains("pub id: Option<JsString>,")
            && partial_block.contains("pub name: Option<JsString>,"),
        "{partial_block}"
    );

    // Verify RequiredWidget made `count` non-optional.
    let req_start = out.code.find("pub struct RequiredWidget {").unwrap();
    let req_end = out.code[req_start..].find("}\n").unwrap() + req_start;
    let req_block = &out.code[req_start..req_end];
    assert!(req_block.contains("pub count: f64,"), "{req_block}");

    // Verify ReadonlyWidget has no `mutable` attribute.
    let ro_start = out.code.find("pub struct ReadonlyWidget {").unwrap();
    let ro_end = out.code[ro_start..].find("}\n").unwrap() + ro_start;
    let ro_block = &out.code[ro_start..ro_end];
    assert!(!ro_block.contains("mutable"), "{ro_block}");

    // Verify RefinedWidget replaced `count` with `JsString`.
    let ref_start = out.code.find("pub struct RefinedWidget {").unwrap();
    let ref_end = out.code[ref_start..].find("}\n").unwrap() + ref_start;
    let ref_block = &out.code[ref_start..ref_end];
    assert!(ref_block.contains("pub count: JsString,"), "{ref_block}");
}

#[test]
fn compile_hygiene_unused_alias_generics_prelude_shadowing_and_cycles() {
    let dts = r#"
        export class Option {
            name?: string;
        }
        export type Unused<T, U> = T extends string ? number : boolean;
        export type PartialUsed<A, B> = B[];
        export type LoopA = LoopB;
        export type LoopB = LoopA;
        export interface Req { url: string; }
        export interface ReqBuilder { tag: string; }
        export class GenericBox<Option, Default> {
            get(key?: string): Option;
        }
        export function make(x: PartialUsed<string, number>, y: Unused<string, boolean>): Option | null;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("hygiene".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("hygiene test succeeds");

    assert_valid_generated_rust(&out.code);
    // `Option` shadowed -> `::core::option::Option<...>` emitted!
    assert!(
        out.code.contains("::core::option::Option<JsString>")
            && out.code.contains("::core::option::Option<Option>"),
        "{}",
        out.code
    );
    // Unused generic params pruned from `pub type` aliases.
    assert!(
        out.code.contains("pub type Unused = JsValue;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub type PartialUsed<B> = JsArray<B>;")
            && out.code.contains("x: PartialUsed<f64>, y: Unused"),
        "{}",
        out.code
    );
    // Cyclic alias broken cleanly.
    assert!(
        out.code.contains("pub type LoopA = JsValue;")
            || out.code.contains("pub type LoopB = JsValue;"),
        "{}",
        out.code
    );
    // `ReqBuilder` disambiguated so it doesn't collide with `#[js_interface] Req`'s `ReqBuilder`.
    assert!(
        out.code.contains("pub struct ReqBuilder_ {"),
        "{}",
        out.code
    );
    // Prelude-colliding generic type params renamed safely.
    assert!(
        out.code.contains("pub type GenericBox<TOption, TDefault>;"),
        "{}",
        out.code
    );
}

#[test]
fn real_node_modules_packages_parse_and_emit_valid_rust() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repository root");
    if !workspace_root.join("node_modules").is_dir() {
        return;
    }

    for spec in [
        "marked",
        "minisearch",
        "minisearch/SearchableMap",
        "fflate",
        "rollup",
        "terser",
        "acorn",
    ] {
        let (entry, out) = generate_from_entry_in(
            spec,
            workspace_root,
            &BindgenOptions {
                module: Some(spec.to_owned()),
                emit_header: true,
                follow_imports: true,
                ..BindgenOptions::default()
            },
        )
        .unwrap_or_else(|err| panic!("failed to generate bindings for `{spec}`: {err}"));

        assert_eq!(entry.inferred_module.as_deref(), Some(spec));
        assert_valid_generated_rust(&out.code);
        assert!(
            !out.code.trim().is_empty(),
            "expected non-empty output for `{spec}`"
        );
    }
}

#[test]
fn move_consumed_pipeline_stages_match_generate_from_dts() {
    let dts = r#"
        export interface Opts {
            retries?: number;
        }
        export function run(opts?: Opts, ...args: string[]): boolean;
        export default run;
    "#;
    let options = BindgenOptions {
        module: Some("demo-pkg".to_owned()),
        emit_header: true,
        ..BindgenOptions::default()
    };

    let parsed = ParsedDtsFile::parse_str(dts).expect("parse_str");
    assert!(parsed.warnings().is_empty());
    let resolved = parsed.resolve_single();
    assert!(resolved.warnings().is_empty());
    let indexed = resolved.index(&options);
    assert!(indexed.warnings().is_empty());
    let staged_out = indexed.emit();

    let direct_out = generate_from_dts(dts, &options).expect("generate_from_dts");
    assert_eq!(staged_out.code, direct_out.code);
    assert_eq!(staged_out.stats, direct_out.stats);
    assert_valid_generated_rust(&staged_out.code);
    assert!(staged_out.code.contains("call = \"default\""));
}

#[test]
fn react_mode_emits_extern_components_for_fc_forward_ref_memo_and_jsx_functions() {
    let dts = r#"
        export type ButtonVariant = "contained" | "outlined" | "text";

        export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
            label: string;
            variant?: ButtonVariant;
            "aria-label"?: string;
            key?: string;
            build?: boolean;
            onClick?: React.MouseEventHandler<HTMLButtonElement>;
            onSelect?: (value: string) => void;
            onClose?: () => void;
            icon?: React.ReactElement;
            header?: React.ReactNode;
        }

        /** Primary Material button component. */
        export const Button: React.ForwardRefExoticComponent<
            ButtonProps & React.RefAttributes<HTMLButtonElement>
        >;

        export interface CardProps {
            title: string;
            style?: React.CSSProperties;
            children?: React.ReactNode;
        }

        export const Card: React.MemoExoticComponent<React.FC<CardProps>>;

        export function Badge(props: { count: number; label?: string }): JSX.Element | null;

        export const Divider: React.ComponentType;

        export interface DialogProps {
            open: boolean;
            onOpenChange?: (open: boolean) => void;
        }

        export interface TriggerProps {
            asChild?: boolean;
            children?: React.ReactNode;
        }

        export const Dialog: React.FC<DialogProps> & {
            Trigger: React.FC<TriggerProps>;
        };

        export default function DefaultToast(props: React.PropsWithChildren<{ message: string }>): React.ReactElement;

        /** Non-component lowercase helper must stay in `js_bindings!`. */
        export function renderHelper(text: string): React.ReactNode;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@acme/ui".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("mires_react::extern_components! {"),
        "{}",
        out.code
    );
    assert!(out.code.contains(r#"module = "@acme/ui";"#), "{}", out.code);

    // ForwardRefExoticComponent<ButtonProps & RefAttributes<...>> with #[props(html = "button")] mixin,
    // direct enum prop `ButtonVariant`, and explicit prop renames.
    assert!(
        out.code.contains(
            "/// Primary Material button component.\n    #[props(html = \"button\")]\n    pub fn Button("
        ),
        "{}",
        out.code
    );
    assert!(out.code.contains("label: String,"), "{}", out.code);
    assert!(
        out.code.contains("variant: Option<ButtonVariant>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("impl mires_react::IntoPropValue for ButtonVariant"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains(r#"#[js(rename = "aria-label")]"#)
            && out.code.contains("aria_label: Option<String>,"),
        "{}",
        out.code
    );
    // `key` must be skipped; `build` must be renamed so it doesn't collide with builder::build.
    assert!(!out.code.contains("\n        key:"), "{}", out.code);
    assert!(
        out.code.contains(r#"#[js(rename = "build")]"#)
            && out.code.contains("build_prop: Option<bool>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("on_click: Option<mires_react::Callback<mires_react::MouseEvent>>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("on_select: Option<mires_react::Callback<String>>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("on_close: Option<mires_react::Callback<()>>,"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("icon: Option<mires_react::Element>,"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("header: Option<mires_react::ReactNode>,"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("style: Option<mires_react::Style>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("children: Option<mires_react::ReactNode>,"),
        "{}",
        out.code
    );

    // MemoExoticComponent<React.FC<CardProps>>
    assert!(out.code.contains("pub fn Card("), "{}", out.code);
    assert!(out.code.contains("title: String,"), "{}", out.code);

    // JSX-returning function component + empty-props ComponentType
    assert!(out.code.contains("pub fn Badge("), "{}", out.code);
    assert!(out.code.contains("count: f64,"), "{}", out.code);
    assert!(out.code.contains("pub fn Divider();"), "{}", out.code);

    // Compound component `Dialog` + `Dialog.Trigger`
    assert!(out.code.contains("pub fn Dialog("), "{}", out.code);
    assert!(
        out.code
            .contains("on_open_change: Option<mires_react::Callback<bool>>,"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains(r#"#[js(name = "Dialog.Trigger")]"#)
            && out.code.contains("pub fn DialogTrigger("),
        "{}",
        out.code
    );

    // Default export function component with `PropsWithChildren<...>`
    assert!(
        out.code
            .contains("#[js(default)]\n    pub fn DefaultToast(")
            && out.code.contains("message: String,"),
        "{}",
        out.code
    );

    // Lowercase helper stays in `js_bindings!` with `mires_react::ReactNode` return type.
    assert!(
        out.code.contains(r#"#[js(call = "renderHelper")]"#)
            && out
                .code
                .contains("pub fn render_helper(text: &str) -> mires_react::ReactNode;"),
        "{}",
        out.code
    );

    // Button, Card, Badge, Divider, Dialog, DialogTrigger, DefaultToast = 7 components.
    assert_eq!(out.stats.components, 7);
    assert_eq!(out.stats.functions, 1);
    assert_eq!(out.stats.constants, 0);
}

#[test]
fn react_mode_handles_class_components_utility_props_and_namespace_components() {
    let dts = r#"
        export interface BaseFieldProps {
            name: string;
            secret: string;
            onChange?: React.ChangeEventHandler<HTMLInputElement>;
            onKeyDown?: React.KeyboardEventHandler<HTMLInputElement>;
            onFocus?: React.FocusEventHandler<HTMLInputElement>;
            onSubmit?: React.FormEventHandler<HTMLFormElement>;
        }

        export type PublicFieldProps = Omit<BaseFieldProps, "secret"> & {
            placeholder?: string;
        };

        export class LegacyInput extends React.Component<PublicFieldProps, { value: string }> {
            render(): React.ReactNode;
        }

        export declare namespace Popover {
            export interface ContentProps {
                sideOffset?: number;
                children?: React.ReactNode;
            }
            export const Content: React.FC<ContentProps>;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@acme/forms".to_owned()),
            use_mires_react: true,
            use_mires_web: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react utility/namespace bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(out.code.contains("pub fn LegacyInput("), "{}", out.code);
    assert!(out.code.contains("name: String,"), "{}", out.code);
    assert!(
        out.code.contains("placeholder: Option<String>,"),
        "{}",
        out.code
    );
    // `secret` was omitted by `Omit<BaseFieldProps, "secret">` from LegacyInput.
    let legacy_section = out
        .code
        .split("pub fn LegacyInput(")
        .nth(1)
        .expect("LegacyInput section");
    assert!(!legacy_section.contains("secret:"), "{legacy_section}");
    assert!(
        legacy_section
            .contains("on_change: Option<mires_react::Callback<mires_react::ChangeEvent>>,"),
        "{legacy_section}"
    );
    assert!(
        legacy_section
            .contains("on_key_down: Option<mires_react::Callback<mires_react::KeyboardEvent>>,"),
        "{legacy_section}"
    );
    assert!(
        legacy_section
            .contains("on_focus: Option<mires_react::Callback<mires_react::FocusEvent>>,"),
        "{legacy_section}"
    );
    assert!(
        legacy_section
            .contains("on_submit: Option<mires_react::Callback<mires_react::FormEvent>>,"),
        "{legacy_section}"
    );
    // Namespace-scoped component uses dotted JS path `Popover.Content`.
    assert!(
        out.code.contains(r#"#[js(name = "Popover.Content")]"#)
            && out.code.contains("pub fn Content(")
            && out.code.contains("side_offset: Option<f64>,"),
        "{}",
        out.code
    );
    assert_eq!(out.stats.components, 2);
    assert_eq!(out.stats.classes, 0);
}

#[test]
fn react_ecosystem_radix_bivariance_primitive_props_and_typeof_enum() {
    let dts = r#"
        import * as React from "react";
        declare const Primitive: {
            button: React.ForwardRefExoticComponent<React.ComponentPropsWithoutRef<"button">>;
            div: React.ForwardRefExoticComponent<React.ComponentPropsWithoutRef<"div">>;
        };
        declare const ActivationMode: {
            readonly Automatic: "automatic";
            readonly Manual: "manual";
        };
        export type ActivationMode = (typeof ActivationMode)[keyof typeof ActivationMode];

        type PrimitiveButtonProps = React.ComponentPropsWithoutRef<typeof Primitive.button>;
        export interface DialogProps {
            children?: React.ReactNode | undefined;
            open?: boolean | undefined;
            onOpenChange?: {
                bivarianceHack(open: boolean): void;
            }["bivarianceHack"] | undefined;
            activationMode?: ActivationMode | undefined;
        }
        export declare const Dialog: React.FC<DialogProps>;

        export interface DialogTriggerProps extends PrimitiveButtonProps {
            asChild?: boolean | undefined;
        }
        export declare const DialogTrigger: React.ForwardRefExoticComponent<
            DialogTriggerProps & React.RefAttributes<HTMLButtonElement>
        >;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@radix-ui/react-dialog".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("radix-style bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(out.code.contains("pub enum ActivationMode"), "{}", out.code);
    assert!(out.code.contains("Automatic,"), "{}", out.code);
    assert!(out.code.contains("Manual,"), "{}", out.code);
    assert!(
        out.code
            .contains("on_open_change: Option<mires_react::Callback<bool>>,"),
        "bivarianceHack indexed access should map to Callback<bool>:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("activation_mode: Option<ActivationMode>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[props(html = \"button\")]\n    pub fn DialogTrigger("),
        "{}",
        out.code
    );
    let trigger = out
        .code
        .split("pub fn DialogTrigger(")
        .nth(1)
        .expect("DialogTrigger section");
    assert!(trigger.contains("as_child: Option<bool>,"), "{trigger}");
}

#[test]
fn react_ecosystem_mui_overridable_polymorphic_and_string_union_algebra() {
    let dts = r#"
        import * as React from "react";
        type DistributiveOmit<T, K extends keyof any> = T extends any ? Omit<T, K> : never;
        type Overwrite<T, U> = DistributiveOmit<T, keyof U> & U;
        type GenerateStringUnion<T> = Extract<
            { [Key in keyof T]: true extends T[Key] ? Key : never }[keyof T],
            string
        >;
        type OverridableStringUnion<T extends string, U = {}> = GenerateStringUnion<
            Overwrite<Record<T, true>, U>
        >;
        export interface OverridableTypeMap {
            props: {};
            defaultComponent: React.ElementType;
        }
        export interface CommonProps {
            className?: string | undefined;
            style?: React.CSSProperties | undefined;
        }
        export type BaseProps<M extends OverridableTypeMap> = M["props"] & CommonProps;
        export type OverrideProps<M extends OverridableTypeMap, C extends React.ElementType> =
            BaseProps<M> & DistributiveOmit<React.ComponentPropsWithRef<C>, keyof BaseProps<M>>;
        export type DefaultComponentProps<M extends OverridableTypeMap> =
            BaseProps<M> & DistributiveOmit<React.ComponentPropsWithRef<M["defaultComponent"]>, keyof BaseProps<M>>;
        export interface OverridableComponent<M extends OverridableTypeMap> {
            <C extends React.ElementType>(props: { component: C } & OverrideProps<M, C>): React.JSX.Element | null;
            (props: DefaultComponentProps<M>): React.JSX.Element | null;
        }

        export interface ButtonPropsVariantOverrides {}
        export interface ButtonOwnProps {
            children?: React.ReactNode;
            disabled?: boolean | undefined;
            variant?: OverridableStringUnion<"text" | "outlined" | "contained", ButtonPropsVariantOverrides> | undefined;
            startIcon?: React.ReactNode;
        }
        export interface ButtonTypeMap<P = {}, D extends React.ElementType = "button"> {
            props: P & ButtonOwnProps;
            defaultComponent: D;
        }
        export type ExtendButtonBase<M extends OverridableTypeMap> =
            ((props: { href: string } & OverrideProps<M, "a">) => React.JSX.Element)
            & OverridableComponent<M>;

        export declare const ActionButton: ExtendButtonBase<ButtonTypeMap>;

        export interface PolymorphicBoxProps<C extends React.ElementType = "div"> {
            as?: C;
            padding?: number;
        }
        export declare function PolymorphicBox<C extends React.ElementType = "div">(
            props: PolymorphicBoxProps<C> & Omit<React.ComponentPropsWithoutRef<C>, keyof PolymorphicBoxProps<C>>
        ): React.JSX.Element;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@mui/material".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("mui-style bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code
            .contains("#[props(html = \"a\", html = \"button\")]\n    pub fn ActionButton("),
        "{}",
        out.code
    );
    let btn = out
        .code
        .split("pub fn ActionButton(")
        .nth(1)
        .expect("ActionButton section")
        .split(");")
        .next()
        .expect("ActionButton params");
    assert!(btn.contains("href: Option<String>,"), "{btn}");
    assert!(btn.contains("component: Option<JsValue>,"), "{btn}");
    assert!(btn.contains("disabled: Option<bool>,"), "{btn}");
    assert!(btn.contains("style: Option<mires_react::Style>,"), "{btn}");
    assert!(
        btn.contains("/// Allowed values: `\"contained\"` | `\"outlined\"` | `\"text\"`")
            && btn.contains("variant: Option<String>,"),
        "OverridableStringUnion should resolve to String with allowed values doc:\n{btn}"
    );

    assert!(
        out.code
            .contains("#[props(html)]\n    pub fn PolymorphicBox("),
        "{}",
        out.code
    );
    let poly = out
        .code
        .split("pub fn PolymorphicBox(")
        .nth(1)
        .expect("PolymorphicBox section")
        .split(");")
        .next()
        .expect("PolymorphicBox params");
    assert!(poly.contains("r#as: Option<String>,"), "{poly}");
    assert!(poly.contains("padding: Option<f64>,"), "{poly}");
}

#[test]
fn react_ecosystem_tanstack_generics_unions_overloads_and_lucide_svg() {
    let dts = r#"
        import * as React from "react";
        export type FlexRenderProps<TData, TValue = unknown> =
            | { cell: TValue; header?: never; footer?: never }
            | { header: TData; cell?: never; footer?: never }
            | { footer: TData; cell?: never; header?: never };
        export declare function FlexRender<TData, TValue = unknown>(
            props: FlexRenderProps<TData, TValue>
        ): string | number | bigint | boolean | Iterable<React.ReactNode> | Promise<React.ReactNode> | JSX.Element | null | undefined;

        export declare function Subscribe<TSource>(props: {
            source: TSource;
            selector?: undefined;
            children: React.ReactNode;
        }): ReturnType<React.FunctionComponent>;
        export declare function Subscribe<TSource, TSelected>(props: {
            source: TSource;
            selector: (state: TSource) => TSelected;
            children: React.ReactNode;
        }): ReturnType<React.FunctionComponent>;

        export interface IconProps extends Omit<React.SVGProps<SVGSVGElement>, "ref"> {
            size?: string | number;
            absoluteStrokeWidth?: boolean;
        }
        export declare const CheckIcon: React.ForwardRefExoticComponent<IconProps & React.RefAttributes<SVGSVGElement>>;
        export declare const UnusedIcon: React.ForwardRefExoticComponent<IconProps & React.RefAttributes<SVGSVGElement>>;
        export declare const icons: { CheckIcon: typeof CheckIcon; UnusedIcon: typeof UnusedIcon };
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ui-suite".to_owned()),
            include: vec![
                "FlexRender".to_owned(),
                "Subscribe".to_owned(),
                "CheckIcon".to_owned(),
            ],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tanstack + lucide bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.warnings.is_empty(),
        "filtered-out `typeof` icons must not emit spurious warnings: {:?}",
        out.warnings
    );
    assert_eq!(out.stats.components, 3, "{}", out.code);

    // Defaulted `TValue = unknown` is substituted to `JsValue`, keeping only non-defaulted `TData`.
    let flex = out
        .code
        .split("pub fn FlexRender<TData>(")
        .nth(1)
        .expect("FlexRender<TData>")
        .split(");")
        .next()
        .expect("FlexRender params");
    assert!(flex.contains("cell: Option<JsValue>,"), "{flex}");
    assert!(flex.contains("header: Option<TData>,"), "{flex}");
    assert!(flex.contains("footer: Option<TData>,"), "{flex}");

    let sub = out
        .code
        .split("pub fn Subscribe<TSource, TSelected>(")
        .nth(1)
        .expect("Subscribe<TSource, TSelected>")
        .split(");")
        .next()
        .expect("Subscribe params");
    assert!(sub.contains("source: TSource,"), "{sub}");
    assert!(
        sub.contains("selector: Option<JsFn<(TSource,), TSelected>>,"),
        "{sub}"
    );
    assert!(sub.contains("children: mires_react::ReactNode,"), "{sub}");

    assert!(
        out.code.contains("#[props(svg)]\n    pub fn CheckIcon("),
        "{}",
        out.code
    );
    let icon = out
        .code
        .split("pub fn CheckIcon(")
        .nth(1)
        .expect("CheckIcon")
        .split(");")
        .next()
        .expect("CheckIcon params");
    assert!(
        icon.contains("size: Option<mires_react::NumOrStr>,"),
        "{icon}"
    );
    assert!(
        icon.contains("absolute_stroke_width: Option<bool>,"),
        "{icon}"
    );
}

#[test]
fn warns_when_react_components_emitted_without_react_flag() {
    let dts = r#"
        import * as React from "react";
        export declare const FancyButton: React.FC<{ label: string }>;
        export declare function Badge(props: { count: number }): React.JSX.Element;
    "#;
    let without_react = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ui-kit".to_owned()),
            use_mires_react: false,
            ..BindgenOptions::default()
        },
    )
    .expect("generate without --react");
    assert!(
        without_react
            .warnings
            .iter()
            .any(|w| w.contains("2 React component export(s)") && w.contains("--react")),
        "expected --react suggestion warning, got: {:?}",
        without_react.warnings
    );

    let with_react = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ui-kit".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("generate with --react");
    assert!(
        !with_react.warnings.iter().any(|w| w.contains("--react")),
        "should not emit --react hint when --react is enabled: {:?}",
        with_react.warnings
    );
}

#[test]
fn react_ecosystem_aliased_imports_let_components_and_typeof_cycles() {
    let dts = r#"
        import * as React$1 from "react";
        import * as react_jsx_runtime from "react/jsx-runtime";
        import { type PointerEvent as ReactPointerEvent } from "react";

        // Pattern 1: inline `import("react").*` return types and `ReactNode | ReactNode[]`
        export type ControllerProps = {
            name: string;
            disabled?: boolean;
            render: (arg: { value: string }) => import("react").ReactElement;
        };
        export declare const Controller: (props: ControllerProps) => import("react").ReactElement;
        export declare const Watch: (props: { names: string[]; children?: import("react").ReactNode }) => import("react").ReactNode | import("react").ReactNode[];

        // Pattern 2: bundler-aliased `React$1` / `react_jsx_runtime` + destructured props
        export interface BrowserRouterProps {
            basename?: string;
            children?: React$1.ReactNode;
        }
        export declare function BrowserRouter({ basename, children }: BrowserRouterProps): React$1.JSX.Element;
        export declare const AnimatePresence: ({ mode, children }: React$1.PropsWithChildren<{ mode?: "sync" | "wait" }>) => react_jsx_runtime.JSX.Element | null;
        export declare function handlePointer(ev: ReactPointerEvent): void;

        // Pattern 3: `export declare let` + inherited call-signature interface + render-prop `children` union
        interface BaseTitleComponent {
            <TTag extends React$1.ElementType = "h2">(props: {
                as?: TTag;
                children?: React$1.ReactNode | ((bag: { open: boolean }) => React$1.ReactElement);
            }): React$1.JSX.Element;
        }
        interface DialogTitleComponent extends BaseTitleComponent {}
        export declare let DialogTitle: DialogTitleComponent;

        // Pattern 4: self-referential `typeof` export alias + empty sibling namespace
        declare function animateTarget(duration: number): void;
        declare const animateTargetWithPlayback: typeof animateTarget;
        export { animateTargetWithPlayback as animateTarget };
        export declare namespace EmptyNs {}
        export declare namespace LiveNs {
            export type EasingName = "linear" | "easeIn";
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("react-patterns".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react patterns bindgen succeeds without stack overflow");

    assert_valid_generated_rust(&out.code);
    assert!(out.code.contains("pub fn Controller("), "{}", out.code);
    assert!(out.code.contains("pub fn Watch("), "{}", out.code);
    assert!(out.code.contains("pub fn BrowserRouter("), "{}", out.code);
    assert!(out.code.contains("pub fn AnimatePresence("), "{}", out.code);
    assert!(out.code.contains("pub fn DialogTitle("), "{}", out.code);

    // Render-prop union `children` degrades cleanly to `Option<mires_react::ReactNode>` for `rsx!`.
    let dialog_title = out
        .code
        .split("pub fn DialogTitle(")
        .nth(1)
        .expect("DialogTitle")
        .split(");")
        .next()
        .expect("DialogTitle params");
    assert!(
        dialog_title.contains("children: Option<mires_react::ReactNode>,"),
        "{dialog_title}"
    );

    // Aliased React event type normalizes through `React.PointerEvent` -> `mires_react::MouseEvent`.
    assert!(
        out.code
            .contains("pub fn handle_pointer(ev: mires_react::MouseEvent);"),
        "{}",
        out.code
    );

    // Empty namespace must not be emitted or imported via `use super::empty_ns`.
    assert!(
        !out.code.contains("empty_ns"),
        "empty namespace must not appear in sibling `use super::{{...}}`:\n{}",
        out.code
    );
    assert!(out.code.contains("pub mod live_ns"), "{}", out.code);
}

#[test]
fn bare_package_reexport_resolves_node_modules_dependency() {
    let root = make_temp_test_dir("bare-reexport");
    let write_rel = |rel: &str, body: &str| {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(p, body).expect("write test file");
    };
    write_rel(
        "node_modules/inner-ui/package.json",
        r#"{
            "name": "inner-ui",
            "exports": {
                ".": { "types": "./dist/index.d.ts" },
                "./extra": { "types": "./dist/extra.d.ts" }
            }
        }"#,
    );
    write_rel(
        "node_modules/inner-ui/dist/index.d.ts",
        r#"
            import * as React$1 from "react";
            export interface MotionBoxProps {
                animate?: boolean;
                children?: React$1.ReactNode;
            }
            export declare function MotionBox(props: MotionBoxProps): React$1.JSX.Element;
        "#,
    );
    write_rel(
        "node_modules/inner-ui/dist/extra.d.ts",
        r#"
            import * as React from "react";
            export declare const ExtraBadge: React.FC<{ count: number }>;
        "#,
    );
    write_rel(
        "node_modules/wrapper-ui/package.json",
        r#"{
            "name": "wrapper-ui",
            "exports": {
                "./react": { "types": "./dist/react.d.ts" }
            }
        }"#,
    );
    write_rel(
        "node_modules/wrapper-ui/dist/react.d.ts",
        r#"
            export * from "inner-ui";
            export { ExtraBadge } from "inner-ui/extra";
        "#,
    );

    let entry =
        resolve_entry_point_from("wrapper-ui/react", &root).expect("resolve wrapper-ui/react");
    assert_eq!(entry.inferred_module.as_deref(), Some("wrapper-ui/react"));

    let out = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: entry.inferred_module,
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("generate wrapper-ui/react bindings");

    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains(r#"module = "wrapper-ui/react";"#),
        "{}",
        out.code
    );
    assert!(out.code.contains("pub fn MotionBox("), "{}", out.code);
    assert!(out.code.contains("pub fn ExtraBadge("), "{}", out.code);
    assert_eq!(out.stats.components, 2);
}

#[test]
fn react_aliases_callable_interfaces_ref_num_or_str_include_pruning_and_sibling_npm_imports() {
    // 1. Aliased React imports (`React$1`, custom `R`), callable interface (`NavigateFunction`),
    //    `RefAttributes`, `string | number` -> `NumOrStr`, unused-type pruning on `--include`,
    //    and filename-prefixed warnings.
    let dts = r#"
        import * as React$1 from "react";
        import * as R from "react";

        export interface ThemeOverrides { accordion: UnusedAccordionProps; }
        export interface UnusedAccordionProps { expanded?: boolean; }
        export interface ButtonTypeMap { theme?: ThemeOverrides; }
        export interface LinkProps {
            to: string;
            size?: string | number;
            replace?: boolean;
        }
        export declare const Link: React$1.ForwardRefExoticComponent<LinkProps & React$1.RefAttributes<HTMLAnchorElement>>;
        export declare const CustomBadge: R.FC<{ label: string; count?: number | string }>;

        export interface NavigateOptions { replace?: boolean; }
        export interface NavigateFunction {
            (to: string, options?: NavigateOptions): void;
            (delta: number): void;
        }
        export declare function useNavigate(): NavigateFunction;
        export declare const Button: React$1.FC<{
            label: string;
            extra?: ButtonTypeMap["unknown_key"];
        }>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("router-ui".to_owned()),
            include: vec![
                "Link".to_owned(),
                "CustomBadge".to_owned(),
                "useNavigate".to_owned(),
                "Button".to_owned(),
            ],
            use_mires_react: true,
            use_mires_web: true,
            source_name: Some("router-ui.d.ts".to_owned()),
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    assert_eq!(out.stats.components, 3, "{}", out.code);
    assert!(out.code.contains("pub fn Link("), "{}", out.code);
    assert!(
        out.code.contains("size: Option<mires_react::NumOrStr>,"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("r#ref: Option<mires_react::NodeRef<mires_web::Element>>,")
            || out.code.contains("r#ref: Option<mires_react::NodeRef>,"),
        "{}",
        out.code
    );
    assert!(out.code.contains("pub fn CustomBadge("), "{}", out.code);
    assert!(
        out.code.contains("count: Option<mires_react::NumOrStr>,"),
        "{}",
        out.code
    );
    // Callable interface lowers to `pub type NavigateFunction = JsFn<...>;` instead of empty struct.
    assert!(
        out.code.contains("pub type NavigateFunction = JsFn<"),
        "{}",
        out.code
    );
    assert!(
        !out.code.contains("pub struct NavigateFunction"),
        "{}",
        out.code
    );
    // Unused supporting interfaces (`ThemeOverrides`, `UnusedAccordionProps`, `ButtonTypeMap`) pruned!
    assert!(
        !out.code.contains("pub struct ThemeOverrides"),
        "{}",
        out.code
    );
    assert!(
        !out.code.contains("pub struct UnusedAccordionProps"),
        "{}",
        out.code
    );
    assert!(
        !out.code.contains("pub struct ButtonTypeMap"),
        "{}",
        out.code
    );
    // Warnings include the source `.d.ts` filename and record degraded_types.
    assert!(
        out.warnings
            .iter()
            .any(|w| w.starts_with("router-ui.d.ts:")),
        "warnings should name the source file: {:?}",
        out.warnings
    );
    assert!(out.stats.degraded_types >= 1);

    // 2. Non-re-exported bare sibling npm import (`@radix-ui/react-primitive`) resolves `asChild`.
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("mires-bindgen-sibling-{unique}"));
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@radix-ui/react-primitive/package.json",
        r#"{"name": "@radix-ui/react-primitive", "types": "dist/index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@radix-ui/react-primitive/dist/index.d.ts",
        r#"
            import * as React from "react";
            export type PrimitiveButtonProps = React.ComponentPropsWithoutRef<"button"> & {
                asChild?: boolean;
            };
        "#,
    );
    write_rel(
        "node_modules/@radix-ui/react-dialog/package.json",
        r#"{"name": "@radix-ui/react-dialog", "types": "dist/index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@radix-ui/react-dialog/dist/index.d.ts",
        r#"
            import * as React from "react";
            import type { PrimitiveButtonProps } from "@radix-ui/react-primitive";
            export interface DialogTriggerProps extends PrimitiveButtonProps {
                customTitle?: string;
            }
            export declare const Trigger: React.ForwardRefExoticComponent<
                DialogTriggerProps & React.RefAttributes<HTMLButtonElement>
            >;
        "#,
    );

    let entry = resolve_entry_point_from("@radix-ui/react-dialog", &root)
        .expect("resolve @radix-ui/react-dialog");
    let radix_out = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: entry.inferred_module,
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("generate radix dialog");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&radix_out.code);
    assert!(
        radix_out.code.contains("#[props(html = \"button\")]"),
        "expected button HTML props mixin from sibling @radix-ui/react-primitive:\n{}",
        radix_out.code
    );
    assert!(
        radix_out.code.contains("as_child: Option<bool>,"),
        "expected inherited `asChild` from sibling @radix-ui/react-primitive:\n{}",
        radix_out.code
    );
}

#[test]
fn compound_default_namespace_bundles_recursive_depth_and_generic_components() {
    let dts = r#"
        import * as React from "react";

        // 1. `export default` with compound subcomponents + depth > 1 (`Form.Field.Label`)
        declare const Form: React.FC<{ onSubmit?: () => void }> & {
            Item: React.FC<{ name: string; label?: string }>;
            Field: React.FC<{ id?: string }> & {
                Label: React.FC<React.LabelHTMLAttributes<HTMLLabelElement> & { required?: boolean }>;
            };
        };
        export default Form;

        // 2. Non-callable namespace-object component bundle (`Dialog = { Root, Trigger }`)
        export declare const Dialog: {
            Root: React.FC<{ open?: boolean; onOpenChange?: (open: boolean) => void }>;
            Trigger: React.ForwardRefExoticComponent<
                React.ButtonHTMLAttributes<HTMLButtonElement> & { asChild?: boolean }
            >;
        };

        // 3. Framer Motion style lowercase tag bundle (`motion.div`, `motion.button`)
        type MotionProps = { initial?: unknown; animate?: unknown };
        export declare const motion: {
            div: React.FC<React.HTMLAttributes<HTMLDivElement> & MotionProps>;
            button: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement> & MotionProps>;
        };

        // 4. Generic external component preserving `<T>`
        export interface TableProps<T> {
            rows: T[];
            onSelect?: (row: T) => void;
        }
        export declare function Table<T>(props: TableProps<T>): React.JSX.Element;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("compound-kit".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("compound + generic bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    for expected in [
        "#[js(default)]\n    pub fn Form(",
        r#"#[js(name = "default.Item")]"#,
        "pub fn FormItem(",
        r#"#[js(name = "default.Field")]"#,
        "pub fn FormField(",
        r#"#[js(name = "default.Field.Label")]"#,
        "#[props(html = \"label\")]\n    pub fn FormFieldLabel(",
        r#"#[js(name = "Dialog.Root")]"#,
        "pub fn DialogRoot(",
        r#"#[js(name = "Dialog.Trigger")]"#,
        "#[props(html = \"button\")]\n    pub fn DialogTrigger(",
        r#"#[js(name = "motion.div")]"#,
        "#[props(html)]\n    pub fn MotionDiv(",
        r#"#[js(name = "motion.button")]"#,
        "#[props(html = \"button\")]\n    pub fn MotionButton(",
        "pub fn Table<T>(",
        "rows: JsArray<T>,",
        "on_select: Option<mires_react::Callback<T>>,",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
    // Non-callable bundles (`Dialog`, `motion`) should NOT emit root components.
    assert!(!out.code.contains("pub fn Dialog("), "{}", out.code);
    assert!(!out.code.contains("pub fn Motion("), "{}", out.code);
}

#[test]
fn typed_arrays_tuples_mapped_optional_preserve_and_tanstack_use_query() {
    let dts = r#"
        // 1. TypedArrays & binary builtins
        export function processBuffers(
            f32: Float32Array,
            f64: Float64Array,
            i32: Int32Array,
            u32: Uint32Array,
            u16: Uint16Array,
            clamped: Uint8ClampedArray,
            buf: ArrayBuffer,
            view: DataView,
        ): Uint8Array;

        // 2. Tuples: homogeneous -> JsArray<T>, heterogeneous -> JsTuple2<A, B>
        export function getPoint(): [number, number];
        export function useToggle(initial?: boolean): [boolean, () => void];

        // 3. MappedOptional::Preserve keeps source optionality intact
        export interface SourceFields {
            id: string;
            nickname?: string;
            score?: number;
        }
        export type PreservedMap = { [K in keyof SourceFields]: SourceFields[K] };
        export type RequiredMap = { [K in keyof SourceFields]-?: SourceFields[K] };

        // 4. TanStack Query generic hook options + discriminated union result
        type OmitKeyof<TObject, TKey extends keyof TObject> = Omit<TObject, TKey>;
        export interface QueryOptions<TQueryFnData = unknown, TError = Error, TData = TQueryFnData> {
            queryKey: readonly string[];
            queryFn?: () => Promise<TQueryFnData>;
            staleTime?: number;
            suspense?: boolean;
        }
        export interface QueryObserverOptions<TQueryFnData = unknown, TError = Error, TData = TQueryFnData>
            extends QueryOptions<TQueryFnData, TError, TData> {
            enabled?: boolean;
            select?: (data: TQueryFnData) => TData;
        }
        export type UseQueryOptions<TQueryFnData = unknown, TError = Error, TData = TQueryFnData> =
            OmitKeyof<QueryObserverOptions<TQueryFnData, TError, TData>, "suspense"> & {
                throwOnError?: boolean;
            };

        export interface QueryObserverBaseResult<TData = unknown, TError = Error> {
            data: TData | undefined;
            error: TError | null;
            isLoading: boolean;
            isError: boolean;
            isSuccess: boolean;
        }
        export type QueryObserverSuccessResult<TData, TError> =
            QueryObserverBaseResult<TData, TError> & {
                data: TData;
                isSuccess: true;
            };
        export type QueryObserverErrorResult<TData, TError> =
            QueryObserverBaseResult<TData, TError> & {
                error: TError;
                isError: true;
            };
        export type UseQueryResult<TData = unknown, TError = Error> =
            | QueryObserverSuccessResult<TData, TError>
            | QueryObserverErrorResult<TData, TError>;

        export function useQuery<TQueryFnData = unknown, TError = Error, TData = TQueryFnData>(
            options: UseQueryOptions<TQueryFnData, TError, TData>
        ): UseQueryResult<TData, TError>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("data-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("typed arrays + tuples + mapped + useQuery bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    for expected in [
        "use mires::{JsArrayBuffer, JsDataView, JsFloat32Array, JsFloat64Array, JsInt32Array, JsUint16Array, JsUint32Array, JsUint8Array, JsUint8ClampedArray};",
        "f32: JsFloat32Array",
        "f64: JsFloat64Array",
        "i32: JsInt32Array",
        "u32: JsUint32Array",
        "u16: JsUint16Array",
        "clamped: JsUint8ClampedArray",
        "buf: JsArrayBuffer",
        "view: JsDataView",
        ") -> JsUint8Array;",
        "pub fn get_point() -> JsArray<f64>;",
        "pub fn use_toggle(initial: Option<bool>) -> JsTuple2<bool, JsFn<(), ()>>;",
        "pub type JsTuple2<T0, T1>;",
        "pub fn to_tuple(&self) -> (T0, T1)",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // MappedOptional::Preserve preserves `id` required and `nickname`/`score` optional.
    let preserved = out
        .code
        .split("pub struct PreservedMap {")
        .nth(1)
        .expect("PreservedMap")
        .split('}')
        .next()
        .expect("PreservedMap body");
    assert!(preserved.contains("pub id: JsString,"), "{preserved}");
    assert!(
        preserved.contains("pub nickname: Option<JsString>,"),
        "{preserved}"
    );
    assert!(preserved.contains("pub score: Option<f64>,"), "{preserved}");

    // MappedOptional::Remove (`-?`) makes all fields required.
    let required = out
        .code
        .split("pub struct RequiredMap {")
        .nth(1)
        .expect("RequiredMap")
        .split('}')
        .next()
        .expect("RequiredMap body");
    assert!(required.contains("pub id: JsString,"), "{required}");
    assert!(required.contains("pub nickname: JsString,"), "{required}");
    assert!(required.contains("pub score: f64,"), "{required}");

    // UseQueryOptions keeps all flattened fields (minus `suspense`) AND generic defaults!
    let opts = out
        .code
        .split("pub struct UseQueryOptions<TQueryFnData = JsValue, TError = JsValue, TData = TQueryFnData> {")
        .nth(1)
        .expect("UseQueryOptions")
        .split('}')
        .next()
        .expect("UseQueryOptions body");
    assert!(opts.contains("pub query_key: JsArray<JsString>,"), "{opts}");
    assert!(
        opts.contains("pub query_fn: Option<JsFn<(), TypedPromise<TQueryFnData>>>,")
            || opts.contains("pub query_fn: Option<JsFn<(), Promise>>,"),
        "{opts}"
    );
    assert!(opts.contains("pub enabled: Option<bool>,"), "{opts}");
    assert!(opts.contains("pub stale_time: Option<f64>,"), "{opts}");
    assert!(opts.contains("pub throw_on_error: Option<bool>,"), "{opts}");
    assert!(
        opts.contains("pub select: Option<JsFn<(TQueryFnData,), TData>>,"),
        "{opts}"
    );
    assert!(!opts.contains("suspense"), "{opts}");

    // UseQueryResult expands the discriminated union into a full generic #[js_interface] with defaults!
    let res = out
        .code
        .split("pub struct UseQueryResult<TData = JsValue, TError = JsValue> {")
        .nth(1)
        .expect("UseQueryResult")
        .split('}')
        .next()
        .expect("UseQueryResult body");
    assert!(res.contains("pub data: Option<TData>,"), "{res}");
    assert!(res.contains("pub error: Option<TError>,"), "{res}");
    assert!(res.contains("pub is_loading: bool,"), "{res}");
    assert!(res.contains("pub is_error: bool,"), "{res}");
    assert!(res.contains("pub is_success: bool,"), "{res}");
}

#[test]
fn tsc_resolver_expands_infer_import_types_reexports_and_falls_back_gracefully() {
    let root = make_temp_test_dir("tsc-resolve");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };

    write_rel(
        "node_modules/@acme/layer/package.json",
        r#"{"name": "@acme/layer", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@acme/layer/index.d.ts",
        r#"
            export interface DismissableLayerProps {
                disableOutsidePointerEvents?: boolean;
                onEscapeKeyDown?: (event: string) => void;
                internalFlag: number;
            }
        "#,
    );
    write_rel(
        "types.d.ts",
        r#"
            export interface BaseConfig {
                endpoint: string;
                timeoutMs: number;
                secretToken: string;
            }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import type { DismissableLayerProps } from "@acme/layer";

            type UnwrapPromise<T> = T extends Promise<infer U> ? U : T;
            type FirstArg<T> = T extends (arg: infer A) => unknown ? A : never;

            export type PublicConfig = Partial<Omit<import("./types").BaseConfig, "secretToken">>;
            export type RequiredConfig = Required<Pick<import("./types").BaseConfig, "endpoint" | "timeoutMs">>;
            export type LayerPublic = Omit<DismissableLayerProps, "internalFlag">;
            export type ResolvedPayload = UnwrapPromise<Promise<{ ok: boolean; count: number }>>;
            export type CallbackArg = FirstArg<(x: number) => void>;

            export function configure(cfg: PublicConfig, layer: LayerPublic): ResolvedPayload;
            export function acceptArg(val: CallbackArg): void;
        "#,
    );

    let entry = root.join("index.d.ts");

    // 1. Direct `resolve_with_tsc` returns an error for nonexistent paths.
    assert!(ts_resolve::resolve_with_tsc(&root.join("missing.d.ts"), false, &[]).is_err());

    // 2. When `ts_resolve: true` and Node + TypeScript are installed, `tsc` expands `infer`,
    //    `import("./types").BaseConfig`, `Omit`/`Pick`/`Partial`/`Required`, and `node_modules`.
    let with_tsc = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("acme-tsc".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen with ts_resolve=true succeeds");
    assert_valid_generated_rust(&with_tsc.code);

    if ts_resolve::resolve_with_tsc(&entry, false, &[]).is_ok() {
        write_rel(
            "selected.d.ts",
            "export interface Row { name: string }
             export type Combo = Row & { size: number };
             export function read(): Combo;
             export function unused(): string;",
        );
        let selected =
            ts_resolve::resolve_with_tsc(&root.join("selected.d.ts"), false, &["read".to_owned()])
                .unwrap();
        assert!(selected.contains("interface Combo"), "{selected}");
        assert!(!selected.contains("unused"), "{selected}");

        // `--include` must retain referenced namespaces (`GoodApi.Row`) while ignoring
        // unrelated broken namespaces so a dead broken sibling does not fail selective bindgen.
        std::fs::write(
            root.join("ns_selected.d.ts"),
            concat!(
                "export namespace GoodApi { export interface Row { id: number; } }\n",
                "export namespace BrokenUnused { export const bad: DefinitelyMissingType; }\n",
                "export function readRow(): GoodApi.Row;\n",
            ),
        )
        .unwrap();
        let ns_selected = ts_resolve::resolve_with_tsc(
            &root.join("ns_selected.d.ts"),
            false,
            &["readRow".to_owned()],
        )
        .expect("unrelated broken namespace must not fail --include");
        assert!(ns_selected.contains("namespace GoodApi"), "{ns_selected}");
        assert!(!ns_selected.contains("BrokenUnused"), "{ns_selected}");

        // Simulate a TypeScript 7 package whose `exports` map blocks CJS `require("typescript")`
        // with `ERR_PACKAGE_PATH_NOT_EXPORTED` alongside `@typescript/typescript6`.
        let ts7_dir = root.join("ts7-fallback");
        let ts_pkg = ts7_dir.join("node_modules").join("typescript");
        let ts6_pkg = ts7_dir
            .join("node_modules")
            .join("@typescript")
            .join("typescript6");
        std::fs::create_dir_all(&ts_pkg).unwrap();
        std::fs::create_dir_all(&ts6_pkg).unwrap();
        std::fs::write(
            ts_pkg.join("package.json"),
            r#"{"name":"typescript","version":"7.0.0","exports":{"./bin":"./bin.js"}}"#,
        )
        .unwrap();
        let real_ts = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("node_modules")
            .join("typescript")
            .canonicalize()
            .ok();
        if let Some(real_ts) = real_ts {
            let real_ts_lit = format!("{:?}", real_ts.to_string_lossy());
            std::fs::write(
                ts6_pkg.join("package.json"),
                r#"{"name":"@typescript/typescript6","version":"6.0.0","main":"index.js"}"#,
            )
            .unwrap();
            std::fs::write(
                ts6_pkg.join("index.js"),
                format!("module.exports = require({real_ts_lit});\n"),
            )
            .unwrap();
            let ts7_entry = ts7_dir.join("api.d.ts");
            std::fs::write(&ts7_entry, "export function ping(x: number): boolean;\n").unwrap();
            let ts7_out = ts_resolve::resolve_with_tsc(&ts7_entry, false, &[])
                .expect("ERR_PACKAGE_PATH_NOT_EXPORTED on typescript must fall back to @typescript/typescript6");
            assert!(ts7_out.contains("function ping("), "{ts7_out}");
        }
        for expected in [
            "pub struct PublicConfig {",
            "pub endpoint: Option<JsString>,",
            "pub timeout_ms: Option<f64>,",
            "pub struct RequiredConfig {",
            "pub endpoint: JsString,",
            "pub timeout_ms: f64,",
            "pub struct LayerPublic {",
            "pub disable_outside_pointer_events: Option<bool>,",
            "pub on_escape_key_down: Option<JsFn<(JsString,), ()>>,",
            "pub struct ResolvedPayload {",
            "pub ok: bool,",
            "pub count: f64,",
            "pub fn configure(cfg: PublicConfig, layer: LayerPublic) -> ResolvedPayload;",
            "pub fn accept_arg(val: f64);",
        ] {
            assert!(
                with_tsc.code.contains(expected),
                "expected tsc-expanded `{expected}` in:\n{}",
                with_tsc.code
            );
        }
        assert!(!with_tsc.code.contains("secret_token"), "{}", with_tsc.code);
        assert!(
            !with_tsc.code.contains("internal_flag"),
            "{}",
            with_tsc.code
        );
    }

    // 3. React mode with `ts_resolve: true` expands Radix-style `PrimitiveProps` + `asChild`
    //    + compound namespace bundles (`Dialog = { Root, Trigger }`).
    write_rel(
        "react.d.ts",
        r#"
            import type { DismissableLayerProps } from "@acme/layer";

            declare namespace React {
                type ReactNode = string | number | boolean | null | undefined | ReactElement;
                interface ReactElement { type: unknown; props: unknown; key: string | null; }
                interface HTMLAttributes<T> { id?: string; className?: string; children?: ReactNode; }
                interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> { disabled?: boolean; type?: "button" | "submit" | "reset"; }
                type FC<P = {}> = (props: P) => ReactElement | null;
            }

            type PrimitiveButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & { asChild?: boolean };
            export type TriggerProps = Omit<PrimitiveButtonProps, "type"> & {
                variant?: "primary" | "ghost";
            };
            export type ContentProps = Omit<DismissableLayerProps, "internalFlag"> & {
                forceMount?: true;
                children?: React.ReactNode;
            };

            export declare const Dialog: {
                Root: React.FC<{ open?: boolean; onOpenChange?: (open: boolean) => void; children?: React.ReactNode }>;
                Trigger: React.FC<TriggerProps>;
                Content: React.FC<ContentProps>;
            };
        "#,
    );
    let react_entry = root.join("react.d.ts");
    let react_with_tsc = generate_from_file(
        &react_entry,
        &BindgenOptions {
            module: Some("@acme/dialog".to_owned()),
            emit_header: true,
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react bindgen with ts_resolve=true succeeds");
    assert_valid_generated_rust(&react_with_tsc.code);
    assert!(
        react_with_tsc.code.contains("pub fn DialogRoot("),
        "{}",
        react_with_tsc.code
    );
    assert!(
        react_with_tsc.code.contains("pub fn DialogTrigger("),
        "{}",
        react_with_tsc.code
    );
    assert!(
        react_with_tsc.code.contains("pub fn DialogContent("),
        "{}",
        react_with_tsc.code
    );
    assert!(
        react_with_tsc.code.contains("as_child: Option<bool>"),
        "{}",
        react_with_tsc.code
    );
    assert!(
        react_with_tsc
            .code
            .contains("on_escape_key_down: Option<mires_react::Callback<String>>"),
        "{}",
        react_with_tsc.code
    );
    assert!(
        !react_with_tsc.code.contains("internal_flag"),
        "{}",
        react_with_tsc.code
    );

    // 4. `ts_resolve: false` uses the pure-Rust parser cleanly without invoking Node.
    let without_tsc = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("acme-tsc".to_owned()),
            emit_header: true,
            ts_resolve: false,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen with ts_resolve=false succeeds");
    assert_valid_generated_rust(&without_tsc.code);
    assert!(
        without_tsc.code.contains("pub fn configure("),
        "{}",
        without_tsc.code
    );

    let _ = std::fs::remove_dir_all(&root);
}

const REACT19_TYPES_DTS: &str = r#"
    export = React;
    export as namespace React;
    declare namespace React {
        type JSXElementConstructor<P> = (props: P) => ReactNode;
        interface ReactElement<P = any, T extends string | JSXElementConstructor<any> = string | JSXElementConstructor<any>> {
            type: T;
            props: P;
            key: string | null;
        }
        interface ReactPortal extends ReactElement {
            children: ReactNode;
        }
        type ReactFragment = Iterable<ReactNode>;
        type AwaitedReactNode =
            | ReactElement
            | string
            | number
            | bigint
            | Iterable<ReactNode>
            | ReactPortal
            | boolean
            | null
            | undefined;
        type ReactNode =
            | ReactElement
            | string
            | number
            | bigint
            | Iterable<ReactNode>
            | ReactPortal
            | boolean
            | null
            | undefined
            | Promise<AwaitedReactNode>;
        interface ExoticComponent<P = {}> {
            (props: P): ReactNode;
            readonly $$typeof: symbol;
        }
        interface NamedExoticComponent<P = {}> extends ExoticComponent<P> {
            displayName?: string | undefined;
        }
        interface ForwardRefExoticComponent<P> extends NamedExoticComponent<P> {
            defaultProps?: Partial<P> | undefined;
        }
        interface ComponentClass<P = {}> {
            new (props: P): { props: P; render(): ReactNode };
            displayName?: string | undefined;
        }
        interface FunctionComponent<P = {}> {
            (props: P): ReactNode;
            displayName?: string | undefined;
        }
        type FC<P = {}> = FunctionComponent<P>;
        type ComponentType<P = {}> = ComponentClass<P> | FunctionComponent<P>;
        type ComponentPropsWithRef<T> = T extends ExoticComponent<infer P>
            ? P
            : T extends FunctionComponent<infer P>
                ? P
                : {};
        interface MemoExoticComponent<T extends ComponentType<any>>
            extends NamedExoticComponent<ComponentPropsWithRef<T>> {
            readonly type: T;
        }
        interface Attributes {
            key?: string | number | null | undefined;
        }
        interface RefAttributes<T> extends Attributes {
            ref?: Ref<T> | undefined;
        }
        interface ClassAttributes<T> extends Attributes {
            ref?: Ref<T> | undefined;
        }
        type Ref<T> = ((instance: T | null) => void) | { current: T | null } | null;
        interface HTMLAttributes<T> {
            id?: string | undefined;
            className?: string | undefined;
            children?: ReactNode | undefined;
        }
        interface SVGAttributes<T> {
            className?: string | undefined;
            viewBox?: string | undefined;
            fill?: string | undefined;
            stroke?: string | undefined;
            strokeWidth?: number | string | undefined;
        }
        type SVGProps<T> = SVGAttributes<T> & ClassAttributes<T>;
    }
"#;

#[test]
fn tsc_resolver_react19_exotic_components_preserve_props_and_generic_args() {
    let root = make_temp_test_dir("tsc-react19-exotic");
    let write_parts = |parts: &[&str], body: &str| {
        let mut full = root.clone();
        for p in parts {
            full.push(p);
        }
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };

    // Realistic React 19 `@types/react` declarations: `ReactNode` is a union containing
    // `Iterable<ReactNode>` and `Promise<AwaitedReactNode>`, and `ExoticComponent` returns
    // `ReactNode`.
    write_parts(
        &["node_modules", "@types", "react", "package.json"],
        r#"{"name": "@types/react", "types": "index.d.ts"}"#,
    );
    write_parts(
        &["node_modules", "@types", "react", "index.d.ts"],
        REACT19_TYPES_DTS,
    );

    write_parts(
        &["index.d.ts"],
        r#"
            import * as React from "react";

            // 1. Lucide-style ForwardRefExoticComponent<LucideProps & RefAttributes<SVGSVGElement>>
            export interface LucideProps extends Omit<React.SVGProps<SVGSVGElement>, "ref"> {
                size?: string | number;
                strokeWidth?: string | number;
                absoluteStrokeWidth?: boolean;
            }
            export type LucideIcon = React.ForwardRefExoticComponent<
                Omit<LucideProps, "ref"> & React.RefAttributes<SVGSVGElement>
            >;
            export declare const Check: LucideIcon;

            // 2. Radix Dialog-style ForwardRefExoticComponent<DialogContentProps & RefAttributes<HTMLDivElement>>
            export interface DialogContentProps extends React.HTMLAttributes<HTMLDivElement> {
                asChild?: boolean;
                forceMount?: true;
                onEscapeKeyDown?: (event: string) => void;
            }
            export declare const Content: React.ForwardRefExoticComponent<
                DialogContentProps & React.RefAttributes<HTMLDivElement>
            >;

            // 3. sonner-style ForwardRefExoticComponent<ToasterProps> & arrow returning ReactNode
            export type ToastPosition = "top-left" | "top-right" | "bottom-left" | "bottom-right";
            export interface ToasterProps {
                position?: ToastPosition;
                richColors?: boolean;
                duration?: number;
            }
            export declare const Toaster: React.ForwardRefExoticComponent<ToasterProps>;
            export declare const ToasterArrow: (props: ToasterProps) => React.ReactNode;
            export declare const ToasterNullable: (props: ToasterProps) => React.ReactNode | null;
            export declare const AsyncToaster: (props: ToasterProps) => Promise<React.ReactNode>;

            // 4. MemoExoticComponent wrapping both ForwardRefExoticComponent and FC
            export interface CardProps {
                title: string;
                elevated?: boolean;
            }
            export declare const MemoCheck: React.MemoExoticComponent<LucideIcon>;
            export declare const MemoCard: React.MemoExoticComponent<React.FC<CardProps>>;

            // 5. Type aliases & prop fields exercising `typeToCleanString` generic-argument preservation
            export type WrappedNamed = React.NamedExoticComponent<CardProps>;
            export type WrappedExotic = React.ExoticComponent<CardProps>;
            export type WrappedMemo = React.MemoExoticComponent<React.FC<CardProps>>;
            export interface WrapperProps {
                component: React.ComponentType<CardProps>;
                icon: React.ForwardRefExoticComponent<CardProps>;
            }
        "#,
    );

    let entry = root.join("index.d.ts");
    let flattened = ts_resolve::resolve_with_tsc(&entry, true, &[])
        .expect("repo node_modules/typescript must resolve React 19 fixture");

    // `typeToCleanString` must preserve generic arguments on exotic/component wrappers.
    for preserved in [
        "React.ForwardRefExoticComponent<",
        "React.NamedExoticComponent<CardProps>",
        "React.ExoticComponent<CardProps>",
        "React.ComponentType<CardProps>",
        "React.ForwardRefExoticComponent<CardProps>",
        "React.MemoExoticComponent<React.FC<CardProps>>",
    ] {
        assert!(
            flattened.contains(preserved),
            "expected preserved generic args `{preserved}` in tsc output:\n{flattened}"
        );
    }

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("react19-ui".to_owned()),
            emit_header: true,
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("React 19 bindgen with ts_resolve=true succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&out.code);
    assert!(
        out.warnings.is_empty(),
        "expected zero warnings for typed React 19 components, got: {:?}",
        out.warnings
    );

    // 1. Lucide Check: #[props(svg)] + size + stroke_width + absolute_stroke_width
    assert!(
        out.code.contains("#[props(svg)]\n    pub fn Check("),
        "expected #[props(svg)] on Check:\n{}",
        out.code
    );
    let check_params = out
        .code
        .split("pub fn Check(")
        .nth(1)
        .expect("Check")
        .split(");")
        .next()
        .expect("Check params");
    assert!(
        check_params.contains("size: Option<mires_react::NumOrStr>,"),
        "{check_params}"
    );
    assert!(
        check_params.contains("stroke_width: Option<mires_react::NumOrStr>,"),
        "{check_params}"
    );
    assert!(
        check_params.contains("absolute_stroke_width: Option<bool>,"),
        "{check_params}"
    );

    // 2. Radix Dialog Content: #[props(html)] + as_child + force_mount + on_escape_key_down
    assert!(
        out.code.contains("#[props(html)]\n    pub fn Content("),
        "expected #[props(html)] on Content:\n{}",
        out.code
    );
    let content_params = out
        .code
        .split("pub fn Content(")
        .nth(1)
        .expect("Content")
        .split(");")
        .next()
        .expect("Content params");
    assert!(
        content_params.contains("as_child: Option<bool>,"),
        "{content_params}"
    );
    assert!(
        content_params.contains("force_mount: Option<bool>,"),
        "{content_params}"
    );
    assert!(
        content_params.contains("on_escape_key_down: Option<mires_react::Callback<String>>,"),
        "{content_params}"
    );

    // 3. sonner Toaster variants all keep ToasterProps
    for comp_name in ["Toaster", "ToasterArrow", "ToasterNullable", "AsyncToaster"] {
        let marker = format!("pub fn {comp_name}(");
        let params = out
            .code
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing `{marker}` in:\n{}", out.code))
            .split(");")
            .next()
            .expect("toaster params");
        assert!(
            params.contains("position: Option<ToastPosition>,"),
            "{comp_name}: {params}"
        );
        assert!(
            params.contains("rich_colors: Option<bool>,"),
            "{comp_name}: {params}"
        );
        assert!(
            params.contains("duration: Option<f64>,"),
            "{comp_name}: {params}"
        );
    }

    // 4. MemoExoticComponent variants keep props & mixins
    assert!(
        out.code.contains("#[props(svg)]\n    pub fn MemoCheck("),
        "expected #[props(svg)] on MemoCheck:\n{}",
        out.code
    );
    let memo_check = out
        .code
        .split("pub fn MemoCheck(")
        .nth(1)
        .expect("MemoCheck")
        .split(");")
        .next()
        .expect("MemoCheck params");
    assert!(
        memo_check.contains("size: Option<mires_react::NumOrStr>,"),
        "{memo_check}"
    );
    assert!(
        memo_check.contains("stroke_width: Option<mires_react::NumOrStr>,"),
        "{memo_check}"
    );

    let memo_card = out
        .code
        .split("pub fn MemoCard(")
        .nth(1)
        .expect("MemoCard")
        .split(");")
        .next()
        .expect("MemoCard params");
    assert!(memo_card.contains("title: String,"), "{memo_card}");
    assert!(memo_card.contains("elevated: Option<bool>,"), "{memo_card}");
}

#[test]
fn warns_when_react_exotic_or_fc_component_lacks_props_type_args() {
    let dts = r#"
        import * as React from "react";
        export declare const Check: React.ForwardRefExoticComponent;
        export declare const Memo: React.MemoExoticComponent;
        export declare const Exotic: React.ExoticComponent;
        export declare const BareFc: React.FC;
        export declare const BareFnComp: React.FunctionComponent;
        export declare const BareCompType: React.ComponentType;
        export declare const ExplicitEmpty: React.FC<{}>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("broken-kit".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen emits warnings for bare wrappers");

    assert_valid_generated_rust(&out.code);
    for (comp, wrapper) in [
        ("Check", "ForwardRefExoticComponent"),
        ("Memo", "MemoExoticComponent"),
        ("Exotic", "ExoticComponent"),
        ("BareFc", "FC"),
        ("BareFnComp", "FunctionComponent"),
        ("BareCompType", "ComponentType"),
    ] {
        assert!(
            out.warnings
                .iter()
                .any(|w| w.contains(comp) && w.contains(wrapper)),
            "expected warning for bare `{comp}: React.{wrapper}`, got: {:?}",
            out.warnings
        );
    }
    assert!(
        !out.warnings.iter().any(|w| w.contains("ExplicitEmpty")),
        "explicit `React.FC<{{}}>` must not warn: {:?}",
        out.warnings
    );
}

#[test]
fn import_mode_and_resolution_mode_reflect_options() {
    let default_opts = BindgenOptions::default();
    assert_eq!(default_opts.import_mode(), ImportMode::Global);
    assert!(default_opts.import_mode().is_global());
    assert!(!default_opts.import_mode().is_module());
    assert_eq!(default_opts.import_mode().module_specifier(), None);
    assert_eq!(
        default_opts.resolution_mode(),
        ResolutionMode::FollowImportsWithTsc
    );

    let mod_opts = BindgenOptions {
        module: Some("chart.js".to_owned()),
        follow_imports: true,
        ts_resolve: false,
        ..BindgenOptions::default()
    };
    assert_eq!(
        mod_opts.import_mode(),
        ImportMode::Module("chart.js".to_owned())
    );
    assert!(mod_opts.import_mode().is_module());
    assert_eq!(mod_opts.import_mode().module_specifier(), Some("chart.js"));
    assert_eq!(
        mod_opts.resolution_mode(),
        ResolutionMode::FollowImportsRust
    );

    // `ts_resolve: true` without `follow_imports` collapses explicitly to `SingleFile`.
    let single_opts = BindgenOptions {
        follow_imports: false,
        ts_resolve: true,
        ..BindgenOptions::default()
    };
    assert_eq!(single_opts.resolution_mode(), ResolutionMode::SingleFile);
}

#[test]
fn package_json_exports_versioned_types_prefers_highest_modern_over_legacy_stub() {
    let root = make_temp_test_dir("versioned-types-exports");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };

    // 1. Exact Jotai 3.1.0 `exports` pattern (`types@>=5.5` alongside legacy error stub `types`).
    write_rel(
        "node_modules/jotai/package.json",
        r#"{
            "name": "jotai",
            "exports": {
                ".": {
                    "types@>=5.5": "./dist/index.d.ts",
                    "types": "./dist/ts_version_5.5_and_above_is_required.d.ts",
                    "default": "./dist/index.js"
                },
                "./react": {
                    "import": {
                        "types@>=5.0": "./dist/react_50.d.mts",
                        "types@>=5.5": "./dist/react_55.d.mts",
                        "types": "./dist/ts_version_5.5_and_above_is_required.d.ts"
                    }
                },
                "./missing-high": {
                    "types@>=6.0": "./dist/does_not_exist.d.ts",
                    "types@>=5.2": "./dist/fallback_52.d.ts",
                    "types": "./dist/stub.d.ts"
                }
            }
        }"#,
    );
    write_rel(
        "node_modules/jotai/dist/index.d.ts",
        "export declare function atom<Value>(init: Value): { init: Value };\n",
    );
    write_rel(
        "node_modules/jotai/dist/ts_version_5.5_and_above_is_required.d.ts",
        "// legacy error stub\n",
    );
    write_rel(
        "node_modules/jotai/dist/react_50.d.mts",
        "export declare function useAtom50(): void;\n",
    );
    write_rel(
        "node_modules/jotai/dist/react_55.d.mts",
        "export declare function useAtom(): void;\n",
    );
    write_rel(
        "node_modules/jotai/dist/fallback_52.d.ts",
        "export declare function fallback52(): void;\n",
    );
    write_rel("node_modules/jotai/dist/stub.d.ts", "// stub\n");

    // 2. Legacy upper-bounded `types@<5.0` must NOT beat bare modern `types`, while `types@*` does.
    write_rel(
        "node_modules/legacy-bounds/package.json",
        r#"{
            "name": "legacy-bounds",
            "exports": {
                ".": {
                    "types@<=4.7": "./dist/legacy.d.ts",
                    "types@>=4.5 <5.0": "./dist/mid.d.ts",
                    "types": "./dist/modern.d.ts"
                },
                "./wild": {
                    "types@*": "./dist/wild.d.ts",
                    "types": "./dist/stub.d.ts"
                }
            }
        }"#,
    );
    write_rel(
        "node_modules/legacy-bounds/dist/legacy.d.ts",
        "export declare const LEGACY: number;\n",
    );
    write_rel(
        "node_modules/legacy-bounds/dist/mid.d.ts",
        "export declare const MID: number;\n",
    );
    write_rel(
        "node_modules/legacy-bounds/dist/modern.d.ts",
        "export declare const MODERN: number;\n",
    );
    write_rel(
        "node_modules/legacy-bounds/dist/wild.d.ts",
        "export declare const WILD: number;\n",
    );
    write_rel(
        "node_modules/legacy-bounds/dist/stub.d.ts",
        "export declare const STUB: number;\n",
    );

    let jotai_root = resolve_entry_point_from("jotai", &root).expect("resolve jotai");
    assert!(
        jotai_root.dts_path.ends_with("index.d.ts"),
        "expected index.d.ts, got {}",
        jotai_root.dts_path.display()
    );

    let jotai_react = resolve_entry_point_from("jotai/react", &root).expect("resolve jotai/react");
    assert!(
        jotai_react.dts_path.ends_with("react_55.d.mts"),
        "expected highest >=5.5 target react_55.d.mts, got {}",
        jotai_react.dts_path.display()
    );

    let jotai_fallback =
        resolve_entry_point_from("jotai/missing-high", &root).expect("resolve jotai/missing-high");
    assert!(
        jotai_fallback.dts_path.ends_with("fallback_52.d.ts"),
        "expected fallback to existing >=5.2 target, got {}",
        jotai_fallback.dts_path.display()
    );

    let legacy_modern =
        resolve_entry_point_from("legacy-bounds", &root).expect("resolve legacy-bounds");
    assert!(
        legacy_modern.dts_path.ends_with("modern.d.ts"),
        "upper-bounded legacy keys must not beat bare `types`, got {}",
        legacy_modern.dts_path.display()
    );

    let wild =
        resolve_entry_point_from("legacy-bounds/wild", &root).expect("resolve legacy-bounds/wild");
    assert!(
        wild.dts_path.ends_with("wild.d.ts"),
        "expected `types@*` target wild.d.ts, got {}",
        wild.dts_path.display()
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tsc_resolver_expands_shadcn_v4_function_component_tsconfig_refs_and_rejects_broken_tsx() {
    let root = make_temp_test_dir("shadcn-v4-tsx");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };

    write_rel(
        "node_modules/@types/react/jsx-runtime.d.ts",
        "import * as React from './index';\nexport { React };\nexport namespace JSX { export interface Element extends React.ReactElement {} export interface IntrinsicElements extends React.JSX.IntrinsicElements {} }\n",
    );
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name": "@types/react", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        concat!(
            "export = React;\n",
            "export as namespace React;\n",
            "declare namespace React {\n",
            "    type ReactNode = string | number | boolean | null | undefined | ReactElement;\n",
            "    interface ReactElement { type: unknown; props: unknown; key: string | null; }\n",
            "    interface DOMAttributes<T> { children?: ReactNode; onClick?: () => void; }\n",
            "    interface AriaAttributes { 'aria-label'?: string; }\n",
            "    interface HTMLAttributes<T> extends AriaAttributes, DOMAttributes<T> { id?: string; className?: string; }\n",
            "    interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> { disabled?: boolean; type?: 'button' | 'submit' | 'reset'; }\n",
            "    interface AnchorHTMLAttributes<T> extends HTMLAttributes<T> { href?: string; }\n",
            "    interface SVGAttributes<T> extends AriaAttributes, DOMAttributes<T> { viewBox?: string; fill?: string; stroke?: string; }\n",
            "    type SVGProps<T> = SVGAttributes<T>;\n",
            "    type FC<P = {}> = (props: P) => ReactElement | null;\n",
            "    type ComponentProps<T extends keyof JSX.IntrinsicElements> = JSX.IntrinsicElements[T];\n",
            "    namespace JSX {\n",
            "        interface Element extends ReactElement {}\n",
            "        interface IntrinsicElements {\n",
            "            button: ButtonHTMLAttributes<HTMLButtonElement>;\n",
            "            div: HTMLAttributes<HTMLDivElement>;\n",
            "            span: HTMLAttributes<HTMLSpanElement>;\n",
            "        }\n",
            "    }\n",
            "}\n",
            "declare global {\n",
            "    namespace JSX {\n",
            "        interface Element extends React.ReactElement {}\n",
            "        interface IntrinsicElements {\n",
            "            button: React.ButtonHTMLAttributes<HTMLButtonElement>;\n",
            "            div: React.HTMLAttributes<HTMLDivElement>;\n",
            "            span: React.HTMLAttributes<HTMLSpanElement>;\n",
            "        }\n",
            "    }\n",
            "}\n",
        ),
    );

    // Vite-style composite `tsconfig.json` delegating `paths` (without `baseUrl`) to `tsconfig.app.json`.
    write_rel(
        "tsconfig.json",
        r#"{
            "files": [],
            "references": [{ "path": "./tsconfig.app.json" }]
        }"#,
    );
    write_rel(
        "tsconfig.app.json",
        r#"{
            "compilerOptions": {
                "paths": {
                    "@/*": ["./src/*"]
                }
            },
            "include": ["src"]
        }"#,
    );
    write_rel(
        "src/lib/utils.ts",
        r#"
            export function cn(...inputs: (string | undefined)[]): string {
                return inputs.filter(Boolean).join(" ");
            }
            export type VariantProps<T extends (...args: any[]) => any> =
                T extends (props?: infer P) => any ? P : never;
            export function cva<V extends Record<string, Record<string, string>>>(
                _base: string,
                _cfg: { variants: V }
            ): (props?: { [K in keyof V]?: keyof V[K] | null }) => string {
                return () => "";
            }
        "#,
    );
    write_rel(
        "src/components/ui/button.tsx",
        r#"
            import * as React from "react";
            import { cn, cva, type VariantProps } from "@/lib/utils";

            const buttonVariants = cva("btn", {
                variants: {
                    variant: {
                        default: "bg-primary",
                        destructive: "bg-destructive",
                        outline: "border",
                    },
                    size: {
                        default: "h-9",
                        sm: "h-8",
                        lg: "h-10",
                    },
                },
            });

            function Button({
                className,
                variant,
                size,
                asChild = false,
                ...props
            }: React.ComponentProps<"button"> &
                VariantProps<typeof buttonVariants> & {
                    asChild?: boolean;
                }) {
                return <button className={cn(buttonVariants({ variant, size }), className)} {...props} />;
            }

            export function DataList<T>(props: { items: T[]; title?: string }): React.JSX.Element {
                return <div>{props.title}</div>;
            }

            export function renderTag(label: string): React.JSX.Element {
                return <span>{label}</span>;
            }

            export { Button, buttonVariants };
        "#,
    );

    let button_tsx = root.join("src/components/ui/button.tsx");
    let out = generate_from_file(
        &button_tsx,
        &BindgenOptions {
            module: Some("@/components/ui/button".to_owned()),
            include: vec![
                "Button".to_owned(),
                "DataList".to_owned(),
                "renderTag".to_owned(),
            ],
            use_mires_react: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("shadcn v4 .tsx component with tsconfig.app.json paths resolves cleanly");

    assert_valid_generated_rust(&out.code);
    assert!(
        out.ts_fallback.is_none(),
        "expected tsc resolution without fallback, got {:?}",
        out.ts_fallback
    );
    assert!(
        out.unmatched_includes.is_empty(),
        "{:?}",
        out.unmatched_includes
    );
    assert!(
        out.code
            .contains("#[props(html = \"button\")]\n    pub fn Button("),
        "expected Button with button HTML mixin:\n{}",
        out.code
    );
    let btn_params = out
        .code
        .split("pub fn Button(")
        .nth(1)
        .expect("Button")
        .split(");")
        .next()
        .expect("Button params");
    assert!(
        btn_params.contains("variant: Option<String>,"),
        "{btn_params}"
    );
    assert!(btn_params.contains("size: Option<String>,"), "{btn_params}");
    assert!(
        btn_params.contains("as_child: Option<bool>,"),
        "{btn_params}"
    );
    assert!(
        btn_params.contains("Allowed values: `\"default\"` | `\"destructive\"` | `\"outline\"`"),
        "{btn_params}"
    );

    // Generic function component keeps `<T>`, while lowercase JSX helper stays a plain function.
    assert!(out.code.contains("pub fn DataList<T>("), "{}", out.code);
    assert!(out.code.contains("items: JsArray<T>,"), "{}", out.code);
    assert!(
        out.code
            .contains("pub fn render_tag(label: &str) -> mires_react::Element;"),
        "{}",
        out.code
    );
    assert!(!out.code.contains("pub fn RenderTag("), "{}", out.code);

    // `.tsx` with unresolved import MUST return an error propagating stderr (never silently fall back).
    write_rel(
        "src/components/ui/broken.tsx",
        r#"
            import { nope } from "@/does/not/exist";
            export function Broken() { return nope(); }
        "#,
    );
    let broken_tsx = root.join("src/components/ui/broken.tsx");
    let err = generate_from_file(
        &broken_tsx,
        &BindgenOptions {
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect_err("broken .tsx must error rather than falling back to .d.ts parser")
    .to_string();
    assert!(err.contains("@/does/not/exist"), "{err}");

    // `.tsx` with `ts_resolve: false` must also fail loudly instead of silently returning 0 decls.
    let no_tsc_err = generate_from_file(
        &button_tsx,
        &BindgenOptions {
            use_mires_react: true,
            ts_resolve: false,
            ..BindgenOptions::default()
        },
    )
    .expect_err(".tsx with ts_resolve=false must return Resolve error")
    .to_string();
    assert!(
        no_tsc_err.contains("TypeScript compiler API"),
        "{no_tsc_err}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn include_default_polymorphic_dom_base_priority_and_reserved_crate_namespaces() {
    // 1. `--include default` matches default-exported function, const component, and class.
    let def_dts = r#"
        import * as React from "react";
        export interface MarkdownProps { children?: string; skipHtml?: boolean; }
        declare function Markdown(props: MarkdownProps): React.JSX.Element;
        export default Markdown;
        export declare function unusedHelper(): void;
    "#;
    let def_out = generate_from_dts(
        def_dts,
        &BindgenOptions {
            module: Some("react-markdown".to_owned()),
            include: vec!["default".to_owned()],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("--include default succeeds");
    assert_valid_generated_rust(&def_out.code);
    assert!(
        def_out.unmatched_includes.is_empty(),
        "{:?}",
        def_out.unmatched_includes
    );
    assert!(def_out.warnings.is_empty(), "{:?}", def_out.warnings);
    assert!(
        def_out
            .code
            .contains("#[js(default)]\n    pub fn Markdown("),
        "{}",
        def_out.code
    );
    assert!(!def_out.code.contains("unused_helper"), "{}", def_out.code);

    // 2. Reserved Rust std/core/alloc/mires crate collisions on namespaces and enum value modules.
    let zod_dts = r#"
        export declare namespace core {
            export interface ZodType {
                parse(input: unknown): unknown;
            }
        }
        export declare namespace std {
            export function ok(): boolean;
        }
        export declare namespace alloc {
            export interface Buf { len: number; }
        }
        export declare enum Core {
            Alpha = "alpha",
        }
        export declare function buildSchema(): core.ZodType;
    "#;
    let zod_out = generate_from_dts(
        zod_dts,
        &BindgenOptions {
            module: Some("zod".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("reserved crate namespace escaping succeeds");
    assert_valid_generated_rust(&zod_out.code);
    assert!(
        zod_out.code.contains("pub mod core_ns {"),
        "{}",
        zod_out.code
    );
    assert!(
        zod_out.code.contains("pub mod std_ns {"),
        "{}",
        zod_out.code
    );
    assert!(
        zod_out.code.contains("pub mod alloc_ns {"),
        "{}",
        zod_out.code
    );
    assert!(
        zod_out.code.contains("pub mod core_values {"),
        "{}",
        zod_out.code
    );
    assert!(
        zod_out
            .code
            .contains("pub fn build_schema() -> core_ns::ZodType;"),
        "{}",
        zod_out.code
    );
    assert!(!zod_out.code.contains("pub mod core {"), "{}", zod_out.code);
    assert!(!zod_out.code.contains("pub mod std {"), "{}", zod_out.code);
    assert!(
        !zod_out.code.contains("pub mod alloc {"),
        "{}",
        zod_out.code
    );

    // 3. `detectReactDomBaseFromProps` priority via `tsc`: pure SVG -> svg; polymorphic HTML+SVG -> html;
    //    single specific HTML + SVG overlap -> specific html tag.
    let root = make_temp_test_dir("dom-base-priority");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name": "@types/react", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        concat!(
            "export = React;\n",
            "export as namespace React;\n",
            "declare namespace React {\n",
            "    interface ReactElement { type: unknown; props: unknown; key: string | null; }\n",
            "    interface DOMAttributes<T> { onClick?: () => void; }\n",
            "    interface AriaAttributes { 'aria-checked'?: boolean; }\n",
            "    interface HTMLAttributes<T> extends AriaAttributes, DOMAttributes<T> { id?: string; className?: string; }\n",
            "    interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> { disabled?: boolean; }\n",
            "    interface AnchorHTMLAttributes<T> extends HTMLAttributes<T> { href?: string; }\n",
            "    interface SVGAttributes<T> extends AriaAttributes, DOMAttributes<T> { viewBox?: string; fill?: string; }\n",
            "    type SVGProps<T> = SVGAttributes<T>;\n",
            "    type FC<P = {}> = (props: P) => ReactElement | null;\n",
            "}\n",
        ),
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";
            export declare const PureIcon: React.FC<React.SVGProps<SVGSVGElement> & { size?: number }>;
            export declare const PolySwitch: React.FC<React.HTMLAttributes<HTMLElement> & React.SVGProps<SVGSVGElement> & { checked?: boolean }>;
            export declare const PolyAll: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement> & React.AnchorHTMLAttributes<HTMLAnchorElement> & React.SVGProps<SVGSVGElement> & { active?: boolean }>;
            export declare const SpecificBtn: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement> & React.SVGProps<SVGSVGElement> & { loading?: boolean }>;
        "#,
    );
    let dom_out = generate_from_file(
        &root.join("index.d.ts"),
        &BindgenOptions {
            module: Some("headless-kit".to_owned()),
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("dom base priority succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&dom_out.code);
    assert!(dom_out.ts_fallback.is_none(), "{:?}", dom_out.ts_fallback);
    assert!(
        dom_out.code.contains("#[props(svg)]\n    pub fn PureIcon("),
        "{}",
        dom_out.code
    );
    assert!(
        dom_out
            .code
            .contains("#[props(html)]\n    pub fn PolySwitch("),
        "{}",
        dom_out.code
    );
    assert!(
        dom_out.code.contains("#[props(html)]\n    pub fn PolyAll("),
        "{}",
        dom_out.code
    );
    assert!(
        dom_out
            .code
            .contains("#[props(html = \"button\")]\n    pub fn SpecificBtn("),
        "{}",
        dom_out.code
    );
}

#[test]
fn dotted_include_prunes_compound_components_namespaces_and_reports_missing_members() {
    let dts = r#"
        import * as React from "react";

        export interface DivOnlyConfig { spring?: number; }
        export interface SvgOnlyConfig { pathLength?: number; }

        export declare const motion: {
            div: React.FC<React.HTMLAttributes<HTMLDivElement> & { transition?: DivOnlyConfig }>;
            span: React.FC<React.HTMLAttributes<HTMLSpanElement> & { layout?: boolean }>;
            svg: React.FC<React.SVGProps<SVGSVGElement> & { svgCfg?: SvgOnlyConfig }>;
        };
        export declare function AnimatePresence(props: { mode?: "sync" | "wait"; children?: React.ReactNode }): React.JSX.Element;

        export declare const Dialog: {
            Root: React.FC<{ open?: boolean }>;
            Trigger: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement> & { asChild?: boolean }>;
            Content: React.FC<{ forceMount?: boolean }>;
        };

        declare const Form: React.FC<{ onSubmit?: () => void }> & {
            Item: React.FC<{ name: string }>;
            Field: React.FC<{ id?: string }> & {
                Label: React.FC<{ required?: boolean }>;
                Input: React.FC<{ placeholder?: string }>;
            };
        };
        export default Form;

        export declare namespace Api {
            export interface Row { id: number; }
            export interface UnusedRow { hidden: boolean; }
            export function getRow(): Row;
            export function dropAll(): void;
        }
    "#;

    // 1. `--include motion.div,AnimatePresence` emits ONLY `MotionDiv`, `AnimatePresence`, and `DivOnlyConfig`.
    let motion_out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("framer-motion".to_owned()),
            include: vec!["motion.div".to_owned(), "AnimatePresence".to_owned()],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("motion.div include succeeds");
    assert_valid_generated_rust(&motion_out.code);
    assert!(
        motion_out.unmatched_includes.is_empty(),
        "{:?}",
        motion_out.unmatched_includes
    );
    assert!(motion_out.warnings.is_empty(), "{:?}", motion_out.warnings);
    assert_eq!(motion_out.stats.components, 2, "{}", motion_out.code);
    assert!(
        motion_out.code.contains(r#"#[js(name = "motion.div")]"#),
        "{}",
        motion_out.code
    );
    assert!(
        motion_out.code.contains("pub fn MotionDiv("),
        "{}",
        motion_out.code
    );
    assert!(
        motion_out.code.contains("pub fn AnimatePresence("),
        "{}",
        motion_out.code
    );
    assert!(
        motion_out.code.contains("pub struct DivOnlyConfig"),
        "{}",
        motion_out.code
    );
    assert!(
        !motion_out.code.contains("MotionSpan"),
        "{}",
        motion_out.code
    );
    assert!(
        !motion_out.code.contains("MotionSvg"),
        "{}",
        motion_out.code
    );
    assert!(
        !motion_out.code.contains("SvgOnlyConfig"),
        "{}",
        motion_out.code
    );

    // 2. `--include Dialog.Root,default.Field.Label,Api.getRow` prunes compound, default-nested, and namespace members!
    let mixed_out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ui-bundle".to_owned()),
            include: vec![
                "Dialog.Root".to_owned(),
                "default.Field.Label".to_owned(),
                "Api.getRow".to_owned(),
            ],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("mixed dotted includes succeed");
    assert_valid_generated_rust(&mixed_out.code);
    assert!(
        mixed_out.unmatched_includes.is_empty(),
        "{:?}",
        mixed_out.unmatched_includes
    );
    assert!(mixed_out.warnings.is_empty(), "{:?}", mixed_out.warnings);
    assert!(
        mixed_out.code.contains("pub fn DialogRoot("),
        "{}",
        mixed_out.code
    );
    assert!(
        !mixed_out.code.contains("DialogTrigger"),
        "{}",
        mixed_out.code
    );
    assert!(
        !mixed_out.code.contains("DialogContent"),
        "{}",
        mixed_out.code
    );
    assert!(
        mixed_out.code.contains("pub fn FormFieldLabel("),
        "{}",
        mixed_out.code
    );
    assert!(
        mixed_out
            .code
            .contains(r#"#[js(name = "default.Field.Label")]"#),
        "{}",
        mixed_out.code
    );
    assert!(
        !mixed_out.code.contains("pub fn Form("),
        "{}",
        mixed_out.code
    );
    assert!(!mixed_out.code.contains("FormItem"), "{}", mixed_out.code);
    assert!(
        !mixed_out.code.contains("FormFieldInput"),
        "{}",
        mixed_out.code
    );
    assert!(
        mixed_out.code.contains("pub mod api {"),
        "{}",
        mixed_out.code
    );
    assert!(
        mixed_out.code.contains("pub struct Row {"),
        "{}",
        mixed_out.code
    );
    assert!(
        mixed_out.code.contains("pub fn get_row() -> Row;"),
        "{}",
        mixed_out.code
    );
    assert!(!mixed_out.code.contains("UnusedRow"), "{}", mixed_out.code);
    assert!(!mixed_out.code.contains("drop_all"), "{}", mixed_out.code);

    // 3. Missing dotted members (`motion.nonexistent`, `Api.missing`) are recorded in `unmatched_includes`.
    let miss_only = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("framer-motion".to_owned()),
            include: vec!["motion.nonexistent".to_owned()],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("missing dotted include returns output with unmatched_includes");
    assert_eq!(miss_only.stats.total_emitted(), 0, "{}", miss_only.code);
    assert_eq!(miss_only.unmatched_includes, vec!["motion.nonexistent"]);

    let partial_miss = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("framer-motion".to_owned()),
            include: vec![
                "motion.div".to_owned(),
                "motion.nonexistent".to_owned(),
                "Api.missing".to_owned(),
            ],
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("partial dotted miss returns output with unmatched_includes");
    assert!(
        partial_miss.code.contains("pub fn MotionDiv("),
        "{}",
        partial_miss.code
    );
    assert_eq!(
        partial_miss.unmatched_includes,
        vec!["motion.nonexistent", "Api.missing"]
    );
}

#[test]
fn tsc_dotted_include_prunes_motion_without_expanding_unrequested_tags() {
    let dts = r#"
        import * as React from "react";

        export interface DivOnlyConfig { spring?: number; }
        export interface SvgOnlyConfig { pathLength?: number; }

        export declare const motion: {
            div: React.FC<React.HTMLAttributes<HTMLDivElement> & { transition?: DivOnlyConfig }>;
            span: React.FC<React.HTMLAttributes<HTMLSpanElement> & { layout?: boolean }>;
            svg: React.FC<React.SVGProps<SVGSVGElement> & { svgCfg?: SvgOnlyConfig }>;
        };
        export declare function AnimatePresence(props: { mode?: "sync" | "wait"; children?: React.ReactNode }): React.JSX.Element;
    "#;
    let root = make_temp_test_dir("tsc-dotted-motion");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name": "@types/react", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        &format!(
            "{REACT19_TYPES_DTS}\ndeclare namespace React {{\n    interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> {{ disabled?: boolean; }}\n    namespace JSX {{ interface Element extends ReactElement {{}} }}\n}}\n"
        ),
    );
    write_rel("index.d.ts", dts);
    let tsc_flat = ts_resolve::resolve_with_tsc(
        &root.join("index.d.ts"),
        true,
        &["motion.div".to_owned(), "AnimatePresence".to_owned()],
    )
    .expect("tsc dotted motion.div succeeds");
    assert!(tsc_flat.contains("div:"), "{tsc_flat}");
    assert!(tsc_flat.contains("AnimatePresence"), "{tsc_flat}");
    assert!(
        !tsc_flat.contains("span:"),
        "tsc must skip unrequested motion.span:\n{tsc_flat}"
    );
    assert!(
        !tsc_flat.contains("svg:"),
        "tsc must skip unrequested motion.svg:\n{tsc_flat}"
    );
    assert!(!tsc_flat.contains("SvgOnlyConfig"), "{tsc_flat}");

    let tsc_out = generate_from_file(
        &root.join("index.d.ts"),
        &BindgenOptions {
            module: Some("framer-motion".to_owned()),
            include: vec!["motion.div".to_owned(), "AnimatePresence".to_owned()],
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tsc end-to-end motion.div succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&tsc_out.code);
    assert!(tsc_out.ts_fallback.is_none(), "{:?}", tsc_out.ts_fallback);
    assert!(
        tsc_out.code.contains("pub fn MotionDiv("),
        "{}",
        tsc_out.code
    );
    assert!(
        tsc_out.code.contains("pub fn AnimatePresence("),
        "{}",
        tsc_out.code
    );
    assert!(!tsc_out.code.contains("MotionSpan"), "{}", tsc_out.code);
    assert!(!tsc_out.code.contains("MotionSvg"), "{}", tsc_out.code);
}

#[test]
fn generic_defaults_substituted_on_components_and_preserved_on_structs_and_hooks() {
    let dts = r#"
        import * as React from "react";

        export interface RegisteredRouter { basepath: string; }
        export interface LinkProps<
            TRouter = RegisteredRouter,
            TFrom = string,
            TTo = string,
            TMaskFrom = TFrom
        > {
            to?: TTo;
            from?: TFrom;
            maskFrom?: TMaskFrom;
            router?: TRouter;
            children?: React.ReactNode;
        }
        export declare function Link<
            TRouter = RegisteredRouter,
            TFrom = string,
            TTo = string,
            TMaskFrom = TFrom
        >(props: LinkProps<TRouter, TFrom, TTo, TMaskFrom>): React.JSX.Element;

        export declare function AnyLink<T = any, U = any>(props: {
            to?: string;
            state?: T;
            meta?: U;
        }): React.JSX.Element;

        export declare function PhantomLink<T, U>(props: {
            to?: string;
            meta?: Record<string, T>;
        }): React.JSX.Element;

        export declare function DataTable<T>(props: {
            rows: T[];
            onSelect?: (row: T) => void;
        }): React.JSX.Element;

        export interface SearchOpts<TRouter = RegisteredRouter, TFrom = string, TSelected = unknown> {
            router?: TRouter;
            from?: TFrom;
            select?: (v: unknown) => TSelected;
        }
        export declare function navigate<TRouter = RegisteredRouter, TFrom = string>(to: string): void;
        export declare function useSearch<TRouter = RegisteredRouter, TFrom = string, TSelected = unknown>(
            opts?: SearchOpts<TRouter, TFrom, TSelected>
        ): TSelected;

        export interface Atom<Value> { read(): Value; }
        export declare function createAtom<Value, Args extends unknown[]>(
            init: Value,
            write: (...args: Args) => void
        ): Atom<Value>;

        export interface NonTrailing<A = string, B> {
            a: A;
            b: B;
        }
        export interface SelfNode<T = SelfNode> {
            val: T;
        }
        export declare class Client<TConfig = RegisteredRouter> {
            dispatch<TUnused = string>(event: string): void;
            fetch<TResult>(url: string): Promise<TResult>;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@tanstack/react-router".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("generic defaults bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    // 1. `<Link to="/details" />`: all defaulted TS generics substituted -> zero turbofish!
    let link_params = out
        .code
        .split("pub fn Link(")
        .nth(1)
        .expect("non-generic pub fn Link(")
        .split(");")
        .next()
        .expect("Link params");
    assert!(link_params.contains("to: Option<String>,"), "{link_params}");
    assert!(
        link_params.contains("from: Option<String>,"),
        "{link_params}"
    );
    assert!(
        link_params.contains("mask_from: Option<String>,"),
        "{link_params}"
    );
    assert!(
        link_params.contains("router: Option<RegisteredRouter>,"),
        "{link_params}"
    );

    // 2. Defaulted `any` & unreferenced phantom component generics eliminated; genuine `<T>` kept!
    assert!(out.code.contains("pub fn AnyLink("), "{}", out.code);
    assert!(out.code.contains("pub fn PhantomLink("), "{}", out.code);
    assert!(out.code.contains("pub fn DataTable<T>("), "{}", out.code);

    // 3. Functions drop unreferenced/optional-only defaulted generics while keeping return/required ones!
    assert!(
        out.code.contains("pub fn navigate(to: &str);"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains(
            "pub fn use_search<TSelected>(opts: Option<SearchOpts<RegisteredRouter, JsString, TSelected>>) -> TSelected;"
        ),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("pub fn create_atom<Value>(init: Value, write: JsValue) -> Atom<Value>;"),
        "{}",
        out.code
    );

    // 4. Structs & classes emit valid Rust trailing defaults (skipping non-trailing and self-refs)!
    assert!(
        out.code.contains(
            "pub struct SearchOpts<TRouter = RegisteredRouter, TFrom = JsString, TSelected = JsValue> {"
        ),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct NonTrailing<A, B> {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub struct SelfNode<T = JsValue> {"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("pub type Client<TConfig = RegisteredRouter>;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("impl<TConfig> Client<TConfig> {"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub fn dispatch(&self, event: &str);"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("pub fn fetch<TResult>(&self, url: &str) -> TypedPromise<TResult>;"),
        "{}",
        out.code
    );
}

#[test]
fn empty_string_union_literals_and_empty_object_keys_emit_valid_bindings() {
    // 1. Shadcn / Base UI string-literal unions containing `""` (e.g. `InteractionType` and `Dir`)
    //    emit unit enum variants with `#[js(rename = "")]`, `as_str`, and `from_js_str`.
    // 2. Empty string property keys in interfaces, `Record<"" | "a", ...>`, and React props are
    //    skipped with warnings instead of emitting invalid `#[js(rename = "")]` on fields/props.
    let dts = r#"
        import * as React from "react";

        export type InteractionType = "" | "mouse" | "touch" | "pen" | "keyboard";
        export type Dir = "" | "ltr" | "rtl";

        export interface DialogEventDetails {
            interactionType: InteractionType;
            dir?: Dir;
            "": string;
            ""?: () => void;
            label: string;
        }

        export interface PopoverProps {
            interactionType?: InteractionType;
            dir?: Dir;
            "": string;
            open?: boolean;
        }

        export declare const Popover: React.FC<PopoverProps>;
        export declare const RecordComp: React.FC<Record<"" | "active", number>>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@/components/ui/dialog".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("empty string union and empty key bindings succeed");

    assert_valid_generated_rust(&out.code);

    for expected in [
        "#[derive(Clone, Copy, Debug, PartialEq, Eq, ToJs, FromJs)]\npub enum InteractionType {",
        "    #[js(rename = \"\")]\n    Empty,",
        "    #[js(rename = \"mouse\")]\n    Mouse,",
        "Self::Empty => \"\",",
        "\"\" => ::core::option::Option::Some(Self::Empty),",
        "pub enum Dir {",
        "    #[js(rename = \"ltr\")]\n    Ltr,",
        "    #[js(rename = \"rtl\")]\n    Rtl,",
        "pub label: JsString,",
        "active: f64,",
        "open: Option<bool>,",
        "interaction_type: Option<InteractionType>,",
        "dir: Option<Dir>,",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // Only the two unit enum variants (`InteractionType::Empty` and `Dir::Empty`) may have
    // `#[js(rename = "")]`; interfaces and React props must skip empty keys with warnings.
    assert_eq!(
        out.code.matches(r#"#[js(rename = "")]"#).count(),
        2,
        "unexpected empty rename count:\n{}",
        out.code
    );
    assert!(
        out.warnings
            .iter()
            .any(|w| w.contains("empty JS key") && w.contains("DialogEventDetails")),
        "missing interface empty-key warning: {:?}",
        out.warnings
    );
    assert!(
        out.warnings
            .iter()
            .any(|w| w.contains("empty JS key") && w.contains("Popover")),
        "missing React prop empty-key warning: {:?}",
        out.warnings
    );
    assert!(
        out.warnings
            .iter()
            .any(|w| w.contains("empty JS key") && w.contains("RecordComp")),
        "missing RecordComp empty-key warning: {:?}",
        out.warnings
    );
}
