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
            js_root: None,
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
            && out
                .code
                .contains("fn __mires_raw_register_all(items: JsValue);")
            && out
                .code
                .contains("pub fn register_all<__M0>(items: impl ::mires::IntoJsArg<__M0>)"),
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
    // `TType` only appears in self-referential `Chart<TType, TData>`, so whole-graph fixed-point
    // phantom pruning strips `TType` cleanly while preserving live `TData = JsArray<f64>`.
    assert!(
        out.code
            .contains("#[js(extends = BaseWidget)]\n    pub type Chart<TData = JsArray<f64>>;"),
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
            && out.code.contains("pub fn update(&self);")
            && out.code.contains("pub fn update_with(&self, mode: &str);"),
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
                .contains("pub fn get_chart(id: &str) -> Option<Chart<TData>>;"),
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
    // Overloads named descriptively from parameter names while preserving JS target `"parse"`.
    assert!(
        out.code.contains("pub fn parse(src: &str) -> JsString;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains(
            "pub fn parse_options(src: &str, options: MarkedOptions) -> TypedPromise<JsString>;"
        ),
        "{}",
        out.code
    );
    assert!(
        out.code.contains(r#"#[js(nullable, call = "parse")]"#)
            && out.code.contains(
                "pub fn parse_raw(src: &str, options: Option<MarkedOptions>, raw: JsUint8Array) -> Option<JsString>;"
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
            get(): T;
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
            .contains("fn __mires_raw_create_effect(r#fn: JsFn<(), ()>);")
            && out
                .code
                .contains("pub fn create_effect<__M0>(r#fn: impl ::mires::IntoJsFn<(), (), __M0>)"),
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
        out.code.contains("fn __mires_raw_many_args(cb: JsValue);")
            && out
                .code
                .contains("pub fn many_args<__M0>(cb: impl ::mires::IntoJsArg<__M0>)"),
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
        out.code
            .contains("fn __mires_raw_is_sample(v: JsValue) -> bool;")
            && out
                .code
                .contains("pub fn is_sample<__M0>(v: impl ::mires::IntoJsArg<__M0>) -> bool"),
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
    // Phantom param `U` pruned, omitted default arg elided cleanly, explicit arg kept.
    assert!(
        out.code.contains("pub type Store<T = JsString>;")
            && out.code.contains("pub fn default_store() -> Store;")
            && out.code.contains("pub fn partial_store() -> Store<bool>;"),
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
        no_follow.code.contains("pub fn launch<")
            && no_follow
                .code
                .contains("fn __mires_raw_launch(opts: JsValue, helper: JsValue) -> JsValue;"),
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
        out.code
            .contains("fn __mires_raw_assert_present(v: JsValue);")
            && out
                .code
                .contains("pub fn assert_present<__M0>(v: impl ::mires::IntoJsArg<__M0>)")
            && out
                .code
                .contains("fn __mires_raw_assert_string(v: JsValue);")
            && out
                .code
                .contains("pub fn assert_string<__M0>(v: impl ::mires::IntoJsArg<__M0>)")
            && out
                .code
                .contains("fn __mires_raw_is_string(v: JsValue) -> bool;")
            && out
                .code
                .contains("pub fn is_string<__M0>(v: impl ::mires::IntoJsArg<__M0>) -> bool"),
        "{}",
        out.code
    );
    // `this` parameter stripped from both function and callback signature.
    assert!(
        out.code
            .contains("fn __mires_raw_bind_click(cb: JsFn<(f64,), ()>);")
            && out
                .code
                .contains("pub fn bind_click<__M0>(cb: impl ::mires::IntoJsFn<(f64,), (), __M0>)"),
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
            fallback(): Default;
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
    // Multi-overload callable interface lowers to an opaque callable handle (`pub type NavigateFunction;`)
    // with ergonomic `.call("/home")`, `.call_with("/home", opts)`, and `.call_delta(-1.0)`.
    assert!(
        out.code.contains("pub type NavigateFunction;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub fn call(&self, to: &str)")
            && out
                .code
                .contains("pub fn call_with(&self, to: &str, options: NavigateOptions)")
            && out.code.contains("pub fn call_delta(&self, delta: f64)"),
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
        "pub fn use_toggle() -> JsTuple2<bool, JsFn<(), ()>>;",
        "pub fn use_toggle_with(initial: bool) -> JsTuple2<bool, JsFn<(), ()>>;",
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

    // UseQueryOptions keeps all flattened fields (minus `suspense`), prunes dead `TError`, and preserves defaults!
    let opts = out
        .code
        .split("pub struct UseQueryOptions<TQueryFnData = JsValue, TData = TQueryFnData> {")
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
            config(): TConfig;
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

    // 3. Optional-param-only defaulted functions instantiate to defaults + split `_with` + emit `_typed`!
    assert!(
        out.code.contains("pub fn navigate(to: &str);"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub fn use_search() -> JsValue;")
            && out.code.contains("pub fn use_search_with(opts: SearchOpts) -> JsValue;")
            && out.code.contains(
                "pub fn use_search_typed<TRouter, TFrom, TSelected>(opts: Option<SearchOpts<TRouter, TFrom, TSelected>>) -> TSelected;"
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

#[test]
fn children_or_function_alias_promotes_to_react_node_in_rust_and_tsc() {
    // 1. Pure-Rust `.d.ts` path: generic `ChildrenOrFunction<T>` alias resolving to `JsValue`
    //    must unwrap/promote to `mires_react::ReactNode` for component `children` props.
    let dts = r#"
        import * as React from "react";

        export interface RenderProps {
            isPressed: boolean;
        }
        export type ChildrenOrFunction<T> = React.ReactNode | ((values: T) => React.ReactNode);
        export type NullableChildren<T> = ChildrenOrFunction<T> | null | undefined;

        export interface AriaButtonProps {
            label?: string;
            children?: ChildrenOrFunction<RenderProps>;
        }
        export interface RequiredChildProps {
            children: ChildrenOrFunction<RenderProps>;
        }
        export interface NullableChildProps {
            children: NullableChildren<RenderProps>;
        }

        export declare const AriaButton: React.FC<AriaButtonProps>;
        export declare const RequiredChild: React.FC<RequiredChildProps>;
        export declare const NullableChild: React.FC<NullableChildProps>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("react-aria-like".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("ChildrenOrFunction bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    let aria_btn = out
        .code
        .split("pub fn AriaButton(")
        .nth(1)
        .expect("AriaButton")
        .split(");")
        .next()
        .expect("AriaButton params");
    assert!(
        aria_btn.contains("children: Option<mires_react::ReactNode>,"),
        "expected promoted Option<ReactNode> for AriaButton:\n{aria_btn}"
    );
    let req_child = out
        .code
        .split("pub fn RequiredChild(")
        .nth(1)
        .expect("RequiredChild")
        .split(");")
        .next()
        .expect("RequiredChild params");
    assert!(
        req_child.contains("children: mires_react::ReactNode,"),
        "expected promoted ReactNode for RequiredChild:\n{req_child}"
    );
    let null_child = out
        .code
        .split("pub fn NullableChild(")
        .nth(1)
        .expect("NullableChild")
        .split(");")
        .next()
        .expect("NullableChild params");
    assert!(
        null_child.contains("children: Option<mires_react::ReactNode>,"),
        "expected promoted Option<ReactNode> for NullableChild:\n{null_child}"
    );

    // 2. `ts_resolve.cjs` path with real TypeScript compiler API: simplifies
    //    `ReactNode | ((values: T) => ReactNode)` on `children` directly to `React.ReactNode`.
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("mires-bindgen-children-fn-{unique}"));
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name":"@types/react","types":"index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        r#"
            export interface ReactElement { type: any; props: any; key: string | null; }
            export type ReactNode = ReactElement | string | number | boolean | null | undefined;
            export type FC<P = {}> = (props: P) => ReactElement | null;
            export namespace JSX { export interface Element extends ReactElement {} }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";
            export interface PressState { isPressed: boolean; }
            export type ChildrenOrFunction<T> = React.ReactNode | ((values: T) => React.ReactNode);
            export declare const PressButton: React.FC<{
                label?: string;
                children?: ChildrenOrFunction<PressState>;
            }>;
        "#,
    );
    let entry = root.join("index.d.ts");
    let tsc_dts = ts_resolve::resolve_with_tsc(&entry, true, &[]).expect("tsc resolve succeeds");
    assert!(
        tsc_dts.contains("children?: React.ReactNode"),
        "expected ts_resolve.cjs to simplify ChildrenOrFunction to React.ReactNode:\n{tsc_dts}"
    );
    let tsc_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("aria-tsc".to_owned()),
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen with tsc succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&tsc_out.code);
    assert!(
        tsc_out
            .code
            .contains("children: Option<mires_react::ReactNode>,"),
        "{}",
        tsc_out.code
    );
}

#[test]
fn multi_namespace_barrel_avoids_e0255_skips_react_class_imports_and_disambiguates_support_types() {
    // 1. Pure-Rust multi-namespace barrel (Radix UI pattern):
    //    - Root defines `Root`, `Trigger`, `TriggerComponent`, `SharedConfig`, and a React class
    //      component `LegacyWidget extends React.Component<...>`.
    //    - Nested `Dialog` defines const component `Root` and fn component `Trigger` -> `use super`
    //      must NOT import `Root`, `Trigger`, or `LegacyWidget` (zero E0255 / zero E0432).
    //    - Nested `Popover` defines both `interface Trigger` and `const Trigger: React.FC<...>`
    //      while inheriting `super::TriggerComponent` -> `allocate_component_ident` checks
    //      imported names and picks `Trigger2` cleanly.
    let dts = r#"
        import * as React from "react";

        export interface Root { id: string; }
        export interface Trigger { tag: string; }
        export interface TriggerComponent { weight: number; }
        export interface SharedConfig { enabled: boolean; }
        export declare class LegacyWidget extends React.Component<{ title: string }> {}

        export namespace Dialog {
            export interface DialogProps {
                config?: SharedConfig;
                open?: boolean;
            }
            export interface TriggerProps {
                asChild?: boolean;
            }
            export const Root: React.FC<DialogProps>;
            export function Trigger(props: TriggerProps): React.JSX.Element;
        }

        export namespace Popover {
            export interface Trigger { own: boolean; }
            export const Trigger: React.FC<{ open?: boolean }>;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ui-barrel".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("barrel bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    let dialog_mod = out
        .code
        .split("pub mod dialog {")
        .nth(1)
        .expect("dialog mod")
        .split("\npub mod popover {")
        .next()
        .expect("dialog mod body");
    let dialog_use_line = dialog_mod
        .lines()
        .find(|l| l.trim_start().starts_with("use super::"))
        .expect("dialog should import SharedConfig from super");
    assert!(
        dialog_use_line.contains("SharedConfig"),
        "expected SharedConfig import:\n{dialog_use_line}"
    );
    for forbidden in ["Root", "Trigger,", "Trigger}", "LegacyWidget"] {
        assert!(
            !dialog_use_line.contains(forbidden),
            "dialog `use super` must not import `{forbidden}`:\n{dialog_use_line}"
        );
    }
    assert!(
        dialog_mod.contains("pub fn Root(") && dialog_mod.contains("pub fn Trigger("),
        "expected Dialog Root & Trigger components:\n{dialog_mod}"
    );

    let popover_mod = out
        .code
        .split("pub mod popover {")
        .nth(1)
        .expect("popover mod");
    let popover_use_line = popover_mod
        .lines()
        .find(|l| l.trim_start().starts_with("use super::"))
        .expect("popover should have use super");
    assert!(
        !popover_use_line.contains("LegacyWidget"),
        "skipped React class component must not be imported:\n{popover_use_line}"
    );
    assert!(
        popover_mod.contains("pub struct Trigger {") && popover_mod.contains("pub fn Trigger2("),
        "Popover Trigger component must avoid colliding with local Trigger AND imported TriggerComponent:\n{popover_mod}"
    );

    // 2. `ts_resolve.cjs` symbol-identity support types & lifted > 200 cap:
    //    Two distinct sub-packages both define internal `interface InternalScope` with different
    //    fields, PLUS 215 distinct referenced internal support types.
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("mires-bindgen-support-cap-{unique}"));
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@pkg/a/package.json",
        r#"{"name":"@pkg/a","types":"index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@pkg/a/index.d.ts",
        r#"
            interface InternalScope { fromA: string; }
            export interface DialogA { scope: InternalScope; }
        "#,
    );
    write_rel(
        "node_modules/@pkg/b/package.json",
        r#"{"name":"@pkg/b","types":"index.d.ts"}"#,
    );
    let mut pkg_b_src = String::from("interface InternalScope { fromB: number; }\n");
    for i in 0..215 {
        pkg_b_src.push_str(&format!("interface SupportItem{i} {{ id{i}: number; }}\n"));
    }
    pkg_b_src.push_str("export interface DialogB {\n    scope: InternalScope;\n");
    for i in 0..215 {
        pkg_b_src.push_str(&format!("    item{i}: SupportItem{i};\n"));
    }
    pkg_b_src.push_str("}\n");
    write_rel("node_modules/@pkg/b/index.d.ts", &pkg_b_src);
    write_rel(
        "index.d.ts",
        r#"
            export * as A from "@pkg/a";
            export * as B from "@pkg/b";
        "#,
    );
    let entry = root.join("index.d.ts");
    let barrel_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("pkg-barrel".to_owned()),
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("barrel with >200 support types and colliding internals succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&barrel_out.code);
    assert!(
        barrel_out.code.contains("pub struct InternalScope {")
            && barrel_out.code.contains("pub from_a: JsString,")
            && barrel_out.code.contains("pub struct InternalScope_2 {")
            && barrel_out.code.contains("pub from_b: f64,"),
        "identically named internal types from distinct packages must disambiguate instead of clobbering:\n{}",
        barrel_out.code
    );
    assert!(
        barrel_out.code.contains("pub struct SupportItem214 {"),
        "support types beyond 200 must be emitted cleanly"
    );
}

#[test]
fn zod_style_generic_alias_inlining_nested_namespaces_3seg_extends_and_jsobject_dedup() {
    let dts = r#"
        export interface Item { label: string; }

        // Generic type aliases to container / callback / JsValue types used in #[js_interface] fields.
        export type List<T> = T[];
        export type Maybe<T> = T | null;
        export type Async<T> = Promise<T>;
        export type Handler<T> = (v: T) => void;
        export type OpaqueCond<T> = T extends string ? number : boolean;
        export type DefaultedList<T = Item> = T[];

        export interface Container {
            items: List<string>;
            maybeItem: Maybe<number>;
            asyncVal: Async<Item>;
            onChange?: Handler<string>;
            invoke: Handler<string>;
            raw: OpaqueCond<string>;
            defaulted: DefaultedList;
        }

        // Nested namespaces with identical leaf names (`core` vs `z.core`) + 3-segment `extends`.
        export namespace core {
            export interface CoreOnly { a: string; }
        }
        export namespace z {
            export namespace core {
                export interface ZCoreBase { b: number; }
            }
        }
        export namespace a {
            export namespace b {
                export interface DeepBase { d: string; }
            }
        }
        export interface RootChild extends z.core.ZCoreBase {
            c: boolean;
        }
        export interface ThreeSegChild extends a.b.DeepBase {
            e: number;
        }

        // Alias-to-JsObject in `extends` must resolve directly to `JsObject` (avoiding E0119).
        export type RecordBase = Record<string, unknown>;
        export type ChainedRecordBase = RecordBase;
        export interface DynamicShape extends ChainedRecordBase {
            tag: string;
        }

        // Lowercase class alongside same-named function.
        export declare class schema {
            parse(v: unknown): string;
        }
        export function schema(): schema;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("zod-like".to_owned()),
            ..BindgenOptions::default()
        },
    )
    .expect("zod-style bindings succeed");

    assert_valid_generated_rust(&out.code);

    // 1. Parameterized container/callback/JsValue aliases inlined in `#[js_interface]` fields.
    let container = out
        .code
        .split("pub struct Container {")
        .nth(1)
        .expect("Container")
        .split("\n}\n")
        .next()
        .expect("Container body");
    for expected in [
        "pub items: JsArray<JsString>,",
        "pub maybe_item: Option<f64>,",
        "pub async_val: TypedPromise<Item>,",
        "pub on_change: Option<JsFn<(JsString,), ()>>,",
        "pub invoke: JsFn<(JsString,), ()>,",
        "pub raw: JsValue,",
        "pub defaulted: JsArray<Item>,",
    ] {
        assert!(
            container.contains(expected),
            "missing inlined field `{expected}` in Container:\n{container}"
        );
    }

    // 2. Nested `z.core` isolated from root `core`, and 3-segment `extends` resolved cleanly.
    assert!(
        out.code
            .contains("#[js_interface(extends = z::core_ns::ZCoreBase)]\npub struct RootChild {"),
        "expected 3-segment extends z::core_ns::ZCoreBase:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[js_interface(extends = a::b::DeepBase)]\npub struct ThreeSegChild {"),
        "expected 3-segment extends a::b::DeepBase:\n{}",
        out.code
    );
    let root_core_mod = out
        .code
        .split("\npub mod core_ns {")
        .nth(1)
        .expect("root core_ns")
        .split("\npub mod z {")
        .next()
        .expect("root core_ns body");
    assert!(
        root_core_mod.contains("pub struct CoreOnly {")
            && !root_core_mod.contains("pub struct ZCoreBase"),
        "root core_ns must stay isolated from z.core:\n{root_core_mod}"
    );

    // 3. Alias pointing to JsObject emits `extends = JsObject` directly (no duplicate From).
    assert!(
        out.code
            .contains("#[js_interface(extends = JsObject)]\npub struct DynamicShape {"),
        "expected extends = JsObject on DynamicShape:\n{}",
        out.code
    );

    // 4. Lowercase opaque type alongside free function emitted cleanly.
    assert!(
        out.code.contains("pub type schema;") && out.code.contains("pub fn schema() -> schema;"),
        "{}",
        out.code
    );
}

#[test]
fn mui_style_overridable_string_union_and_discriminated_defaulted_textfield_props() {
    // 1. Pure-Rust `.d.ts` path: defaulted generic discriminated union (`TextFieldProps<Variant>`),
    //    open string union (`'primary' | 'secondary' | (string & {})`), and strict non-defaulted
    //    discriminated union.
    let dts = r#"
        import * as React from "react";

        export type TextFieldVariants = "outlined" | "filled" | "standard";
        export interface BaseTextFieldProps {
            label?: string;
            color?: "primary" | "secondary" | (string & {});
        }
        export interface OutlinedTextFieldProps extends BaseTextFieldProps {
            variant: "outlined";
            notched?: boolean;
        }
        export interface FilledTextFieldProps extends BaseTextFieldProps {
            variant: "filled";
            hiddenLabel?: boolean;
        }
        export interface StandardTextFieldProps extends BaseTextFieldProps {
            variant: "standard";
            underline?: boolean;
        }
        export type TextFieldProps<Variant extends TextFieldVariants = TextFieldVariants> =
            Variant extends "filled"
                ? FilledTextFieldProps
                : Variant extends "standard"
                    ? StandardTextFieldProps
                    : OutlinedTextFieldProps;

        export declare function TextField<Variant extends TextFieldVariants = "outlined">(
            props: TextFieldProps<Variant>
        ): React.JSX.Element;

        export type StrictUnionProps =
            | { kind: "alpha"; aOnly: number }
            | { kind: "beta"; bOnly: string };
        export declare const StrictComp: React.FC<StrictUnionProps>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("mui-like".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("MUI-like pure-Rust bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    let tf_params = out
        .code
        .split("pub fn TextField(")
        .nth(1)
        .expect("TextField")
        .split(");")
        .next()
        .expect("TextField params");
    assert!(
        tf_params.contains("variant: Option<String>,"),
        "defaulted generic discriminant `variant` must be optional:\n{tf_params}"
    );
    assert!(
        tf_params.contains("notched: Option<bool>,")
            && tf_params.contains("hidden_label: Option<bool>,")
            && tf_params.contains("underline: Option<bool>,"),
        "props from every arm of Variant constraint union must be available:\n{tf_params}"
    );
    assert!(
        tf_params.contains("Known values: `\"primary\"` | `\"secondary\"` (or any string)")
            && tf_params.contains("color: Option<String>,"),
        "open string union must normalize to String with Known values doc:\n{tf_params}"
    );

    // Non-generic discriminated union where every arm requires `kind` must keep `kind` required.
    let strict_params = out
        .code
        .split("pub fn StrictComp(")
        .nth(1)
        .expect("StrictComp")
        .split(");")
        .next()
        .expect("StrictComp params");
    assert!(
        strict_params.contains("kind: String,") && !strict_params.contains("kind: Option<String>,"),
        "strict non-defaulted discriminant must stay required:\n{strict_params}"
    );

    // 2. Real `ts_resolve.cjs` path: generic `OverridableStringUnion` alias + `TextField`
    //    defaulted generic conditional props evaluated across all union arms.
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("mires-bindgen-mui-tsc-{unique}"));
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name":"@types/react","types":"index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        r#"
            export interface ReactElement { type: any; props: any; key: string | null; }
            export type ReactNode = ReactElement | string | number | boolean | null | undefined;
            export type FC<P = {}> = (props: P) => ReactElement | null;
            export namespace JSX { export interface Element extends ReactElement {} }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";

            type Overwrite<T, U> = Omit<T, keyof U> & U;
            type GenerateStringUnion<T> = Extract<
                { [Key in keyof T]: true extends T[Key] ? Key : never }[keyof T],
                string
            >;
            type OverridableStringUnion<T extends string | number, U = {}> =
                GenerateStringUnion<Overwrite<Record<T, true>, U>>;

            export interface ButtonPropsVariantOverrides {}
            export interface ButtonPropsColorOverrides {}
            export interface ButtonPropsSizeOverrides {}

            export declare const MuiButton: React.FC<{
                variant?: OverridableStringUnion<"text" | "outlined" | "contained", ButtonPropsVariantOverrides>;
                color?: OverridableStringUnion<"primary" | "secondary" | "error", ButtonPropsColorOverrides>;
                size?: OverridableStringUnion<"small" | "medium" | "large", ButtonPropsSizeOverrides>;
                tone?: "warm" | "cool" | (string & {});
                disabled?: boolean;
            }>;

            export type TextFieldVariants = "outlined" | "filled" | "standard";
            interface BaseTF { label?: string; }
            interface OutlinedTF extends BaseTF { variant: "outlined"; notched?: boolean; }
            interface FilledTF extends BaseTF { variant: "filled"; hiddenLabel?: boolean; }
            interface StandardTF extends BaseTF { variant: "standard"; underline?: boolean; }
            type TextFieldProps<Variant extends TextFieldVariants = TextFieldVariants> =
                Variant extends "filled" ? FilledTF :
                Variant extends "standard" ? StandardTF :
                OutlinedTF;

            export declare function MuiTextField<Variant extends TextFieldVariants = "outlined">(
                props: TextFieldProps<Variant>
            ): React.JSX.Element;
        "#,
    );

    let entry = root.join("index.d.ts");
    let tsc_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("mui-tsc".to_owned()),
            use_mires_react: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("MUI tsc bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&tsc_out.code);

    let btn_params = tsc_out
        .code
        .split("pub fn MuiButton(")
        .nth(1)
        .expect("MuiButton")
        .split(");")
        .next()
        .expect("MuiButton params");
    for expected in [
        "variant: Option<String>,",
        "color: Option<String>,",
        "size: Option<String>,",
        "Known values: `\"warm\"` | `\"cool\"` (or any string)",
        "tone: Option<String>,",
    ] {
        assert!(
            btn_params.contains(expected),
            "missing `{expected}` on MuiButton:\n{btn_params}"
        );
    }
    for lit in [
        "`\"text\"`",
        "`\"outlined\"`",
        "`\"contained\"`",
        "`\"primary\"`",
        "`\"secondary\"`",
        "`\"error\"`",
        "`\"small\"`",
        "`\"medium\"`",
        "`\"large\"`",
    ] {
        assert!(
            btn_params.contains(lit),
            "missing literal {lit} in Allowed values doc on MuiButton:\n{btn_params}"
        );
    }
    assert!(
        !btn_params.contains("JsValue"),
        "MuiButton variant/color/size must not degrade to JsValue:\n{btn_params}"
    );

    let tf_tsc = tsc_out
        .code
        .split("pub fn MuiTextField(")
        .nth(1)
        .expect("MuiTextField")
        .split(");")
        .next()
        .expect("MuiTextField params");
    assert!(
        tf_tsc.contains("variant: Option<String>,")
            && tf_tsc.contains("notched: Option<bool>,")
            && tf_tsc.contains("hidden_label: Option<bool>,")
            && tf_tsc.contains("underline: Option<bool>,"),
        "MuiTextField must emit optional variant and all arm props:\n{tf_tsc}"
    );
}

#[test]
fn bloat_overhaul_dom_omit_csstype_collapse_stdlib_non_flattening_jsdoc_and_warning_hygiene() {
    // 1. `ts_resolve.cjs` bloat overhaul:
    //    - Custom `Omit<HTMLAttributes, ...>` mapped DOM props deduplicated to `#[props(html)]`
    //    - `csstype` interfaces collapsed to `mires_react::Style` / `extends = mires_react::Style`
    //    - Stdlib types (`String` branded, `Date`, `Blob`, `CustomEvent<D>`) never flattened
    //    - Giant MDN browser-compat tables & `**Syntax**:` stripped from JSDoc
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("mires-bindgen-bloat-{unique}"));
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/csstype/package.json",
        r#"{"name":"csstype","types":"index.d.ts"}"#,
    );
    write_rel(
        "node_modules/csstype/index.d.ts",
        r#"
            export interface StandardProperties<TLength = string | number> {
                /**
                 * Sets the foreground color.
                 *
                 * **Syntax**: `<color>`
                 *
                 * **Initial value**: `canvastext`
                 *
                 * | Chrome | Firefox | Safari | Edge |
                 * | :---: | :---: | :---: | :---: |
                 * | **1** | **1** | **1** | **12** |
                 *
                 * @see https://developer.mozilla.org/docs/Web/CSS/color
                 */
                color?: string;
                backgroundColor?: string;
                display?: string;
                margin?: TLength;
                padding?: TLength;
                width?: TLength;
                height?: TLength;
                opacity?: number;
                zIndex?: number;
                flexDirection?: string;
                justifyContent?: string;
                alignItems?: string;
            }
            export interface Properties<TLength = string | number> extends StandardProperties<TLength> {}
        "#,
    );
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name":"@types/react","types":"index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        r#"
            import * as CSS from "csstype";
            export interface CSSProperties extends CSS.Properties<string | number> {}
            export interface AriaAttributes {
                "aria-label"?: string;
                "aria-hidden"?: boolean;
                "aria-expanded"?: boolean;
            }
            export interface DOMAttributes<T> {
                children?: ReactNode;
                onClick?: (e: any) => void;
                onKeyDown?: (e: any) => void;
            }
            export interface HTMLAttributes<T> extends AriaAttributes, DOMAttributes<T> {
                id?: string;
                className?: string;
                title?: string;
                role?: string;
                tabIndex?: number;
                hidden?: boolean;
                draggable?: boolean;
                style?: CSSProperties;
            }
            export interface ReactElement { type: any; props: any; key: string | null; }
            export type ReactNode = ReactElement | string | number | boolean | null | undefined;
            export type FC<P = {}> = (props: P) => ReactElement | null;
            export namespace JSX { export interface Element extends ReactElement {} }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";
            import * as CSS from "csstype";

            type CustomOmit<T, K extends keyof any> = { [P in Exclude<keyof T, K>]: T[P] };
            type MakeCustom<T> = { [K in keyof T]?: T[K] | { get(): T[K] } };

            /**
             * Animated style bag.
             *
             * **Syntax**: `auto | <length>`
             *
             * | Chrome | Firefox | Safari |
             * | :---: | :---: | :---: |
             * | **21** | **28** | **9** |
             *
             * @see https://developer.mozilla.org/docs/Web/CSS/transform
             */
            export type MotionStyle = MakeCustom<CSS.Properties<string | number>> & {
                x?: number;
                y?: number;
            };

            export type PureCss = CSS.Properties<string | number>;

            export type BrandedId = string & { readonly __brand: unique symbol };
            export type MyDate = Date;
            export type MyBlob = Blob;
            export type MyCustomEvent<D> = CustomEvent<D>;
            export interface AppEvent extends CustomEvent<{ ok: boolean }> {
                source: string;
            }

            type MotionDivProps = CustomOmit<React.HTMLAttributes<HTMLDivElement>, "style"> & {
                animate?: number;
                style?: MotionStyle;
            };
            export declare const MotionDiv: React.FC<MotionDivProps>;
        "#,
    );

    let entry = root.join("index.d.ts");
    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("bloat-free".to_owned()),
            use_mires_react: true,
            use_mires_web: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bloat overhaul bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&out.code);

    // 1. CustomOmit<HTMLAttributes, ...> collapsed to #[props(html)] + own motion props only.
    assert!(
        out.code.contains("#[props(html)]\n    pub fn MotionDiv("),
        "expected #[props(html)] on MotionDiv:\n{}",
        out.code
    );
    let motion_params = out
        .code
        .split("pub fn MotionDiv(")
        .nth(1)
        .expect("MotionDiv")
        .split(");")
        .next()
        .expect("MotionDiv params");
    assert!(
        motion_params.contains("animate: Option<f64>,")
            && motion_params.contains("style: Option<MotionStyle>,"),
        "expected own MotionDiv props:\n{motion_params}"
    );
    for redundant_dom in [
        "class_name",
        "aria_label",
        "tab_index",
        "title",
        "role",
        "draggable",
    ] {
        assert!(
            !motion_params.contains(redundant_dom),
            "redundant omitted DOM prop `{redundant_dom}` leaked into MotionDiv:\n{motion_params}"
        );
    }

    // 2. MotionStyle collapsed to `extends = mires_react::Style` with ONLY x/y own props,
    //    and PureCss collapsed to `mires_react::Style`.
    assert!(
        out.code
            .contains("#[js_interface(extends = mires_react::Style)]\npub struct MotionStyle {"),
        "expected MotionStyle to extend mires_react::Style:\n{}",
        out.code
    );
    let motion_style = out
        .code
        .split("pub struct MotionStyle {")
        .nth(1)
        .expect("MotionStyle")
        .split("\n}\n")
        .next()
        .expect("MotionStyle body");
    assert!(
        motion_style.contains("pub x: Option<f64>,")
            && motion_style.contains("pub y: Option<f64>,")
            && !motion_style.contains("background_color")
            && !motion_style.contains("flex_direction"),
        "MotionStyle must contain only non-CSS own props:\n{motion_style}"
    );
    assert!(
        out.code.contains("pub type PureCss = mires_react::Style;"),
        "PureCss must collapse to mires_react::Style:\n{}",
        out.code
    );

    // 3. Stdlib types never flattened into String.prototype / Date.prototype / Event.prototype.
    assert!(
        out.code.contains("pub type BrandedId = JsString;"),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("pub type MyDate = JsValue;")
            && out.code.contains("pub type MyBlob = JsValue;"),
        "{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[js_interface(extends = mires_web::Event)]\npub struct MyCustomEvent<D> {")
            && out.code.contains("pub detail: D,"),
        "CustomEvent<D> must extend Event and preserve detail:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[js_interface(extends = mires_web::Event)]\npub struct AppEvent {"),
        "AppEvent must extend Event without flattening Event.prototype:\n{}",
        out.code
    );
    for forbidden_proto in [
        "anchor",
        "blink",
        "to_date_string",
        "array_buffer",
        "stop_propagation",
    ] {
        assert!(
            !out.code.contains(forbidden_proto),
            "stdlib prototype member `{forbidden_proto}` must not be flattened:\n{}",
            out.code
        );
    }

    // 4. Giant MDN tables / `**Syntax**:` / `@see developer.mozilla.org` stripped from JSDoc.
    assert!(
        out.code.contains("/// Animated style bag."),
        "summary JSDoc line should be kept:\n{}",
        out.code
    );
    for noisy_doc in ["| Chrome |", "**Syntax**:", "developer.mozilla.org"] {
        assert!(
            !out.code.contains(noisy_doc),
            "MDN bloat `{noisy_doc}` must be trimmed from JSDoc:\n{}",
            out.code
        );
    }
}

#[test]
fn warning_deduplication_and_include_parser_warning_pruning() {
    // 1. Parser warnings from pruned declarations (`DeadIface`) are discarded under `--include`,
    //    while repeated warnings on retained items collapse into counted summaries.
    let noisy_dts = r#"
        export interface DeadIface {
            [Symbol.iterator](): Iterator<string>;
            [Symbol.toStringTag]: string;
            bad: MissingDead;
        }
        export interface LiveIface {
            [Symbol.iterator](): Iterator<string>;
            [Symbol.toStringTag]: string;
            a: MissingLive;
            b: MissingLive;
            c: MissingLive;
            d: MissingLive;
        }
    "#;
    let pruned_out = generate_from_dts(
        noisy_dts,
        &BindgenOptions {
            module: Some("warn-hygiene".to_owned()),
            include: vec!["LiveIface".to_owned()],
            ..BindgenOptions::default()
        },
    )
    .expect("warning hygiene bindgen succeeds");

    assert_valid_generated_rust(&pruned_out.code);
    assert!(
        !pruned_out
            .warnings
            .iter()
            .any(|w| w.contains("MissingDead")),
        "warnings from pruned DeadIface must not appear: {:?}",
        pruned_out.warnings
    );
    assert_eq!(
        pruned_out.warnings.len(),
        2,
        "expected exactly 2 deduplicated warnings (computed key x2 + MissingLive x4), got: {:?}",
        pruned_out.warnings
    );
    assert!(
        pruned_out.warnings.iter().any(|w| {
            w.contains("skipped computed interface member key")
                && w.contains("(2 occurrences; first at line")
        }),
        "expected deduplicated parser warning with count and first line: {:?}",
        pruned_out.warnings
    );
    assert!(
        pruned_out
            .warnings
            .iter()
            .any(|w| w.contains("MissingLive") && w.contains("(4 occurrences)")),
        "expected deduplicated MissingLive warning with count: {:?}",
        pruned_out.warnings
    );

    // 2. React prop-prefixed identical degradations across multiple components collapse with
    //    `(N occurrences; first at `Comp.prop`)`.
    let react_dts = r#"
        import * as React from "react";
        export declare const First: React.FC<{ val?: UnknownShared }>;
        export declare const Second: React.FC<{ val?: UnknownShared }>;
        export declare const Third: React.FC<{ other?: UnknownShared }>;
    "#;
    let react_out = generate_from_dts(
        react_dts,
        &BindgenOptions {
            module: Some("react-warn".to_owned()),
            use_mires_react: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react warning dedup succeeds");
    assert_eq!(
        react_out.warnings.len(),
        1,
        "expected 3 identical prop degradations to collapse into 1 summary: {:?}",
        react_out.warnings
    );
    assert!(
        react_out.warnings[0].contains("UnknownShared")
            && react_out.warnings[0].contains("(3 occurrences; first at `First.val`)"),
        "{:?}",
        react_out.warnings
    );
}

#[test]
fn v2_generic_hook_form_builder_callable_props_and_watch_overloads() {
    let dts = r#"
        export type FieldValues = Record<string, unknown>;

        export interface RegisterOptions {
            required?: boolean;
            minLength?: number;
        }

        export interface UseFormRegisterReturn {
            name: string;
        }

        export type UseFormRegister<TFieldValues extends FieldValues> = (
            name: string,
            options?: RegisterOptions
        ) => UseFormRegisterReturn;

        export interface UseFormWatch<TFieldValues extends FieldValues> {
            (): TFieldValues;
            (name: string): unknown;
            (names: string[]): unknown[];
        }

        export interface UseFormProps<
            TFieldValues extends FieldValues = FieldValues,
            TContext = any,
            TTransformedValues = TFieldValues
        > {
            defaultValues?: TFieldValues;
            mode?: string;
            onReset?: () => void;
        }

        export interface UseFormReturn<
            TFieldValues extends FieldValues = FieldValues,
            TContext = any,
            TTransformedValues = TFieldValues
        > {
            register: UseFormRegister<TFieldValues>;
            watch: UseFormWatch<TFieldValues>;
            reset(values?: TTransformedValues): void;
        }

        export function useForm<
            TFieldValues extends FieldValues = FieldValues,
            TContext = any,
            TTransformedValues = TFieldValues
        >(
            props?: UseFormProps<TFieldValues, TContext, TTransformedValues>
        ): UseFormReturn<TFieldValues, TContext, TTransformedValues>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("form-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("v2 form-hook bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    // 1. Dead `TContext` pruned across `UseFormProps` & `UseFormReturn`, and `TTransformedValues`
    //    pruned from `UseFormProps` where it never appears!
    assert!(
        out.code
            .contains("pub struct UseFormProps<TFieldValues = FieldValues> {"),
        "expected dead TContext & TTransformedValues pruned from UseFormProps:\n{}",
        out.code
    );
    assert!(
        out.code.contains(
            "pub struct UseFormReturn<TFieldValues = FieldValues, TTransformedValues = TFieldValues> {"
        ),
        "expected dead TContext pruned from UseFormReturn:\n{}",
        out.code
    );

    // 2. Optional callback property `onReset?` stays a builder field on `UseFormProps`.
    assert!(
        out.code.contains("pub on_reset: Option<JsFn<(), ()>>,"),
        "optional callback property should stay a struct field:\n{}",
        out.code
    );

    // 3. `useForm` instantiates defaulted optional-only generics to zero-turbofish primary
    //    `use_form()` + `use_form_with(props: UseFormProps)` AND emits `use_form_typed<...>`.
    for expected in [
        "pub fn use_form() -> UseFormReturn;",
        "pub fn use_form_with(props: UseFormProps) -> UseFormReturn;",
        "pub fn use_form_typed<TFieldValues, TTransformedValues>(props: Option<UseFormProps<TFieldValues>>) -> UseFormReturn<TFieldValues, TTransformedValues>;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // 4. Non-optional pure callable properties (`register`, `watch`) promoted to direct
    //    `#[js(method = "...")]` methods with trailing-optional split and descriptive overloads!
    for expected in [
        r#"#[js(method = "register")]"#,
        "pub fn register(&self, name: &str) -> UseFormRegisterReturn;",
        "pub fn register_with(&self, name: &str, options: RegisterOptions) -> UseFormRegisterReturn;",
        r#"#[js(method = "watch")]"#,
        "pub fn watch(&self) -> TFieldValues;",
        "pub fn watch_name(&self, name: &str) -> JsValue;",
        "pub fn watch_names(&self, names: JsArray<JsString>) -> JsArray<JsValue>;",
        r#"#[js(method = "reset")]"#,
        "pub fn reset(&self);",
        "pub fn reset_with(&self, values: TTransformedValues);",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // 5. Verify `ts_resolve.cjs` preserves multi-overload callable properties end-to-end too!
    let root = make_temp_test_dir("v2-form-tsc");
    let entry = root.join("index.d.ts");
    std::fs::write(&entry, dts).expect("write index.d.ts");
    let tsc_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("form-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("v2 form-hook with ts_resolve succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&tsc_out.code);
    for expected in [
        "pub fn use_form() -> UseFormReturn;",
        "pub fn use_form_with(props: UseFormProps) -> UseFormReturn;",
        "pub fn register(&self, name: &str) -> UseFormRegisterReturn;",
        "pub fn register_with(&self, name: &str, options: RegisterOptions) -> UseFormRegisterReturn;",
        "pub fn watch(&self) -> TFieldValues;",
        "pub fn watch_name(&self, name: &str) -> JsValue;",
        "pub fn watch_names(&self, names: JsArray<JsString>) -> JsArray<JsValue>;",
    ] {
        assert!(
            tsc_out.code.contains(expected),
            "missing `{expected}` in ts_resolve output:\n{}",
            tsc_out.code
        );
    }
}

#[test]
fn v2_generic_hook_query_4_generics_3_overloads_dedup_and_linked_unification() {
    let dts = r#"
        export interface DefaultError {
            message: string;
        }
        export type QueryKey = ReadonlyArray<unknown>;
        export declare class QueryClient {
            invalidateQueries(): void;
        }

        export interface UseQueryOptions<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData,
            TQueryKey extends QueryKey = QueryKey
        > {
            queryKey: TQueryKey;
            queryFn?: () => Promise<TQueryFnData>;
            select?: (data: TQueryFnData) => TData;
            onError?: (err: TError) => void;
            enabled?: boolean;
        }

        export interface UseQueryResult<
            TData = unknown,
            TError = DefaultError
        > {
            data: TData | undefined;
            error: TError | null;
            isLoading: boolean;
        }

        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData,
            TQueryKey extends QueryKey = QueryKey
        >(
            options: UseQueryOptions<TQueryFnData, TError, TData, TQueryKey>,
            queryClient?: QueryClient
        ): UseQueryResult<TData, TError>;
        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData,
            TQueryKey extends QueryKey = QueryKey
        >(
            options: UseQueryOptions<TQueryFnData, TError, TData, TQueryKey>,
            queryClient?: QueryClient
        ): UseQueryResult<TData, TError>;
        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData,
            TQueryKey extends QueryKey = QueryKey
        >(
            options: UseQueryOptions<TQueryFnData, TError, TData, TQueryKey>,
            queryClient?: QueryClient
        ): UseQueryResult<TData, TError>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("query-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("v2 query-hook bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    // 1. All 3 identical-after-lowering overloads collapse to 1 (zero `use_query_2`/`use_query_3`).
    assert!(
        !out.code.contains("use_query_2") && !out.code.contains("use_query_3"),
        "duplicate overloads must collapse:\n{}",
        out.code
    );

    // 2. Primary binding unifies `TData = TQueryFnData`, defaults `TError = DefaultError` and
    //    `TQueryKey = QueryKey`, splits optional `queryClient?`, and emits `use_query_typed`.
    for expected in [
        "pub fn use_query<TQueryFnData>(options: UseQueryOptions<TQueryFnData>) -> UseQueryResult<TQueryFnData>;",
        "pub fn use_query_with<TQueryFnData>(options: UseQueryOptions<TQueryFnData>, query_client: QueryClient) -> UseQueryResult<TQueryFnData>;",
        "pub fn use_query_typed<TQueryFnData, TError, TData, TQueryKey>(options: UseQueryOptions<TQueryFnData, TError, TData, TQueryKey>, query_client: Option<QueryClient>) -> UseQueryResult<TData, TError>;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
}

#[test]
fn v2_hybrid_callable_const_module_and_value_level_store_handle() {
    let dts = r#"
        export interface ToastData {
            duration?: number;
            description?: string;
        }

        export declare const toast: ((message: string, data?: ToastData) => string) & {
            success(message: string, data?: ToastData): string;
            error(message: string, data?: ToastData): string;
            dismiss(id?: string): void;
        };

        export interface StoreApi<T> {
            getState(): T;
            setState(partial: T, replace?: boolean): void;
            subscribe(listener: (state: T) => void): () => void;
        }

        export interface UseBoundStore<T> extends StoreApi<T> {
            (): T;
            <U>(selector: (state: T) => U): U;
        }

        export function create<T>(initializer: () => T): UseBoundStore<T>;
    "#;

    let check_code = |code: &str, label: &str| {
        assert_valid_generated_rust(code);

        // 1. Module-exported hybrid callable `const toast`: value-namespace `pub fn toast` +
        //    `pub fn toast_with` AND module-namespace `pub mod toast { success, success_with, ... }`.
        for expected in [
            r#"#[js(call = "toast")]"#,
            "pub fn toast(message: &str) -> JsString;",
            "pub fn toast_with(message: &str, data: ToastData) -> JsString;",
            "pub mod toast {",
            r#"#[js(call = "toast.success")]"#,
            "pub fn success(message: &str) -> JsString;",
            "pub fn success_with(message: &str, data: ToastData) -> JsString;",
            r#"#[js(call = "toast.error")]"#,
            "pub fn error(message: &str) -> JsString;",
            "pub fn error_with(message: &str, data: ToastData) -> JsString;",
            r#"#[js(call = "toast.dismiss")]"#,
            "pub fn dismiss();",
            "pub fn dismiss_with(id: &str);",
        ] {
            assert!(
                code.contains(expected),
                "[{label}] missing `{expected}` in:\n{code}"
            );
        }

        // 2. Value-level hybrid callable handle `UseBoundStore<T>`: opaque handle with `.call()`
        //    + `.call_selector<U>(...)` AND `#[js(method = "...")]` (`get_state`, `set_state`,
        //    `set_state_with`, `subscribe`).
        for expected in [
            "pub type UseBoundStore<T>;",
            r#"#[js(method = "getState")]"#,
            "pub fn get_state(&self) -> T;",
            r#"#[js(method = "setState")]"#,
            "pub fn set_state(&self, partial: T);",
            "pub fn set_state_with(&self, partial: T, replace: bool);",
            r#"#[js(method = "subscribe")]"#,
            "fn __mires_raw_subscribe(&self, listener: JsFn<(T,), ()>) -> JsFn<(), ()>;",
            "pub fn subscribe<__M0>(&self, listener: impl ::mires::IntoJsFn<(T,), (), __M0>) -> JsFn<(), ()>",
            "pub fn call(&self) -> T",
            "pub fn call_selector<U>(&self, selector: JsFn<(T,), U>) -> U",
            "pub fn create<T>(initializer: JsFn<(), T>) -> UseBoundStore<T>;",
        ] {
            assert!(
                code.contains(expected),
                "[{label}] missing `{expected}` in:\n{code}"
            );
        }
    };

    // Pure-Rust `.d.ts` pipeline
    let pure_out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("hybrid-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("pure-Rust hybrid bindgen succeeds");
    check_code(&pure_out.code, "pure-rust");

    // `ts_resolve.cjs` end-to-end pipeline
    let root = make_temp_test_dir("v2-hybrid-tsc");
    let entry = root.join("index.d.ts");
    std::fs::write(&entry, dts).expect("write index.d.ts");
    let tsc_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("hybrid-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tsc hybrid bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    check_code(&tsc_out.code, "ts-resolve");
}

#[test]
fn v2_whole_graph_phantom_generic_pruning_and_trailing_opt_collision_guard() {
    let dts = r#"
        // Chained phantom generics across Interface -> TypeAliasObject -> Class + self-cycle.
        export interface Inner<TLive, TDead> {
            value: TLive;
        }
        export type Wrapper<TLive, TDead = string> = {
            inner: Inner<TLive, TDead>;
        };
        export declare class GraphNode<TKeep, TPhantom = number> {
            item(): Wrapper<TKeep, TPhantom>;
            next(): GraphNode<TKeep, TPhantom> | null;
        }

        // Trailing optional collision guard: real `connectWith` already exists!
        export function connect(url: string, timeout?: number): void;
        export function connectWith(url: string, token: string): void;

        // Multi-optional (`o >= 2`) keeps Option<...> parameters on `_with`.
        export function send(payload: string, retries?: number, compress?: boolean): void;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("graph-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("v2 phantom + collision guard bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    // 1. Whole-graph fixed-point pruning strips `TDead` & `TPhantom` at declarations AND sites!
    for expected in [
        "pub struct Inner<TLive> {",
        "pub struct Wrapper<TLive> {",
        "pub inner: Inner<TLive>,",
        "pub type GraphNode<TKeep>;",
        "pub fn item(&self) -> Wrapper<TKeep>;",
        "pub fn next(&self) -> Option<GraphNode<TKeep>>;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
    assert!(
        !out.code.contains("TDead") && !out.code.contains("TPhantom"),
        "phantom generic params must be completely pruned:\n{}",
        out.code
    );

    // 2. Real `connectWith` keeps `pub fn connect_with`, while `connect`'s optional companion
    //    avoids colliding by allocating `connect_with_2`.
    for expected in [
        "pub fn connect(url: &str);",
        "pub fn connect_with_2(url: &str, timeout: f64);",
        r#"#[js(call = "connectWith")]"#,
        "pub fn connect_with(url: &str, token: &str);",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    // 3. Multi-optional (`o == 2`) emits required-only `send` + `send_with` with `Option<...>`.
    for expected in [
        "pub fn send(payload: &str);",
        "pub fn send_with(payload: &str, retries: Option<f64>, compress: Option<bool>);",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
}

#[test]
fn v2_local_source_infer_module_specifier_uses_relative_posix_path() {
    // 1. Relative local source paths normalize to `./...` (or `../...`).
    assert_eq!(
        infer_module_specifier(Path::new("src/bridge.tsx")).as_deref(),
        Some("./src/bridge.tsx")
    );
    assert_eq!(
        infer_module_specifier(Path::new("./src/bridge.ts")).as_deref(),
        Some("./src/bridge.ts")
    );
    assert_eq!(
        infer_module_specifier(Path::new("../web/bridge.jsx")).as_deref(),
        Some("../web/bridge.jsx")
    );

    // 2. Absolute local `.tsx` inside a project with `package.json` must return `./src/bridge.tsx`,
    //    NEVER the app's own npm package name from `package.json`!
    let root = make_temp_test_dir("v2-local-specifier");
    std::fs::write(root.join("package.json"), r#"{"name": "my-app-root"}"#).expect("pkg.json");
    std::fs::create_dir_all(root.join("src")).expect("mkdir src");
    let bridge = root.join("src").join("bridge.tsx");
    std::fs::write(&bridge, "export function hello(): void {}\n").expect("write bridge.tsx");
    let dts = root.join("src").join("types.d.ts");
    std::fs::write(&dts, "export declare function hello(): void;\n").expect("write types.d.ts");
    let nm_ts = root.join("node_modules").join("dep-pkg").join("index.ts");
    std::fs::create_dir_all(nm_ts.parent().expect("parent")).expect("mkdir nm");
    std::fs::write(&nm_ts, "export function dep(): void {}\n").expect("write dep");

    assert_eq!(
        infer_module_specifier(&bridge).as_deref(),
        Some("./src/bridge.tsx")
    );
    let resolved = resolve_entry_point_from("src/bridge.tsx", &root).expect("resolve bridge.tsx");
    assert_eq!(
        resolved.inferred_module.as_deref(),
        Some("./src/bridge.tsx")
    );

    // 3. `.d.ts` files outside `node_modules/` continue to resolve from ancestor `package.json`.
    assert_eq!(infer_module_specifier(&dts).as_deref(), Some("my-app-root"));

    // 4. `.ts` files inside `node_modules/` still resolve to their bare npm package name.
    assert_eq!(infer_module_specifier(&nm_ts).as_deref(), Some("dep-pkg"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tsc_preserves_declaration_merged_interface_and_type_alongside_hybrid_callable_const() {
    let dts = r#"
        export interface foo {
            bar: number;
        }
        export const foo: ((x: number) => void) & { baz(): string; };

        export type qux = {
            flag: boolean;
        };
        export const qux: ((s: string) => number) & { reset(): void; };

        export interface plain {
            count: number;
        }
        export const plain: { label: string };

        export function useFoo(input: foo): number;
    "#;

    let check_code = |code: &str, label: &str| {
        assert_valid_generated_rust(code);

        // Merged `interface foo` + hybrid callable `const foo`:
        // `pub struct foo` (type ns) + `pub fn foo` (value ns) + `pub mod foo_ns` (type ns, disambiguated).
        for expected in [
            "pub struct foo {",
            "pub bar: f64,",
            r#"#[js(call = "foo")]"#,
            "pub fn foo(x: f64);",
            "pub mod foo_ns {",
            r#"#[js(call = "foo.baz")]"#,
            "pub fn baz() -> JsString;",
            "pub struct qux {",
            "pub flag: bool,",
            r#"#[js(call = "qux")]"#,
            "pub fn qux(s: &str) -> f64;",
            "pub mod qux_ns {",
            r#"#[js(call = "qux.reset")]"#,
            "pub fn reset();",
            "pub struct plain {",
            "pub count: f64,",
            r#"#[js(get = "plain")]"#,
            "pub fn plain() -> JsObject;",
            "pub fn use_foo(input: foo) -> f64;",
        ] {
            assert!(
                code.contains(expected),
                "[{label}] missing `{expected}` in:\n{code}"
            );
        }
        assert!(
            !code.contains("pub struct foo_") && !code.contains("pub mod foo {"),
            "[{label}] merged interface/namespace must stay collision-free (`struct foo` + `mod foo_ns`):\n{code}"
        );
    };

    // 1. Pure-Rust pipeline
    let pure_out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("merged-hybrid".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("pure-Rust merged hybrid bindgen succeeds");
    check_code(&pure_out.code, "pure-rust");

    // 2. Real TypeScript compiler API (`ts_resolve.cjs`) end-to-end pipeline
    let root = make_temp_test_dir("merged-hybrid-tsc");
    let entry = root.join("index.d.ts");
    std::fs::write(&entry, dts).expect("write index.d.ts");

    let flattened = ts_resolve::resolve_with_tsc(&entry, false, &[])
        .expect("ts_resolve.cjs flattens merged interface + hybrid callable const");
    for expected in [
        "export interface foo {",
        "bar: number;",
        "export declare function foo(x: number): void;",
        "export declare namespace foo {",
        "export function baz(): string;",
        "export interface qux {",
        "flag: boolean;",
        "export declare function qux(s: string): number;",
        "export declare namespace qux {",
        "export function reset(): void;",
        "export interface plain {",
        "count: number;",
        "export declare const plain:",
    ] {
        assert!(
            flattened.contains(expected),
            "ts_resolve.cjs output missing `{expected}`:\n{flattened}"
        );
    }

    let tsc_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("merged-hybrid".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tsc merged hybrid bindgen succeeds");
    check_code(&tsc_out.code, "ts-resolve");

    // 3. `--include useFoo` retains `interface foo` as a supporting type without leaking
    //    unrequested `foo` / `foo.baz` value exports.
    let filtered = ts_resolve::resolve_with_tsc(&entry, false, &["useFoo".to_owned()])
        .expect("ts_resolve --include useFoo succeeds");
    assert!(
        filtered.contains("interface foo {") && filtered.contains("bar: number;"),
        "expected supporting `interface foo` in --include output:\n{filtered}"
    );
    assert!(
        !filtered.contains("function foo(") && !filtered.contains("namespace foo"),
        "unrequested value bindings for `foo` must not leak into support queue:\n{filtered}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn keyword_escaped_companion_and_overload_idents_omit_double_underscore() {
    let dts = r#"
        export function type(value: string, opt?: number): void;
        export function type(value: string, mode: boolean): void;
        export function match(input: string, flags?: string): boolean;
        export function move(x: number, y?: number): void;
        export function self(name: string, extra?: number): void;
        export function loop<T = unknown>(seed: string): T;

        export class Matcher {
            self(input: string, flags?: string): boolean;
            type(value: string, opt?: number): void;
            match(input: string, flags?: string): boolean;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("kw-companions".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("keyword companion bindgen succeeds");

    assert_valid_generated_rust(&out.code);

    for expected in [
        "pub fn type_(value: &str);",
        "pub fn type_with(value: &str, opt: f64);",
        "pub fn type_mode(value: &str, mode: bool);",
        "pub fn match_(input: &str) -> bool;",
        "pub fn match_with(input: &str, flags: &str) -> bool;",
        "pub fn move_(x: f64);",
        "pub fn move_with(x: f64, y: f64);",
        "pub fn self_(name: &str);",
        "pub fn self_with(name: &str, extra: f64);",
        "pub fn loop_(seed: &str) -> JsValue;",
        "pub fn loop_typed<T>(seed: &str) -> T;",
        "pub fn self_(&self, input: &str) -> bool;",
        "pub fn self_with(&self, input: &str, flags: &str) -> bool;",
        "pub fn r#type(&self, value: &str);",
        "pub fn type_with(&self, value: &str, opt: f64);",
        "pub fn r#match(&self, input: &str) -> bool;",
        "pub fn match_with(&self, input: &str, flags: &str) -> bool;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    for forbidden in ["type__", "match__", "move__", "self__", "loop__"] {
        assert!(
            !out.code.contains(forbidden),
            "must not emit double-underscore keyword companion `{forbidden}`:\n{}",
            out.code
        );
    }

    // Collision guard still protects an existing `typeWith` export by disambiguating `type`'s
    // optional companion to `type_with_2`.
    let collision_dts = r#"
        export function type(value: string, opt?: number): void;
        export function typeWith(value: string, label: string): void;
    "#;
    let collision_out = generate_from_dts(
        collision_dts,
        &BindgenOptions {
            module: Some("kw-collision".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("keyword companion collision guard succeeds");

    assert_valid_generated_rust(&collision_out.code);
    for expected in [
        r#"#[js(call = "type")]"#,
        "pub fn type_(value: &str);",
        "pub fn type_with_2(value: &str, opt: f64);",
        r#"#[js(call = "typeWith")]"#,
        "pub fn type_with(value: &str, label: &str);",
    ] {
        assert!(
            collision_out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            collision_out.code
        );
    }
    assert!(
        !collision_out.code.contains("type__"),
        "must not emit double underscore on collision fallback:\n{}",
        collision_out.code
    );
}

#[derive(Clone, Copy, Default)]
struct CargoCheckDeps {
    mires_react: bool,
    mires_web: bool,
}

/// Compiles generated Rust bindings (plus optional caller smoke code) in a real standalone crate
/// against the workspace's `mires` / `mires-react` / `mires-web` path dependencies via
/// `cargo check`, sharing one temp target directory so repeated checks finish in a fraction of a
/// second.
fn assert_cargo_check_passes(
    label: &str,
    generated_code: &str,
    smoke_code: &str,
    deps: CargoCheckDeps,
) {
    assert_valid_generated_rust(generated_code);

    let crate_dir = make_temp_test_dir(&format!("cargo-check-{label}"));
    let src_dir = crate_dir.join("src");
    std::fs::create_dir_all(&src_dir).expect("create temp src dir");

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ecosystem_dir = manifest_dir
        .parent()
        .expect("ecosystem dir is parent of mires-bindgen");
    let repo_root = ecosystem_dir
        .parent()
        .expect("repo root is parent of ecosystem");
    let toml_path = |p: &Path| p.to_string_lossy().replace('\\', "/");

    let pkg_name = format!(
        "bindgen_check_{}",
        label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            })
            .collect::<String>()
    );
    let mut cargo_toml = format!(
        "[workspace]\n\n[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmires = {{ path = \"{}\" }}\n",
        toml_path(&repo_root.join("mires"))
    );
    if deps.mires_react {
        cargo_toml.push_str(&format!(
            "mires-react = {{ path = \"{}\" }}\n",
            toml_path(&ecosystem_dir.join("mires-react"))
        ));
    }
    if deps.mires_web {
        cargo_toml.push_str(&format!(
            "mires-web = {{ path = \"{}\" }}\n",
            toml_path(&ecosystem_dir.join("mires-web"))
        ));
    }

    std::fs::write(crate_dir.join("Cargo.toml"), cargo_toml).expect("write Cargo.toml");
    std::fs::write(src_dir.join("generated.rs"), generated_code).expect("write generated.rs");
    let lib_rs = format!("pub mod generated;\n{smoke_code}\n");
    std::fs::write(src_dir.join("lib.rs"), lib_rs).expect("write lib.rs");

    let shared_target_dir = std::env::temp_dir().join("mires-bindgen-cargo-check-target");
    let output = std::process::Command::new(env!("CARGO"))
        .arg("check")
        .arg("--offline")
        .arg("--manifest-path")
        .arg(crate_dir.join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", &shared_target_dir)
        .output()
        .expect("invoke cargo check");

    let _ = std::fs::remove_dir_all(&crate_dir);

    assert!(
        output.status.success(),
        "cargo check failed for `{label}`:\n--- stderr ---\n{}\n--- generated.rs ---\n{generated_code}\n--- smoke ---\n{smoke_code}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn blocker_01_cva_size_color_variants_survive_button_html_attributes_strict() {
    let root = make_temp_test_dir("blocker-01-cva-variants");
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
    // Include `HTMLAttributes.color?: string` AND `InputHTMLAttributes.size?: number` to verify
    // `InputHTMLAttributes.size` never leaks into `ButtonHTMLAttributes` and narrowed CVA `color`
    // variants never collide with `HTMLAttributes.color`.
    write_rel(
        "node_modules/@types/react/index.d.ts",
        r#"
            export = React;
            export as namespace React;
            declare namespace React {
                type ReactNode = string | number | boolean | null | undefined | ReactElement;
                interface ReactElement { type: unknown; props: unknown; key: string | null; }
                interface DOMAttributes<T> { children?: ReactNode; onClick?: (e: T) => void; }
                interface AriaAttributes { "aria-label"?: string; "aria-disabled"?: boolean; }
                interface HTMLAttributes<T> extends AriaAttributes, DOMAttributes<T> {
                    id?: string;
                    className?: string;
                    title?: string;
                    color?: string;
                    tabIndex?: number;
                }
                interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> {
                    disabled?: boolean;
                    type?: "button" | "submit" | "reset";
                    formAction?: string;
                }
                interface InputHTMLAttributes<T> extends HTMLAttributes<T> {
                    size?: number;
                    value?: string | number;
                    checked?: boolean;
                }
                type FC<P = {}> = (props: P) => ReactElement | null;
                namespace JSX {
                    interface Element extends ReactElement {}
                    interface IntrinsicElements {
                        button: ButtonHTMLAttributes<HTMLButtonElement>;
                        input: InputHTMLAttributes<HTMLInputElement>;
                    }
                }
            }
            declare global {
                namespace JSX {
                    interface Element extends React.ReactElement {}
                    interface IntrinsicElements {
                        button: React.ButtonHTMLAttributes<HTMLButtonElement>;
                        input: React.InputHTMLAttributes<HTMLInputElement>;
                    }
                }
            }
        "#,
    );
    write_rel(
        "button.tsx",
        r#"
            import * as React from "react";

            type ConfigSchema = Record<string, Record<string, string>>;
            type ConfigVariants<T extends ConfigSchema> = {
                [Variant in keyof T]?: keyof T[Variant] | null | undefined;
            };
            type VariantProps<Component extends (...args: any[]) => any> = Omit<
                Exclude<Parameters<Component>[0], undefined>,
                "class" | "className"
            >;
            declare function cva<T extends ConfigSchema>(
                base: string,
                config?: { variants?: T }
            ): (props?: ConfigVariants<T> & { class?: string; className?: string }) => string;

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
                    color: {
                        primary: "text-blue",
                        secondary: "text-gray",
                    },
                },
            });

            export interface ButtonProps
                extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, "color">,
                    VariantProps<typeof buttonVariants> {
                asChild?: boolean;
            }

            export function Button(props: ButtonProps): React.JSX.Element {
                return <button>{props.children}</button>;
            }

            // Also verify synthetic mapped props (zero PropertyAssignment declarations) whose types
            // differ from canonical DOM attributes (`color` narrowed, `size` absent from button).
            type CustomOmit<T, K extends keyof any> = { [P in Exclude<keyof T, K>]: T[P] };
            type SyntheticVariantMap = {
                [K in "size" | "color"]?: K extends "size" ? "sm" | "lg" : "brand" | "muted";
            };
            type SyntheticButtonProps = CustomOmit<
                React.ButtonHTMLAttributes<HTMLButtonElement>,
                "color"
            > &
                SyntheticVariantMap & {
                    asChild?: boolean;
                };
            export declare const SyntheticButton: React.FC<SyntheticButtonProps>;
        "#,
    );

    let entry = root.join("button.tsx");
    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("./button".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("shadcn Button bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert!(out.ts_fallback.is_none(), "{:?}", out.ts_fallback);
    // Exact `--strict` contract: non-zero exports, zero warnings, zero degraded types.
    assert!(out.stats.total_emitted() > 0, "{:?}", out.stats);
    assert!(
        out.warnings.is_empty(),
        "expected --strict zero warnings, got {:?}",
        out.warnings
    );
    assert_eq!(
        out.stats.degraded_types, 0,
        "expected --strict zero degraded types:\n{}",
        out.code
    );

    let button_params = out
        .code
        .split("pub fn Button(")
        .nth(1)
        .expect("Button component")
        .split(");")
        .next()
        .expect("Button params");
    for expected in [
        "as_child: Option<bool>,",
        "variant: Option<String>,",
        "size: Option<String>,",
        "color: Option<String>,",
    ] {
        assert!(
            button_params.contains(expected),
            "Button missing `{expected}` in:\n{button_params}"
        );
    }
    assert!(
        out.code.contains(r#"#[props(html = "button")]"#) && out.code.contains("pub fn Button("),
        "Button should preserve #[props(html = \"button\")]:\n{}",
        out.code
    );
    // Standard DOM attributes stay collapsed into `#[props(button)]`.
    for collapsed in ["disabled:", "class_name:", "aria_label:", "form_action:"] {
        assert!(
            !button_params.contains(collapsed),
            "DOM prop `{collapsed}` should stay collapsed:\n{button_params}"
        );
    }

    let synth_params = out
        .code
        .split("pub fn SyntheticButton(")
        .nth(1)
        .expect("SyntheticButton component")
        .split(");")
        .next()
        .expect("SyntheticButton params");
    for expected in [
        "as_child: Option<bool>,",
        "size: Option<String>,",
        "color: Option<String>,",
    ] {
        assert!(
            synth_params.contains(expected),
            "SyntheticButton missing `{expected}` in:\n{synth_params}"
        );
    }

    assert_cargo_check_passes(
        "blocker_01_cva_button",
        &out.code,
        "",
        CargoCheckDeps {
            mires_react: true,
            mires_web: false,
        },
    );
}

#[test]
fn blocker_02_inherited_stdlib_fields_and_custom_event_without_mires_web_strict() {
    let root = make_temp_test_dir("blocker-02-stdlib-heritage");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export interface FetchOpts extends RequestInit {
                timeout?: number;
            }
            export type FetchOptsOmit = Omit<RequestInit, "window"> & {
                retries?: number;
            };
            export type PointerDownOutsideEvent = CustomEvent<{ originalEvent: PointerEvent }>;
            export interface AppCustomEvent extends CustomEvent<{ reason: string }> {
                source: string;
            }
            export function send(url: string, opts?: FetchOpts): Promise<void>;
            export function onOutside(cb: (ev: PointerDownOutsideEvent) => void): void;
        "#,
    )
    .expect("write index.d.ts");

    // 1. Without `--use-mires-web`: `RequestInit` fields AND key `Event` methods/properties survive.
    let without_web = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("net-kit".to_owned()),
            use_mires_web: false,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen without mires-web succeeds");

    assert!(
        without_web.ts_fallback.is_none(),
        "{:?}",
        without_web.ts_fallback
    );
    assert!(
        without_web.warnings.is_empty(),
        "expected --strict zero warnings without mires-web, got {:?}",
        without_web.warnings
    );
    assert_eq!(
        without_web.stats.degraded_types, 0,
        "expected --strict zero degraded types without mires-web:\n{}",
        without_web.code
    );

    let fetch_opts = without_web
        .code
        .split("pub struct FetchOpts {")
        .nth(1)
        .expect("FetchOpts")
        .split("\n}\n")
        .next()
        .expect("FetchOpts body");
    for expected in [
        "pub method: Option<JsString>,",
        "pub headers: Option<JsValue>,",
        "pub body: Option<JsValue>,",
        "pub signal: Option<JsValue>,",
        "pub timeout: Option<f64>,",
    ] {
        assert!(
            fetch_opts.contains(expected),
            "FetchOpts missing inherited field `{expected}`:\n{fetch_opts}"
        );
    }

    let fetch_omit = without_web
        .code
        .split("pub struct FetchOptsOmit {")
        .nth(1)
        .expect("FetchOptsOmit")
        .split("\n}\n")
        .next()
        .expect("FetchOptsOmit body");
    assert!(
        fetch_omit.contains("pub method: Option<JsString>,")
            && fetch_omit.contains("pub retries: Option<f64>,"),
        "FetchOptsOmit missing inherited RequestInit props:\n{fetch_omit}"
    );

    let ptr_ev = without_web
        .code
        .split("pub struct PointerDownOutsideEvent {")
        .nth(1)
        .expect("PointerDownOutsideEvent")
        .split("\n}\n")
        .next()
        .expect("PointerDownOutsideEvent body");
    for expected in [
        "pub detail: JsObject,",
        "pub r#type: JsString,",
        "pub target: Option<JsValue>,",
        "pub current_target: Option<JsValue>,",
        "pub default_prevented: bool,",
        "pub time_stamp: f64,",
    ] {
        assert!(
            ptr_ev.contains(expected),
            "PointerDownOutsideEvent missing `{expected}`:\n{ptr_ev}"
        );
    }
    assert!(
        without_web.code.contains("impl PointerDownOutsideEvent {")
            && without_web.code.contains("pub fn prevent_default(&self);")
            && without_web.code.contains("pub fn stop_propagation(&self);"),
        "PointerDownOutsideEvent missing Event methods:\n{}",
        without_web.code
    );
    assert!(
        without_web.code.contains("impl AppCustomEvent {")
            && without_web.code.contains("pub source: JsString,"),
        "AppCustomEvent missing own field or Event methods:\n{}",
        without_web.code
    );

    assert_cargo_check_passes(
        "blocker_02_without_web",
        &without_web.code,
        r#"
        #[allow(dead_code)]
        fn smoke(ev: generated::PointerDownOutsideEvent, opts: generated::FetchOpts) {
            ev.prevent_default();
            ev.stop_propagation();
            let _ = ev.detail();
            let _ = ev.default_prevented();
            let _ = opts.method();
            let _ = opts.timeout();
            let _ = opts.signal();
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 2. With `--use-mires-web`: `CustomEvent` uses `extends = mires_web::Event`, while
    //    `RequestInit` (not a `mires-web` base) STILL preserves all inherited fields.
    let raw_web_ts = ts_resolve::resolve_with_tsc_web(&entry, false, true, &[])
        .expect("ts_resolve with --use-mires-web succeeds");
    assert!(
        raw_web_ts.contains("interface PointerDownOutsideEvent extends Event"),
        "expected extends Event with --use-mires-web:\n{raw_web_ts}"
    );
    let with_web = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("net-kit".to_owned()),
            use_mires_web: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("bindgen with mires-web succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert!(
        with_web.code.contains(
            "#[js_interface(extends = mires_web::Event)]\npub struct PointerDownOutsideEvent"
        ),
        "expected mires_web::Event heritage:\n{}",
        with_web.code
    );
    assert!(
        with_web.code.contains("pub method: Option<JsString>,"),
        "RequestInit fields must still survive under --use-mires-web:\n{}",
        with_web.code
    );
    assert_cargo_check_passes(
        "blocker_02_with_web",
        &with_web.code,
        "",
        CargoCheckDeps {
            mires_react: false,
            mires_web: true,
        },
    );
}

#[test]
fn blocker_03_required_callback_on_options_interface_keeps_builder_field() {
    let dts = r#"
        export interface Options {
            onDone: () => void;
            onProgress: (loaded: number, total: number) => boolean;
            label: string;
            reset(): void;
        }
        export interface MultiCallback {
            run: {
                (x: string): number;
                (x: number): string;
            };
        }
        export function configure(opts: Options): void;
    "#;

    let check = |code: &str, label: &str| {
        let options_struct = code
            .split("pub struct Options {")
            .nth(1)
            .expect("Options struct")
            .split("\n}\n")
            .next()
            .expect("Options body");
        for expected in [
            "pub on_done: JsFn<(), ()>,",
            "pub on_progress: JsFn<(f64, f64), bool>,",
            "pub label: JsString,",
        ] {
            assert!(
                options_struct.contains(expected),
                "[{label}] Options missing required callback field `{expected}`:\n{options_struct}"
            );
        }
        // Explicit TS method syntax `reset(): void` stays an `impl` method.
        assert!(
            code.contains("impl Options {")
                && code.contains(r#"#[js(method = "reset")]"#)
                && code.contains("pub fn reset(&self);"),
            "[{label}] explicit method reset() must remain in impl Options:\n{code}"
        );
        // Multi-overload callable property still promotes to `impl` methods.
        assert!(
            code.contains("impl MultiCallback {") && code.contains(r#"#[js(method = "run")]"#),
            "[{label}] multi-overload callable property must promote to impl method:\n{code}"
        );

        assert_cargo_check_passes(
            label,
            code,
            r#"
            #[allow(dead_code)]
            fn smoke(
                on_done: mires::JsFn<(), ()>,
                on_progress: mires::JsFn<(f64, f64), bool>,
            ) {
                let opts = generated::Options::builder()
                    .on_done(on_done)
                    .on_progress(on_progress)
                    .label(mires::JsString::new("ok"))
                    .build();
                let _cb = opts.on_done();
                opts.reset();
                generated::configure(opts);
            }
            "#,
            CargoCheckDeps::default(),
        );
    };

    // 1. Pure-Rust pipeline
    let pure = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("opts-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("pure-Rust options bindgen succeeds");
    check(&pure.code, "blocker_03_pure");

    // 2. Real TypeScript compiler API (`ts_resolve.cjs`) pipeline
    let root = make_temp_test_dir("blocker-03-callbacks");
    let entry = root.join("index.d.ts");
    std::fs::write(&entry, dts).expect("write index.d.ts");
    let tsc = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("opts-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tsc options bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert!(tsc.ts_fallback.is_none(), "{:?}", tsc.ts_fallback);
    check(&tsc.code, "blocker_03_tsc");
}

#[test]
fn blocker_04_union_prop_splitter_preserves_generics_react_day_picker() {
    let root = make_temp_test_dir("blocker-04-union-split");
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
        r#"
            export interface ReactElement { type: any; props: any; key: string | null; }
            export type ReactNode = ReactElement | string | number | boolean | null | undefined;
            export type FC<P = {}> = (props: P) => ReactElement | null;
            export namespace JSX { export interface Element extends ReactElement {} }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";
            export type H<T> = (value: T) => void;
            export type DayPickerProps =
                | {
                      mode: "single";
                      onSelect?: H<Date | undefined>;
                      onRaw?: (date: Date | undefined) => void;
                  }
                | {
                      mode: "multiple";
                      onSelect?: H<Date[] | undefined>;
                      onRaw?: (dates: Date[] | undefined) => void;
                  };
            export declare function DayPicker(props: DayPickerProps): React.JSX.Element;
        "#,
    );

    let entry = root.join("index.d.ts");
    let flattened = ts_resolve::resolve_with_tsc(&entry, true, &[])
        .expect("ts_resolve flattens union generics");
    // Must never cut inside `H<Date | undefined>` or `H<Array<Date> | undefined>`.
    assert!(
        flattened.contains("onSelect?: H<Date | undefined> | H<Array<Date> | undefined>")
            && flattened
                .contains("onRaw?: ((date: Date | undefined) => void) | ((dates: Date[] | undefined) => void)"),
        "expected intact generic & function union props:\n{flattened}"
    );

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("day-picker".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("day-picker union props bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert!(out.ts_fallback.is_none(), "{:?}", out.ts_fallback);
    assert!(
        out.code.contains("pub fn DayPicker(")
            && out.code.contains("mode: String,")
            && out.code.contains("on_select: Option<"),
        "DayPicker component props missing:\n{}",
        out.code
    );
    assert_cargo_check_passes(
        "blocker_04_day_picker",
        &out.code,
        "",
        CargoCheckDeps {
            mires_react: true,
            mires_web: false,
        },
    );
}

#[test]
fn blocker_05_overloads_differing_only_in_return_type_preserved() {
    let dts = r#"
        export function get(key: "count"): number;
        export function get(key: "name"): string;
        export function get(key: "flag", fallback?: boolean): boolean;

        export declare class Store {
            read(key: "count"): number;
            read(key: "name"): string;
        }

        export interface Reader {
            fetch(key: "num"): number;
            fetch(key: "str"): string;
        }

        export interface HybridLookup {
            (key: "count"): number;
            (key: "name"): string;
            tag: string;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("overloads-ret".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("return-type overload bindgen succeeds");

    for expected in [
        "pub fn get(key: &str) -> f64;",
        "pub fn get_2(key: &str) -> JsString;",
        "pub fn get_3(key: &str) -> bool;",
        "pub fn get_3_with(key: &str, fallback: bool) -> bool;",
        "pub fn read(&self, key: &str) -> f64;",
        "pub fn read_2(&self, key: &str) -> JsString;",
        "pub fn fetch(&self, key: &str) -> f64;",
        "pub fn fetch_2(&self, key: &str) -> JsString;",
        "pub fn call(&self, key: &str) -> f64 {",
        "pub fn call_2(&self, key: &str) -> JsString {",
    ] {
        assert!(
            out.code.contains(expected),
            "missing return-differentiated overload `{expected}` in:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "blocker_05_return_overloads",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(store: generated::Store, reader: generated::Reader, hybrid: generated::HybridLookup) {
            let _: f64 = generated::get("count");
            let _: mires::JsString = generated::get_2("name");
            let _: bool = generated::get_3("flag");
            let _: bool = generated::get_3_with("flag", true);
            let _: f64 = store.read("count");
            let _: mires::JsString = store.read_2("name");
            let _: f64 = reader.fetch("num");
            let _: mires::JsString = reader.fetch_2("str");
            let _: f64 = hybrid.call("count");
            let _: mires::JsString = hybrid.call_2("name");
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn blocker_06_recursive_callable_interfaces_avoid_e0391_and_e0091() {
    let dts = r#"
        export interface SingleChain {
            (x: string): SingleChain;
        }
        export interface MultiChain {
            (x: string): MultiChain;
            (x: number): MultiChain;
        }
        export interface GenericChain<T> {
            (x: T): GenericChain<T>;
        }
        export interface MutualA {
            (): MutualB;
        }
        export interface MutualB {
            (): MutualA;
        }
        export interface MixedIface {
            (): MixedAlias;
        }
        export type MixedAlias = () => MixedIface;

        export function makeSingle(): SingleChain;
        export function makeMulti(c: GenericChain<string>): MultiChain;
        export function makeMutual(): MutualA;
        export function makeMixed(): MixedIface;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("rec-callable".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("recursive callable interface bindgen succeeds");

    for expected in [
        "pub type SingleChain = JsValue;",
        "pub type MultiChain;",
        "pub type GenericChain = JsValue;",
    ] {
        assert!(
            out.code.contains(expected),
            "expected recursive callable declaration `{expected}` in:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "blocker_06_recursive_callable",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke() {
            let s: generated::SingleChain = generated::make_single();
            let _: generated::MultiChain = generated::make_multi(s);
            let _: generated::MutualA = generated::make_mutual();
            let _: generated::MixedIface = generated::make_mixed();
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn blocker_07_styled_components_depth2_namespace_super_imports_and_binding_mod_shift() {
    let dts = r#"
        export interface StyledConfig {
            displayName?: string;
        }
        export interface StyledComponent {
            target: string;
        }
        export interface UnusedRootOne { a: string; }
        export interface UnusedRootTwo { b: number; }
        export interface UnusedRootThree { c: boolean; }

        export namespace core {
            export interface BaseTheme {
                accent: string;
            }
        }

        export interface StyledTag {
            (css: string): StyledComponent;
            withConfig(cfg: StyledConfig): StyledComponent;
            withTheme(theme: core.BaseTheme): StyledComponent;
            readonly defaultTheme: core.BaseTheme;
        }

        export declare const styled: ((tag: string) => StyledComponent) & {
            div: StyledTag;
            span: StyledTag;
            a: StyledTag;
        };

        declare global {
            export interface GlobalStyleToken {
                token: string;
            }
        }
    "#;

    // 1. Pruned `--include styled.div`: root omits `UnusedRootOne/Two/Three`, so NEITHER
    //    `pub mod styled` NOR depth-2 `pub mod div` may import any pruned root type.
    let pruned = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("styled-components".to_owned()),
            include: vec!["styled.div".to_owned()],
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("pruned depth-2 styled.div bindgen succeeds");

    for forbidden in ["UnusedRootOne", "UnusedRootTwo", "UnusedRootThree"] {
        assert!(
            !pruned.code.contains(forbidden),
            "pruned depth-2 namespace must not import `{forbidden}`:\n{}",
            pruned.code
        );
    }
    assert!(
        pruned.code.contains("pub mod styled {")
            && pruned.code.contains("pub mod div {")
            && pruned
                .code
                .contains("pub fn with_config(cfg: StyledConfig)")
            && pruned
                .code
                .contains("pub fn with_theme(theme: super::super::super::core_ns::BaseTheme)"),
        "expected depth-2 styled::div with shifted binding-mod super path:\n{}",
        pruned.code
    );
    assert_cargo_check_passes(
        "blocker_07_styled_pruned",
        &pruned.code,
        r#"
        #[allow(dead_code)]
        fn smoke(cfg: generated::StyledConfig, theme: generated::core_ns::BaseTheme) {
            let _ = generated::styled::div::with_config(cfg);
            let _ = generated::styled::div::with_theme(theme);
            let _: generated::core_ns::BaseTheme = generated::styled::div::default_theme();
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 2. Full (unpruned) module with multiple root scopes (`declare global` + module scope).
    let full = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("styled-components".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("full depth-2 styled bindgen succeeds");
    assert_cargo_check_passes(
        "blocker_07_styled_full",
        &full.code,
        r#"
        #[allow(dead_code)]
        fn smoke(cfg: generated::StyledConfig, theme: generated::core_ns::BaseTheme) {
            let _ = generated::styled("div");
            let _ = generated::styled::div("color: red;");
            let _ = generated::styled::div::with_config(cfg);
            let _ = generated::styled::span::with_theme(theme);
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn blocker_08_namespace_in_type_position_degrades_to_jsobject() {
    let dts = r#"
        export namespace jsonSchema {
            export interface Entry {
                title?: string;
            }
        }
        export namespace z {
            export namespace nested {
                export interface Inner {
                    ok: boolean;
                }
            }
        }
        export interface SchemaHolder {
            schema: jsonSchema;
            nested: z.nested;
        }
        export function toJsonSchema(input: jsonSchema): z.nested;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("zod-like".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("namespace-as-type bindgen succeeds");

    for expected in [
        "pub schema: JsObject,",
        "pub nested: JsObject,",
        "pub fn to_json_schema(input: JsObject) -> JsObject;",
    ] {
        assert!(
            out.code.contains(expected),
            "expected namespace-as-type degradation `{expected}` in:\n{}",
            out.code
        );
    }
    assert!(
        out.stats.degraded_types >= 2
            && out
                .warnings
                .iter()
                .any(|w| w.contains("namespace `jsonSchema` used in type position")),
        "expected degradation note for namespace-as-type: stats={:?}, warnings={:?}",
        out.stats,
        out.warnings
    );

    assert_cargo_check_passes(
        "blocker_08_ns_as_type",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(holder: generated::SchemaHolder) {
            let obj: mires::JsObject = holder.schema();
            let _: mires::JsObject = generated::to_json_schema(obj);
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn blocker_09_required_csstype_property_values_not_mapped_to_style() {
    let root = make_temp_test_dir("blocker-09-csstype-values");
    let write_rel = |rel: &str, body: &str| {
        let full = root.join(rel);
        std::fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        std::fs::write(&full, body).expect("write");
    };
    write_rel(
        "node_modules/csstype/package.json",
        r#"{"name": "csstype", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/csstype/index.d.ts",
        r#"
            export type Globals = "-moz-initial" | "inherit" | "initial" | "revert" | "unset";
            export namespace Property {
                export type Color = Globals | (string & {});
                export type Display = "block" | "flex" | "grid" | "inline";
                export type ZIndex = Globals | "auto" | (number & {});
            }
            export interface StandardProperties<TLength = string | number> {
                color?: Property.Color;
                display?: Property.Display;
                zIndex?: Property.ZIndex;
                margin?: TLength;
                padding?: TLength;
                width?: TLength;
                height?: TLength;
                opacity?: number;
                flexDirection?: string;
                justifyContent?: string;
                alignItems?: string;
            }
            export interface Properties<TLength = string | number> extends StandardProperties<TLength> {}
        "#,
    );
    write_rel(
        "node_modules/@types/react/package.json",
        r#"{"name": "@types/react", "types": "index.d.ts"}"#,
    );
    write_rel(
        "node_modules/@types/react/index.d.ts",
        r#"
            import * as CSS from "csstype";
            export interface CSSProperties extends CSS.Properties<string | number> {}
            export interface ReactElement { type: any; props: any; key: string | null; }
            export type ReactNode = ReactElement | string | number | boolean | null | undefined;
            export type FC<P = {}> = (props: P) => ReactElement | null;
            export namespace JSX { export interface Element extends ReactElement {} }
        "#,
    );
    write_rel(
        "index.d.ts",
        r#"
            import * as React from "react";
            import * as CSS from "csstype";

            export interface BoxProps {
                color: CSS.Property.Color;
                display: CSS.Property.Display;
                style: CSS.Properties;
                reactStyle?: React.CSSProperties;
            }
            export declare const Box: React.FC<BoxProps>;
        "#,
    );

    let entry = root.join("index.d.ts");
    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("style-kit".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("csstype value vs bag bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert!(out.ts_fallback.is_none(), "{:?}", out.ts_fallback);

    let box_struct = out
        .code
        .split("pub struct BoxProps {")
        .nth(1)
        .expect("BoxProps")
        .split("\n}\n")
        .next()
        .expect("BoxProps body");
    assert!(
        box_struct.contains("pub color: JsString,")
            && box_struct.contains("pub display: JsString,")
            && box_struct.contains("pub style: mires_react::Style,")
            && box_struct.contains("pub react_style: Option<mires_react::Style>,"),
        "BoxProps misclassified csstype values vs Properties bag:\n{box_struct}"
    );

    let box_comp = out
        .code
        .split("pub fn Box(")
        .nth(1)
        .expect("Box component")
        .split(");")
        .next()
        .expect("Box params");
    assert!(
        box_comp.contains("color: String,")
            && box_comp.contains("display: String,")
            && box_comp.contains("style: mires_react::Style,")
            && box_comp.contains("react_style: Option<mires_react::Style>,"),
        "Box component misclassified csstype values vs Properties bag:\n{box_comp}"
    );

    assert_cargo_check_passes(
        "blocker_09_csstype",
        &out.code,
        "",
        CargoCheckDeps {
            mires_react: true,
            mires_web: false,
        },
    );
}

#[test]
fn blocker_10_hybrid_call_with_non_host_value_array_args_and_returns() {
    let dts = r#"
        export interface TOptions {
            defaultValue?: string;
            count?: number;
        }
        export type StringList = string[];
        export interface TFunction {
            (key: string): string;
            (keys: string[]): string;
            (key: string, opts?: TOptions): string[];
            (maybeKeys?: string[]): string[] | null;
            (list: StringList): StringList;
            <TItem>(items: TItem[]): TItem[];
            (prefix: string, ...groups: string[][]): string;
            language: string;
        }
        export function getT(): TFunction;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("i18next-like".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("hybrid TFunction bindgen succeeds");

    for expected in [
        "keys.as_value()",
        "JsArray::from_value_unchecked(::mires::invoke(",
        "TItem: ::mires::HostValue,",
        "__v.as_value()",
    ] {
        assert!(
            out.code.contains(expected),
            "expected `{expected}` in hybrid invoke fallback:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "blocker_10_hybrid_tfunction",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(
            keys: mires::JsArray<mires::JsString>,
            opts: generated::TOptions,
            groups: &[mires::JsArray<mires::JsString>],
        ) {
            let t = generated::get_t();
            let _: Option<mires::JsArray<mires::JsString>> = t.call();
            let _: mires::JsString = t.call_key("hello");
            let _: mires::JsString = t.call_keys(keys);
            let _: mires::JsArray<mires::JsString> = t.call_2("hello");
            let _: mires::JsArray<mires::JsString> = t.call_2_with("hello", opts);
            let _: Option<mires::JsArray<mires::JsString>> = t.call_with(keys);
            let _: generated::StringList = t.call_list(keys);
            let _: mires::JsArray<f64> = t.call_items(mires::JsArray::<f64>::new());
            let _: mires::JsString = t.call_groups("ns", groups);
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn interface_decode_and_from_rust_members_keep_unmangled_names() {
    let dts = r#"
        export interface Codec {
            fromRust: string;
            decode(input: string): string;
            decodeOrDefault(input: string): string;
        }
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("codec-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("codec interface bindgen succeeds");

    assert_valid_generated_rust(&out.code);
    for expected in [
        "pub from_rust: JsString,",
        r#"#[js(method = "decode")]"#,
        "pub fn decode(&self, input: &str) -> JsString;",
        r#"#[js(method = "decodeOrDefault")]"#,
        "pub fn decode_or_default(&self, input: &str) -> JsString;",
    ] {
        assert!(
            out.code.contains(expected),
            "expected unmangled `{expected}` in:\n{}",
            out.code
        );
    }
    for forbidden in ["decode_2", "decode_or_default_2", "from_rust_2"] {
        assert!(
            !out.code.contains(forbidden),
            "must not mangle `{forbidden}`:\n{}",
            out.code
        );
    }
}

#[test]
fn ergonomic_into_js_arg_and_fn_wrappers_compile_without_breaking_turbofish() {
    let dts = r#"
        export type ToastMessage = string | number | boolean;
        export interface Profile {
            email: string;
        }
        export type SubmitHandler<TFieldValues> = (
            data: TFieldValues,
            event?: unknown,
        ) => unknown;

        export interface UseFormReturn<TFieldValues> {
            handleSubmit(
                onValid: SubmitHandler<TFieldValues>,
                onInvalid?: (errors: unknown) => void,
            ): () => void;
            reset(values?: TFieldValues): void;
        }

        export declare function useForm<TFieldValues = unknown>(): UseFormReturn<TFieldValues>;
        export declare function toastSuccess(message: unknown, data?: unknown): string;
        export declare function toastNullable(message: unknown | null, opts: unknown | null): string;
        export declare function onReady(cb: (code: number) => void): void;
        export declare function onOptional(cb?: (code: number) => void): void;
        export declare function onNullable(cb: ((code: number) => void) | null): void;

        export interface ToastFn {
            (message: unknown, opts?: unknown): string;
            success(message: unknown, opts?: unknown): string;
            custom(render: (id: string) => unknown): string;
        }
        export declare function getToast(): ToastFn;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("ergo-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("ergonomic wrappers bindgen succeeds");

    for expected in [
        "pub fn use_form() -> UseFormReturn<JsValue>;",
        "pub fn use_form_typed<TFieldValues>() -> UseFormReturn<TFieldValues>;",
        "pub fn toast_success<__M0>(message: impl ::mires::IntoJsArg<__M0>) -> JsString",
        "pub fn toast_success_with<__M0, __M1>(message: impl ::mires::IntoJsArg<__M0>, data: impl ::mires::IntoJsArg<__M1>) -> JsString",
        "pub fn toast_nullable<__M0, __M1>(message: impl ::mires::IntoOptionalJsArg<__M0>, opts: impl ::mires::IntoOptionalJsArg<__M1>) -> JsString",
        "pub fn on_ready<__M0>(cb: impl ::mires::IntoJsFn<(f64,), (), __M0>)",
        "pub fn on_optional_with<__M0>(cb: impl ::mires::IntoJsFn<(f64,), (), __M0>)",
        "pub fn on_nullable<__M0>(cb: impl ::mires::IntoOptionalJsFn<(f64,), (), __M0>)",
        "pub fn handle_submit<__M0>(&self, on_valid: impl ::mires::IntoJsFn<(TFieldValues, JsValue), JsValue, __M0>) -> JsFn<(), ()>",
        "pub fn handle_submit_with<__M0, __M1>(&self, on_valid: impl ::mires::IntoJsFn<(TFieldValues, JsValue), JsValue, __M0>, on_invalid: impl ::mires::IntoJsFn<(JsValue,), (), __M1>) -> JsFn<(), ()>",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "wave2a_ergonomic_wrappers",
        &out.code,
        r#"
        fn consume_profile(_p: generated::Profile) {}

        #[allow(dead_code)]
        fn smoke(raw_opts: mires::JsObject) {
            // Explicit turbofish on generic `use_form_typed::<Profile>()` keeps working!
            let _untyped = generated::use_form();
            let form = generated::use_form_typed::<generated::Profile>();
            let _ = form.handle_submit(|data| {
                consume_profile(data);
            });
            let _ = form.handle_submit(|data, _ev| {
                consume_profile(data);
            });
            let _ = form.handle_submit_with(
                |data| {
                    consume_profile(data);
                },
                |_errs| {},
            );

            // Free functions with `IntoJsArg` / `IntoOptionalJsArg` / `IntoJsFn` / `IntoOptionalJsFn`.
            let _: mires::JsString = generated::toast_success("Saved!");
            let _: mires::JsString = generated::toast_success(String::from("Saved!"));
            let _: mires::JsString = generated::toast_success(false);
            let _: mires::JsString = generated::toast_success_with("Saved!", raw_opts);
            let _: mires::JsString = generated::toast_nullable("Saved!", None);
            let _: mires::JsString = generated::toast_nullable(None, raw_opts);
            generated::on_ready(|_code| {});
            generated::on_optional();
            generated::on_optional_with(|_code| {});
            generated::on_nullable(None);
            generated::on_nullable(|_code| {});
            generated::on_nullable(mires::JsFn::new(|_code: f64| {}));

            // Hybrid callable `.call()` and `.success()` / `.custom()` accept ergonomic args & closures.
            let toast = generated::get_toast();
            let _: mires::JsString = toast.call("Hello");
            let _: mires::JsString = toast.call_with(String::from("Hello"), raw_opts);
            let _: mires::JsString = toast.success("Done");
            let _: mires::JsString = toast.success_with("Done", true);
            let _: mires::JsString = toast.custom(|_id| {});
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn tanstack_style_use_query_overload_selection_and_semantic_naming() {
    let dts = r#"
        export interface DefaultError {
            message: string;
        }
        export type QueryKey = ReadonlyArray<unknown>;
        export declare class QueryClient {
            invalidateQueries(): void;
        }

        export interface UseQueryOptions<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        > {
            queryKey: QueryKey;
            queryFn?: () => Promise<TQueryFnData>;
            enabled?: boolean;
            initialData?: TQueryFnData;
            staleTime?: number;
        }

        export interface DefinedInitialDataOptions<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        > extends UseQueryOptions<TQueryFnData, TError, TData> {
            initialData: TQueryFnData;
        }

        export interface UndefinedInitialDataOptions<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        > extends UseQueryOptions<TQueryFnData, TError, TData> {
            initialData?: undefined;
        }

        export interface UseQueryResult<TData = unknown, TError = DefaultError> {
            data: TData | undefined;
            error: TError | null;
            isLoading: boolean;
        }

        export interface DefinedUseQueryResult<TData = unknown, TError = DefaultError>
            extends UseQueryResult<TData, TError> {
            data: TData;
        }

        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        >(
            options: DefinedInitialDataOptions<TQueryFnData, TError, TData>,
            queryClient?: QueryClient,
        ): DefinedUseQueryResult<TData, TError>;
        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        >(
            options: UndefinedInitialDataOptions<TQueryFnData, TError, TData>,
            queryClient?: QueryClient,
        ): UseQueryResult<TData, TError>;
        export function useQuery<
            TQueryFnData = unknown,
            TError = DefaultError,
            TData = TQueryFnData
        >(
            options: UseQueryOptions<TQueryFnData, TError, TData>,
            queryClient?: QueryClient,
        ): UseQueryResult<TData, TError>;
    "#;

    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("@tanstack/react-query-like".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tanstack useQuery overload bindgen succeeds");

    for expected in [
        "pub fn use_query<TQueryFnData>(options: UseQueryOptions<TQueryFnData>) -> UseQueryResult<TQueryFnData>;",
        "pub fn use_query_with<TQueryFnData>(options: UseQueryOptions<TQueryFnData>, query_client: QueryClient) -> UseQueryResult<TQueryFnData>;",
        "pub fn use_query_defined_initial_data<TQueryFnData>(options: DefinedInitialDataOptions<TQueryFnData>) -> DefinedUseQueryResult<TQueryFnData>;",
        "pub fn use_query_undefined_initial_data<TQueryFnData>(options: UndefinedInitialDataOptions<TQueryFnData>) -> UseQueryResult<TQueryFnData>;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }
    assert!(
        !out.code.contains("pub fn use_query_2") && !out.code.contains("pub fn use_query_3"),
        "options-struct overloads should use semantic type-derived names instead of _2/_3:\n{}",
        out.code
    );

    assert_cargo_check_passes(
        "wave2a_use_query_overloads",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(key: mires::JsArray<mires::JsValue>, client: generated::QueryClient) {
            let general_opts = generated::UseQueryOptions::<mires::JsString>::builder()
                .query_key(key)
                .build();
            let _r1: generated::UseQueryResult<mires::JsString> =
                generated::use_query(general_opts);
            let _r2: generated::UseQueryResult<mires::JsString> =
                generated::use_query_with(general_opts, client);

            let def_opts = generated::DefinedInitialDataOptions::<mires::JsString>::builder()
                .initial_data(mires::JsString::new("seed"))
                .build();
            let _r3: generated::DefinedUseQueryResult<mires::JsString> =
                generated::use_query_defined_initial_data(def_opts);

            let undef_opts = generated::UndefinedInitialDataOptions::<mires::JsString>::builder()
                .build();
            let _r4: generated::UseQueryResult<mires::JsString> =
                generated::use_query_undefined_initial_data(undef_opts);
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn export_equals_dayjs_emits_default_fn_and_merged_namespace_only() {
    let root = make_temp_test_dir("wave2a-dayjs-export-equals");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export = dayjs;
            export as namespace dayjs;

            declare function dayjs(date?: dayjs.ConfigType): dayjs.Dayjs;

            declare namespace dayjs {
                export type ConfigType = string | number | Date | Dayjs | null | undefined;
                export class Dayjs {
                    format(template?: string): string;
                    unix(): number;
                    add(value: number, unit?: string): Dayjs;
                }
                export function unix(t: number): Dayjs;
                export function extend<T = unknown>(plugin: PluginFunc<T>, option?: T): Dayjs;
                export type PluginFunc<T = unknown> = (
                    option: T,
                    c: typeof Dayjs,
                    d: typeof dayjs,
                ) => void;
            }
        "#,
    )
    .expect("write dayjs fixture");

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("dayjs".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("dayjs ts_resolve bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    for expected in [
        r#"#[js(call = "default")]"#,
        "pub fn dayjs() -> dayjs::Dayjs;",
        "pub fn dayjs_with<__M0>(date: impl ::mires::IntoOptionalJsArg<__M0>) -> dayjs::Dayjs",
        "pub mod dayjs {",
        r#"#[js(call = "default.unix")]"#,
        "pub fn unix(t: f64) -> Dayjs;",
        r#"#[js(call = "default.extend")]"#,
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in dayjs output:\n{}",
            out.code
        );
    }
    for forbidden in [r#"#[js(call = "unix")]"#, r#"#[js(call = "extend")]"#] {
        assert!(
            !out.code.contains(forbidden),
            "export= CJS module must not leak merged namespace member `{forbidden}` as top-level named export:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "wave2a_dayjs_export_equals",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke() {
            let now: generated::dayjs::Dayjs = generated::dayjs();
            let parsed: generated::dayjs::Dayjs = generated::dayjs_with("2026-12-26");
            let empty: generated::dayjs::Dayjs = generated::dayjs_with(None);
            let from_unix: generated::dayjs::Dayjs = generated::dayjs::unix(1700000000.0);
            let _: mires::JsString = now.format();
            let _: mires::JsString = parsed.format_with("YYYY-MM-DD");
            let _: f64 = empty.unix() + from_unix.unix();
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn lodash_es_style_const_fn_promotion_circular_reexport_and_underscore_default() {
    // 1. Real `@types/lodash-es` shape: pure-function `const` named exports, circular type import
    //    from `./index`, and `export default _` where `_` has type `LoDashStatic`.
    let root = make_temp_test_dir("wave2a-lodash-es");
    std::fs::write(
        root.join("index.d.ts"),
        r#"
            export interface LoDashStatic {
                chunk<T>(array: readonly T[] | null | undefined, size?: number): T[][];
                debounce<T extends (...args: any[]) => any>(func: T, wait?: number): T;
                uniq<T>(array: readonly T[] | null | undefined): T[];
            }
            export { default as chunk } from "./chunk";
            export { default as debounce } from "./debounce";
            export { default as uniq } from "./uniq";
            export { default } from "./index.default";
        "#,
    )
    .expect("write index.d.ts");
    std::fs::write(
        root.join("chunk.d.ts"),
        r#"
            import { LoDashStatic } from "./index";
            declare const chunk: LoDashStatic["chunk"];
            export default chunk;
        "#,
    )
    .expect("write chunk.d.ts");
    std::fs::write(
        root.join("debounce.d.ts"),
        r#"
            import { LoDashStatic } from "./index";
            declare const debounce: LoDashStatic["debounce"];
            export default debounce;
        "#,
    )
    .expect("write debounce.d.ts");
    std::fs::write(
        root.join("uniq.d.ts"),
        r#"
            import { LoDashStatic } from "./index";
            declare const uniq: LoDashStatic["uniq"];
            export default uniq;
        "#,
    )
    .expect("write uniq.d.ts");
    std::fs::write(
        root.join("index.default.d.ts"),
        r#"
            import { LoDashStatic } from "./index";
            declare const _: LoDashStatic;
            export default _;
        "#,
    )
    .expect("write index.default.d.ts");

    let out = generate_from_file(
        &root.join("index.d.ts"),
        &BindgenOptions {
            module: Some("lodash-es".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("lodash-es ts_resolve bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    for expected in [
        r#"#[js(call = "chunk")]"#,
        "pub fn chunk<T>(array: Option<JsArray<T>>) -> JsArray<JsArray<T>>;",
        "pub fn chunk_with<T>(array: Option<JsArray<T>>, size: f64) -> JsArray<JsArray<T>>;",
        r#"#[js(call = "debounce")]"#,
        "pub fn debounce<T>(func: T) -> T;",
        "pub fn debounce_with<T>(func: T, wait: f64) -> T;",
        r#"#[js(call = "uniq")]"#,
        "pub fn uniq<T>(array: Option<JsArray<T>>) -> JsArray<T>;",
        r#"#[js(get = "default")]"#,
        "pub fn default_export() -> LoDashStatic;",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in lodash-es output:\n{}",
            out.code
        );
    }
    assert!(
        !out.code.contains("pub fn _item"),
        "`export default _` must not degrade to `_item`:\n{}",
        out.code
    );

    assert_cargo_check_passes(
        "wave2a_lodash_es",
        &out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(nums: mires::JsArray<f64>, cb: mires::JsFn<(), ()>) {
            let _: mires::JsArray<mires::JsArray<f64>> = generated::chunk(Some(nums));
            let _: mires::JsArray<mires::JsArray<f64>> = generated::chunk_with(Some(nums), 2.0);
            let _: mires::JsArray<f64> = generated::uniq(Some(nums));
            let _: mires::JsFn<(), ()> = generated::debounce(cb);
            let _: mires::JsFn<(), ()> = generated::debounce_with(cb, 150.0);
            let lodash: generated::LoDashStatic = generated::default_export();
            let _: mires::JsArray<mires::JsArray<f64>> = lodash.chunk(Some(nums));
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 2. Circular `index.d.ts` <-> `index.default.d.ts` (`import * as _ from "./index"; export default _;`)
    //    must preserve both named exports and default namespace without dropping symbols or looping.
    let circ_root = make_temp_test_dir("wave2a-lodash-es-circular");
    std::fs::write(
        circ_root.join("index.d.ts"),
        r#"
            export { default as chunk } from "./chunk";
            export { default as uniq } from "./uniq";
            export { default } from "./index.default";
        "#,
    )
    .expect("write circular index.d.ts");
    std::fs::write(
        circ_root.join("chunk.d.ts"),
        r#"
            declare const chunk: <T>(array: readonly T[] | null | undefined, size?: number) => T[][];
            export default chunk;
        "#,
    )
    .expect("write circular chunk.d.ts");
    std::fs::write(
        circ_root.join("uniq.d.ts"),
        r#"
            declare const uniq: <T>(array: readonly T[] | null | undefined) => T[];
            export default uniq;
        "#,
    )
    .expect("write circular uniq.d.ts");
    std::fs::write(
        circ_root.join("index.default.d.ts"),
        r#"
            import * as _ from "./index";
            export default _;
        "#,
    )
    .expect("write circular index.default.d.ts");

    let circ_out = generate_from_file(
        &circ_root.join("index.d.ts"),
        &BindgenOptions {
            module: Some("lodash-es-circ".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("circular lodash-es ts_resolve bindgen succeeds");
    let _ = std::fs::remove_dir_all(&circ_root);

    for expected in [
        r#"#[js(call = "chunk")]"#,
        "pub fn chunk<T>(array: Option<JsArray<T>>) -> JsArray<JsArray<T>>;",
        "pub mod default_export {",
        r#"#[js(call = "default.chunk")]"#,
        r#"#[js(call = "default.uniq")]"#,
    ] {
        assert!(
            circ_out.code.contains(expected),
            "missing `{expected}` in circular lodash-es output:\n{}",
            circ_out.code
        );
    }

    assert_cargo_check_passes(
        "wave2a_lodash_es_circular",
        &circ_out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(nums: mires::JsArray<f64>) {
            let _: mires::JsArray<mires::JsArray<f64>> = generated::chunk(Some(nums));
            let _: mires::JsArray<f64> = generated::default_export::uniq(Some(nums));
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn react_component_named_option_qualifies_core_option_in_module() {
    let dts = r#"
        import * as React from "react";
        export interface PickerProps {
            mode?: string;
            label?: string;
        }
        export declare function Option(props: React.OptionHTMLAttributes<HTMLOptionElement>): React.JSX.Element;
        export declare function Picker(props: PickerProps): React.JSX.Element;
        export declare function findLabel(id?: string): string | undefined;
    "#;
    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("day-picker-opt".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react component Option bindgen succeeds");
    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("pub fn Option("),
        "expected React component Option:\n{}",
        out.code
    );
    assert!(
        out.code.contains("::core::option::Option<"),
        "expected qualified ::core::option::Option when React component Option shadows prelude:\n{}",
        out.code
    );

    assert_cargo_check_passes(
        "react_component_option_shadow",
        &out.code,
        r#"
        use mires_react::prelude::*;
        #[allow(dead_code)]
        fn smoke() -> Element {
            let _ = generated::find_label();
            rsx! {
                <div>
                    <generated::Picker mode="single" />
                    <generated::Option />
                </div>
            }
        }
        "#,
        CargoCheckDeps {
            mires_react: true,
            ..CargoCheckDeps::default()
        },
    );
}

#[test]
fn callback_return_only_generic_erased_enables_closure_in_handle_submit() {
    let dts = r#"
        export type SubmitHandler<T, TResult = unknown> = (data: T, event?: unknown) => TResult;
        export interface UseFormReturn<TValues = Record<string, unknown>> {
            handleSubmit<TResult>(onValid: SubmitHandler<TValues, TResult>): (e?: unknown) => Promise<void>;
        }
        export declare function useForm<TValues = Record<string, unknown>>(): UseFormReturn<TValues>;
    "#;
    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("rhf-submit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("handle_submit bindgen succeeds");
    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("impl ::mires::IntoJsFn<"),
        "expected IntoJsFn wrapper on handle_submit:\n{}",
        out.code
    );
    assert_cargo_check_passes(
        "callback_return_only_handle_submit",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke() {
            let form = generated::use_form();
            let _ = form.handle_submit(|_data| {});
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round3b_item1_include_retains_exported_callable_support_types() {
    let root = make_temp_test_dir("round3b_include_support");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export interface RegisterOptions {
                required?: boolean;
            }
            export interface UseFormRegisterReturn {
                name: string;
            }
            export type UseFormRegister<TValues> = <TField extends string = string>(
                name: TField,
                options?: RegisterOptions,
            ) => UseFormRegisterReturn;
            export type SubmitHandler<TValues, TResult = unknown> = (data: TValues) => TResult;
            export type UseFormHandleSubmit<TValues> = <TResult = unknown>(
                onValid: SubmitHandler<TValues, TResult>,
                onInvalid?: (errors: Record<string, unknown>) => void,
            ) => () => Promise<void>;
            export interface UseFormWatch<TValues> {
                (): TValues;
                (name: string): unknown;
            }
            export interface UseFormReturn<TValues = Record<string, unknown>> {
                register: UseFormRegister<TValues>;
                handleSubmit: UseFormHandleSubmit<TValues>;
                watch: UseFormWatch<TValues>;
            }
            export declare function useForm<TValues = Record<string, unknown>>(): UseFormReturn<TValues>;

            export interface MutateOptions {
                onSuccess?: () => void;
            }
            export type UseMutateFunction<TData, TVariables> = (
                variables: TVariables,
                options?: MutateOptions,
            ) => void;
            export type UseMutateAsyncFunction<TData, TVariables> = (
                variables: TVariables,
                options?: MutateOptions,
            ) => Promise<TData>;
            export interface UseMutationResult<TData = unknown, TVariables = unknown> {
                mutate: UseMutateFunction<TData, TVariables>;
                mutateAsync: UseMutateAsyncFunction<TData, TVariables>;
                isPending: boolean;
            }
            export declare function useMutation<TData = unknown, TVariables = unknown>(): UseMutationResult<TData, TVariables>;
            export declare function unrelatedBrokenExport(x: number): string;
        "#,
    )
    .expect("write fixture");

    let form_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("form-kit".to_owned()),
            include: vec!["useForm".to_owned()],
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("useForm include bindgen succeeds");
    assert_valid_generated_rust(&form_out.code);
    for expected in [
        r#"#[js(method = "register")]"#,
        r#"#[js(method = "handleSubmit")]"#,
        r#"#[js(method = "watch")]"#,
        "UseFormRegisterReturn",
    ] {
        assert!(
            form_out.code.contains(expected),
            "useForm --include output missing `{expected}`:\n{}",
            form_out.code
        );
    }
    assert!(
        !form_out.code.contains("pub register: JsValue")
            && !form_out.code.contains("pub handle_submit: JsValue")
            && !form_out.code.contains("pub watch: JsValue"),
        "callable properties degraded to JsValue under --include:\n{}",
        form_out.code
    );
    assert!(
        !form_out.code.contains("unrelated_broken_export"),
        "unrelated export leaked into --include useForm:\n{}",
        form_out.code
    );

    assert_cargo_check_passes(
        "round3b_item1_use_form",
        &form_out.code,
        r#"
        #[allow(dead_code)]
        fn smoke() {
            let form = generated::use_form();
            let reg: generated::UseFormRegisterReturn = form.register("email");
            let _ = reg.name();
            let _ = form.handle_submit(|_data| {});
            let _ = form.watch();
        }
        "#,
        CargoCheckDeps::default(),
    );

    let mut_out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("mut-kit".to_owned()),
            include: vec!["useMutation".to_owned()],
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("useMutation include bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&mut_out.code);
    for expected in [
        r#"#[js(method = "mutate")]"#,
        r#"#[js(method = "mutateAsync")]"#,
    ] {
        assert!(
            mut_out.code.contains(expected),
            "useMutation --include output missing `{expected}`:\n{}",
            mut_out.code
        );
    }
    assert!(
        !mut_out.code.contains("pub mutate: JsValue")
            && !mut_out.code.contains("pub mutate_async: JsValue"),
        "mutate/mutateAsync degraded to JsValue under --include:\n{}",
        mut_out.code
    );

    assert_cargo_check_passes(
        "round3b_item1_use_mutation",
        &mut_out.code,
        r#"
        #[allow(dead_code)]
        fn smoke() {
            let m = generated::use_mutation();
            m.mutate("payload".into());
            let _p = m.mutate_async("payload".into());
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round3b_live_oracle_form_and_swr_include_verification() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repository root");
    let oracle_root = workspace_root.join("oracle").join("bindgen-real-npm");
    if !oracle_root.join("node_modules").is_dir() {
        return;
    }

    // 1. Live react-hook-form --include useForm: register, handle_submit, watch are typed methods.
    let rhf_entry = oracle_root
        .join("node_modules")
        .join("react-hook-form")
        .join("dist")
        .join("index.d.ts");
    if rhf_entry.is_file() {
        let rhf_out = generate_from_file(
            &rhf_entry,
            &BindgenOptions {
                module: Some("react-hook-form".to_owned()),
                use_mires_react: true,
                include: vec!["useForm".to_owned()],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root.clone()),
                ..BindgenOptions::default()
            },
        )
        .expect("live react-hook-form --include useForm succeeds");
        assert_valid_generated_rust(&rhf_out.code);
        for expected in [
            r#"#[js(method = "register")]"#,
            r#"#[js(method = "handleSubmit")]"#,
            r#"#[js(method = "watch")]"#,
        ] {
            assert!(
                rhf_out.code.contains(expected),
                "live react-hook-form missing `{expected}`:\n{}",
                &rhf_out.code[..rhf_out.code.len().min(4000)]
            );
        }
        let use_form_return_block = rhf_out
            .code
            .split("pub struct UseFormReturn<")
            .nth(1)
            .expect("UseFormReturn struct")
            .split("\n}\n")
            .next()
            .expect("UseFormReturn body");
        assert!(
            !use_form_return_block.contains("pub register: JsValue")
                && !use_form_return_block.contains("pub handle_submit: JsValue")
                && !use_form_return_block.contains("pub watch: JsValue"),
            "live react-hook-form degraded UseFormReturn register/handle_submit/watch to JsValue:\n{use_form_return_block}"
        );
        assert_cargo_check_passes(
            "round3b_live_rhf_use_form",
            &rhf_out.code,
            r#"
            #[allow(dead_code)]
            fn smoke() {
                let form = generated::use_form();
                let _ = form.register("email");
                let _ = form.handle_submit(|_data| {});
                let _ = form.watch();
            }
            "#,
            CargoCheckDeps {
                mires_react: true,
                ..CargoCheckDeps::default()
            },
        );
    }

    // 2. Live swr --include default: SWRResponse, SWRConfiguration, KeyedMutator retained.
    let swr_entry = oracle_root
        .join("node_modules")
        .join("swr")
        .join("dist")
        .join("index")
        .join("index.d.ts");
    if swr_entry.is_file() {
        let swr_out = generate_from_file(
            &swr_entry,
            &BindgenOptions {
                module: Some("swr".to_owned()),
                use_mires_react: true,
                include: vec!["default".to_owned()],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root),
                ..BindgenOptions::default()
            },
        )
        .expect("live swr --include default succeeds");
        assert_valid_generated_rust(&swr_out.code);
        assert!(
            swr_out.code.contains("pub struct SWRResponse<")
                && swr_out.code.contains(r#"method = "mutate""#),
            "live swr --include default missing SWRResponse or typed mutate:\n{}",
            &swr_out.code[..swr_out.code.len().min(4000)]
        );
        assert_cargo_check_passes(
            "round3b_live_swr_default",
            &swr_out.code,
            "",
            CargoCheckDeps::default(),
        );
    }
}

#[test]
fn round3b_live_oracle_query_and_framer_motion_verification() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repository root");
    let oracle_root = workspace_root.join("oracle").join("bindgen-real-npm");
    if !oracle_root.join("node_modules").is_dir() {
        return;
    }

    // 1. Live @tanstack/react-query --include useMutation & --include useQuery.
    let rq_entry = oracle_root
        .join("node_modules")
        .join("@tanstack")
        .join("react-query")
        .join("build")
        .join("modern")
        .join("index.d.ts");
    if rq_entry.is_file() {
        let mut_out = generate_from_file(
            &rq_entry,
            &BindgenOptions {
                module: Some("@tanstack/react-query".to_owned()),
                use_mires_react: true,
                include: vec!["useMutation".to_owned()],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root.clone()),
                ..BindgenOptions::default()
            },
        )
        .expect("live react-query --include useMutation succeeds");
        assert_valid_generated_rust(&mut_out.code);
        assert!(
            mut_out.code.contains(r#"method = "mutate""#)
                && mut_out.code.contains(r#"method = "mutateAsync""#),
            "live react-query --include useMutation missing typed mutate/mutateAsync methods:\n{}",
            &mut_out.code[..mut_out.code.len().min(4000)]
        );
        let umr_block = mut_out
            .code
            .split("pub struct UseMutationResult<")
            .nth(1)
            .expect("UseMutationResult struct")
            .split("\n}\n")
            .next()
            .expect("UseMutationResult body");
        assert!(
            !umr_block.contains("pub mutate: JsValue")
                && !umr_block.contains("pub mutate_async: JsValue"),
            "live react-query degraded UseMutationResult mutate/mutateAsync to JsValue:\n{umr_block}"
        );
        assert_cargo_check_passes(
            "round3b_live_rq_use_mutation",
            &mut_out.code,
            r#"
            use mires::prelude::*;
            #[allow(dead_code)]
            fn smoke(opts: generated::UseMutationOptions, call_opts: generated::MutateOptions) {
                let m = generated::use_mutation(opts);
                m.mutate("payload".into());
                m.mutate_with("payload".into(), call_opts);
                let _p = m.mutate_async("payload".into());
                let _p2 = m.mutate_async_with("payload".into(), call_opts);
            }
            "#,
            CargoCheckDeps {
                mires_react: true,
                ..CargoCheckDeps::default()
            },
        );

        let query_out = generate_from_file(
            &rq_entry,
            &BindgenOptions {
                module: Some("@tanstack/react-query".to_owned()),
                use_mires_react: true,
                include: vec!["useQuery".to_owned()],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root.clone()),
                ..BindgenOptions::default()
            },
        )
        .expect("live react-query --include useQuery succeeds");
        assert_valid_generated_rust(&query_out.code);
        // `use_query_typed` must bind `UseQueryOptions`, NOT `DefinedInitialDataOptions`.
        let typed_fn_line = query_out
            .code
            .lines()
            .find(|l| l.contains("pub fn use_query_typed<"))
            .expect("use_query_typed function");
        assert!(
            typed_fn_line.contains("UseQueryOptions<"),
            "use_query_typed must bind primary UseQueryOptions overload, got:\n{typed_fn_line}"
        );
        // `UseQueryOptions.query_fn` must be `Option<JsFn<...>>` so builder accepts closures.
        let uqo_block = query_out
            .code
            .split("pub struct UseQueryOptions<")
            .nth(1)
            .expect("UseQueryOptions struct")
            .split("\n}\n")
            .next()
            .expect("UseQueryOptions body");
        assert!(
            uqo_block.contains("pub query_fn: Option<JsFn<"),
            "UseQueryOptions.query_fn must be Option<JsFn<...>>, got:\n{uqo_block}"
        );
        assert_cargo_check_passes(
            "round3b_live_rq_use_query",
            &query_out.code,
            r#"
            use mires::prelude::*;
            #[allow(dead_code)]
            fn smoke(key: JsArray<JsValue>) {
                let opts = generated::UseQueryOptions::<JsString>::builder()
                    .query_key(key)
                    .query_fn(move || Promise::resolve(JsValue::undefined()))
                    .build();
                let res: generated::UseQueryResult<JsString> = generated::use_query(opts);
                let _: Option<JsString> = res.data();

                let typed_opts =
                    generated::UseQueryOptions::<JsString, JsValue, JsString, JsArray<JsValue>>::builder()
                        .query_key(key)
                        .query_fn(move |_ctx: generated::QueryFunctionContext<JsArray<JsValue>>| {
                            JsString::new("ok")
                        })
                        .build();
                let typed_res = generated::use_query_typed::<
                    JsString,
                    JsValue,
                    JsString,
                    JsArray<JsValue>,
                >(typed_opts, None);
                let _: Option<JsString> = typed_res.data();
            }
            "#,
            CargoCheckDeps::default(),
        );
    }

    // 2. Live framer-motion: RenderTarget / StyleSubject no longer copy 300+ DOM properties.
    let fm_entry = oracle_root
        .join("node_modules")
        .join("framer-motion")
        .join("dist")
        .join("index.d.ts");
    if fm_entry.is_file() {
        let fm_out = generate_from_file(
            &fm_entry,
            &BindgenOptions {
                module: Some("framer-motion".to_owned()),
                use_mires_react: true,
                include: vec![
                    "AnimatePresence".to_owned(),
                    "MotionConfig".to_owned(),
                    "LazyMotion".to_owned(),
                    "useAnimation".to_owned(),
                    "useScroll".to_owned(),
                    "useSpring".to_owned(),
                    "RenderTarget".to_owned(),
                ],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root),
                ..BindgenOptions::default()
            },
        )
        .expect("live framer-motion bindgen succeeds");
        assert_valid_generated_rust(&fm_out.code);
        assert!(
            !fm_out.code.contains("aria_active_descendant_element")
                && !fm_out.code.contains("pub inner_width:"),
            "framer-motion leaked giant DOM prototype properties"
        );
        assert!(
            fm_out.code.len() < 165_000,
            "framer-motion selected output unexpectedly bloated: {} bytes",
            fm_out.code.len()
        );
    }
}

#[test]
fn round3b_item2_default_export_merged_with_type_succeeds_under_include_default() {
    let root = make_temp_test_dir("round3b_react_select_default");
    let react_dir = root.join("node_modules").join("@types").join("react");
    std::fs::create_dir_all(&react_dir).expect("mkdir @types/react");
    std::fs::write(
        react_dir.join("index.d.ts"),
        r#"
            export namespace JSX {
                export interface Element {}
            }
            export interface ReactElement {}
            export type FC<P = {}> = (props: P) => ReactElement | null;
        "#,
    )
    .expect("write minimal react types");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            import * as React from "react";
            export interface SelectOption {
                value: string;
                label: string;
            }
            export interface StateManagerProps<Option = SelectOption> {
                options?: Option[];
                isMulti?: boolean;
                placeholder?: string;
            }
            type StateManagedSelect = <Option = SelectOption>(
                props: StateManagerProps<Option>,
            ) => React.ReactElement;
            declare const StateManagedSelect: StateManagedSelect;
            export default StateManagedSelect;
        "#,
    )
    .expect("write react-select fixture");

    let flattened = ts_resolve::resolve_with_tsc(&entry, true, &["default".to_owned()])
        .expect("ts_resolve --include default succeeds");
    assert!(
        flattened.contains("export default StateManagedSelect;"),
        "ts_resolve dropped `export default StateManagedSelect;`:\n{flattened}"
    );

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("react-select".to_owned()),
            use_mires_react: true,
            include: vec!["default".to_owned()],
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("react-select --include default bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);

    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("pub fn StateManagedSelect("),
        "expected StateManagedSelect component:\n{}",
        out.code
    );
    assert_cargo_check_passes(
        "round3b_item2_react_select_default",
        &out.code,
        r#"
        use mires_react::prelude::*;
        #[allow(dead_code)]
        fn smoke() -> Element {
            rsx! {
                <generated::StateManagedSelect is_multi={true} placeholder="Pick one" />
            }
        }
        "#,
        CargoCheckDeps {
            mires_react: true,
            ..CargoCheckDeps::default()
        },
    );
}

#[test]
fn round3b_item3_required_inline_callback_fields_keep_builder_setters() {
    let strict_dts = r#"
        export interface StrictOpts {
            onChange: (value: string, event?: number) => void;
        }
        export declare function initStrict(opts: StrictOpts): void;
    "#;
    let strict_out = generate_from_dts(
        strict_dts,
        &BindgenOptions {
            module: Some("cb-strict".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("strict optional-param inline callback succeeds");
    assert_valid_generated_rust(&strict_out.code);
    assert!(
        strict_out.warnings.is_empty(),
        "expected --strict zero warnings for optional-param inline callback, got {:?}",
        strict_out.warnings
    );
    assert_eq!(
        strict_out.stats.degraded_types, 0,
        "expected --strict zero degraded types for optional-param inline callback:\n{}",
        strict_out.code
    );
    assert!(
        strict_out
            .code
            .contains("pub on_change: JsFn<(JsString, JsValue), ()>,"),
        "expected JsFn<(JsString, JsValue), ()> field:\n{}",
        strict_out.code
    );

    let full_dts = r#"
        export interface Opts {
            onChange: (value: string, event?: number) => void;
            onRest: (...args: string[]) => void;
            onGen: <T>(x: T) => T;
        }
        export declare function configure(opts: Opts): void;
    "#;
    let out = generate_from_dts(
        full_dts,
        &BindgenOptions {
            module: Some("cb-opts".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("inline callback opts bindgen succeeds");
    assert_valid_generated_rust(&out.code);
    let opts_block = out
        .code
        .split("pub struct Opts {")
        .nth(1)
        .expect("Opts struct")
        .split("\n}\n")
        .next()
        .expect("Opts body");
    for expected in [
        "pub on_change: JsFn<(JsString, JsValue), ()>,",
        "pub on_rest: JsValue,",
        "pub on_gen: JsFn<(JsValue,), JsValue>,",
    ] {
        assert!(
            opts_block.contains(expected),
            "Opts struct missing `{expected}`:\n{opts_block}"
        );
    }
    assert!(
        !out.warnings.iter().any(|w| w.contains("unresolved type")),
        "generic inline callback must not emit fake unresolved type warnings: {:?}",
        out.warnings
    );
    assert_cargo_check_passes(
        "round3b_item3_inline_callbacks",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke(raw_cb: JsValue) {
            let opts = generated::Opts::builder()
                .on_change(|_value: JsString, _ev: JsValue| {})
                .on_rest(raw_cb)
                .on_gen(|x: JsValue| x)
                .build();
            generated::configure(opts);
            opts.on_change("hello");
            opts.on_change_with("hello", 1.0);
            let _ = opts.on_gen("x");
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round3b_item4_discriminated_union_prop_preserves_arrow_return_union() {
    let root = make_temp_test_dir("round3b_union_arrow");
    let react_dir = root.join("node_modules").join("@types").join("react");
    std::fs::create_dir_all(&react_dir).expect("mkdir @types/react");
    std::fs::write(
        react_dir.join("index.d.ts"),
        r#"
            export namespace JSX {
                export interface Element {}
            }
            export type FC<P = {}> = (props: P) => JSX.Element | null;
        "#,
    )
    .expect("write minimal react types");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            import * as React from "react";
            type Props =
                | { mode: "a"; onDone?: () => void | Promise<void> }
                | { mode: "b"; onDone?: () => void | Promise<void> };
            export declare const ActionBar: React.FC<Props>;
        "#,
    )
    .expect("write union arrow fixture");

    let flattened =
        ts_resolve::resolve_with_tsc(&entry, true, &[]).expect("ts_resolve union arrow succeeds");
    assert!(
        !flattened.contains("(() => void) | Promise<void>"),
        "splitTopLevelUnion broke `() => void | Promise<void>`:\n{flattened}"
    );
    assert!(
        flattened.contains("() => void | Promise<void>"),
        "expected preserved `() => void | Promise<void>`:\n{flattened}"
    );

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("action-bar".to_owned()),
            use_mires_react: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("union arrow bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&out.code);
    assert!(
        out.code.contains("on_done: Option<JsFn<(), JsValue>>,"),
        "expected typed Option<JsFn<(), JsValue>> prop on ActionBar:\n{}",
        out.code
    );
    assert_cargo_check_passes(
        "round3b_item4_union_arrow",
        &out.code,
        r#"
        use mires_react::prelude::*;
        #[allow(dead_code)]
        fn smoke() -> Element {
            rsx! {
                <generated::ActionBar mode="a" />
            }
        }
        "#,
        CargoCheckDeps {
            mires_react: true,
            ..CargoCheckDeps::default()
        },
    );
}

#[test]
fn round3b_item5_typed_companion_follows_primary_overload_and_query_fn_accepts_closures() {
    let dts = r#"
        export declare const skipToken: unique symbol;
        export interface QueryFunctionContext {
            signal: unknown;
        }
        export type QueryFunction<T = unknown> = (context: QueryFunctionContext) => T | Promise<T>;
        export interface DefinedInitialDataOptions<T = unknown> {
            queryKey: string[];
            initialData: T;
            queryFn?: QueryFunction<T> | typeof skipToken;
        }
        export interface UndefinedInitialDataOptions<T = unknown> {
            queryKey: string[];
            initialData?: undefined;
            queryFn?: QueryFunction<T> | typeof skipToken;
        }
        export interface UseQueryOptions<T = unknown> {
            queryKey: string[];
            enabled?: boolean;
            queryFn?: QueryFunction<T> | typeof skipToken;
        }
        export interface DefinedUseQueryResult<T = unknown> {
            data: T;
        }
        export interface UseQueryResult<T = unknown> {
            data?: T;
        }
        export declare function useQuery<T = unknown>(
            options: DefinedInitialDataOptions<T>,
        ): DefinedUseQueryResult<T>;
        export declare function useQuery<T = unknown>(
            options: UndefinedInitialDataOptions<T>,
        ): UseQueryResult<T>;
        export declare function useQuery<T = unknown>(
            options: UseQueryOptions<T>,
        ): UseQueryResult<T>;

        export declare class QueryClient {
            fetchQuery<T = unknown>(options: DefinedInitialDataOptions<T>): Promise<T>;
            fetchQuery<T = unknown>(options: UseQueryOptions<T>): Promise<T>;
        }
    "#;
    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("rq-dx".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("rq-dx bindgen succeeds");
    assert_valid_generated_rust(&out.code);

    let typed_fn_line = out
        .code
        .lines()
        .find(|l| l.contains("pub fn use_query_typed<"))
        .expect("use_query_typed line");
    assert!(
        typed_fn_line.contains("options: UseQueryOptions"),
        "use_query_typed must bind primary UseQueryOptions overload:\n{typed_fn_line}"
    );
    let typed_method_line = out
        .code
        .lines()
        .find(|l| l.contains("pub fn fetch_query_typed<"))
        .expect("fetch_query_typed line");
    assert!(
        typed_method_line.contains("options: UseQueryOptions"),
        "fetch_query_typed must bind primary UseQueryOptions overload:\n{typed_method_line}"
    );

    let uqo_block = out
        .code
        .split("pub struct UseQueryOptions")
        .nth(1)
        .expect("UseQueryOptions")
        .split("\n}\n")
        .next()
        .expect("UseQueryOptions body");
    assert!(
        uqo_block.contains("pub query_fn: Option<JsFn<(QueryFunctionContext,), JsValue>>,"),
        "UseQueryOptions.query_fn must unwrap unique-symbol skipToken sentinel:\n{uqo_block}"
    );

    assert_cargo_check_passes(
        "round3b_item5_query_dx",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke(keys: JsArray<JsString>) {
            let opts = generated::UseQueryOptions::builder()
                .query_key(keys)
                .query_fn(move || Promise::resolve(JsValue::undefined()))
                .build();
            let _res = generated::use_query(opts);

            let typed_opts = generated::UseQueryOptions::builder()
                .query_key(keys)
                .query_fn(move |_ctx: generated::QueryFunctionContext| JsString::new("ok"))
                .build();
            let typed_res: generated::UseQueryResult<JsString> =
                generated::use_query_typed::<JsString>(typed_opts);
            let _: Option<JsString> = typed_res.data();
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round3b_item6_extends_mouse_event_promise_and_giant_dom_elision() {
    let root = make_temp_test_dir("round3b_dom_and_promise");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export interface MyMouseEvent extends MouseEvent {
                customTag: string;
            }
            export interface MyPromise extends Promise<string> {
                cancel(): void;
            }
            export interface Cancelable<T> extends Promise<T> {
                cancel(): void;
            }
            export type WindowWrapper = Window & { appId: string };
            export type RenderTarget = HTMLElement | SVGElement;
            export declare function startTask(): MyPromise;
            export declare function startGeneric<T>(val: T): Cancelable<T>;
        "#,
    )
    .expect("write dom & promise fixture");

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("dom-promise".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("dom & promise bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&out.code);

    // 1. MouseEvent preserves concrete pointer coordinates & Event methods without mires-web.
    let mouse_block = out
        .code
        .split("pub struct MyMouseEvent {")
        .nth(1)
        .expect("MyMouseEvent")
        .split("\n}\n")
        .next()
        .expect("MyMouseEvent body");
    for expected in [
        "pub custom_tag: JsString,",
        "pub client_x: f64,",
        "pub client_y: f64,",
        "pub button: f64,",
    ] {
        assert!(
            mouse_block.contains(expected),
            "MyMouseEvent missing `{expected}`:\n{mouse_block}"
        );
    }
    assert!(
        out.code.contains("pub fn prevent_default(&self);"),
        "MyMouseEvent missing prevent_default():\n{}",
        out.code
    );

    // 2. Promise<string> / Promise<T> stays awaitable (IntoFuture + TypedPromise) and .then-able.
    assert!(
        out.code
            .contains("impl ::core::future::IntoFuture for MyPromise")
            && out
                .code
                .contains("pub fn as_promise(self) -> ::mires::TypedPromise<JsString>")
            && out.code.contains(r#"#[js(method = "then")]"#),
        "MyPromise missing IntoFuture / TypedPromise / then:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("impl<T> ::core::future::IntoFuture for Cancelable<T>"),
        "generic Cancelable<T> missing IntoFuture:\n{}",
        out.code
    );

    // 3. Giant DOM globals (Window, HTMLElement, SVGElement) do NOT bloat user types.
    assert!(
        !out.code.contains("pub inner_width:")
            && !out.code.contains("aria_active_descendant_element"),
        "Window / HTMLElement bloated output with giant DOM prototype members:\n{}",
        out.code
    );

    assert_cargo_check_passes(
        "round3b_item6_mouse_and_promise",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        async fn smoke(ev: generated::MyMouseEvent) {
            let _x: f64 = ev.client_x();
            ev.prevent_default();

            let p = generated::start_task();
            p.cancel();
            let _chained = p.then(|s: JsString| s);
            let _tp: TypedPromise<JsString> = p.into();
            let _awaited: Result<JsString, JsValue> = p.await;

            let gp: generated::Cancelable<f64> = generated::start_generic(1.0);
            gp.cancel();
            let _g_awaited: Result<f64, JsValue> = gp.await;
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round3b_item7_cwd_independent_mires_web_partial_generic_cb_and_iface_namespace_merge() {
    // 7a: --use-mires-web stays resilient when @types/react/global.d.ts augments global `Event`
    // and regardless of process CWD.
    let root = make_temp_test_dir("round3b_item7_web_and_merge");
    let react_dir = root.join("node_modules").join("@types").join("react");
    std::fs::create_dir_all(&react_dir).expect("mkdir @types/react");
    std::fs::write(
        react_dir.join("global.d.ts"),
        "interface Event { __reactGlobalAugment?: boolean; }\n",
    )
    .expect("write react global augmentation");
    let web_entry = root.join("events.d.ts");
    std::fs::write(
        &web_entry,
        r#"
            export interface AppEvent extends Event {
                source: string;
            }
            export interface MergedBox {
                value: number;
            }
            export namespace MergedBox {
                export function create(v: number): MergedBox;
            }
        "#,
    )
    .expect("write events & merged interface fixture");

    let flattened = ts_resolve::resolve_with_tsc_web(&web_entry, false, true, &[])
        .expect("ts_resolve --use-mires-web succeeds");
    assert!(
        flattened.contains("export interface AppEvent extends Event"),
        "global Event augmentation broke --use-mires-web heritage:\n{flattened}"
    );
    assert!(
        !flattened.contains(r#"import * as React from "react""#),
        "non-React file spuriously imported React due to Event augmentation:\n{flattened}"
    );
    assert!(
        flattened.contains("export interface MergedBox")
            && flattened.contains("export declare namespace MergedBox"),
        "interface merged with namespace dropped namespace:\n{flattened}"
    );

    let web_out = generate_from_file(
        &web_entry,
        &BindgenOptions {
            module: Some("ev-kit".to_owned()),
            use_mires_web: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("web + merged interface bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&web_out.code);
    assert!(
        web_out
            .code
            .contains("#[js_interface(extends = mires_web::Event)]\npub struct AppEvent"),
        "expected mires_web::Event extends:\n{}",
        web_out.code
    );
    assert!(
        web_out.code.contains("pub struct MergedBox {")
            && web_out.code.contains("pub mod merged_box {"),
        "expected both MergedBox struct and merged_box module:\n{}",
        web_out.code
    );
    assert_cargo_check_passes(
        "round3b_item7_web_and_merge",
        &web_out.code,
        r#"
        #[allow(dead_code)]
        fn smoke(ev: generated::AppEvent) {
            let _: mires_web::Event = ev.into();
            let b: generated::MergedBox = generated::merged_box::create(42.0);
            let _: f64 = b.value();
        }
        "#,
        CargoCheckDeps {
            mires_react: false,
            mires_web: true,
        },
    );

    // 7b: Callback-return-only generic `B` is NOT erased to `JsValue` when another generic `A`
    // remains live (because `IntoJsFn` ergonomic wrapping only activates when `kept_tps.is_empty()`).
    let cb_dts = r#"
        export declare function apply<A, B>(x: A, cb: (v: A) => B): A;
        export declare class Runner {
            run<A, B>(x: A, cb: (v: A) => B): A;
        }
    "#;
    let cb_out = generate_from_dts(
        cb_dts,
        &BindgenOptions {
            module: Some("cb-generic".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("partial generic callback bindgen succeeds");
    assert_valid_generated_rust(&cb_out.code);
    assert!(
        cb_out
            .code
            .contains("pub fn apply<A, B>(x: A, cb: JsFn<(A,), B>) -> A;"),
        "apply<A, B> erroneously erased B while A stayed generic:\n{}",
        cb_out.code
    );
    assert!(
        cb_out
            .code
            .contains("pub fn run<A, B>(&self, x: A, cb: JsFn<(A,), B>) -> A;"),
        "Runner::run<A, B> erroneously erased B while A stayed generic:\n{}",
        cb_out.code
    );
    assert_cargo_check_passes(
        "round3b_item7_partial_generic_cb",
        &cb_out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke(runner: generated::Runner, cb: JsFn<(f64,), JsString>) {
            let _: f64 = generated::apply(1.0, cb);
            let _: f64 = runner.run(2.0, cb);
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round4_blocker5_callable_properties_and_methods_emit_both_builder_and_this_method() {
    let dts = r#"
        export type OnChange = (v: string, ev?: number) => void;
        export interface FormatFn {
            (v: string, fmt?: string): string;
        }
        export interface Opts {
            onChange: OnChange;
            format: FormatFn;
            render(label: string, bold?: boolean): string;
            onOptional?: OnChange;
        }
        export interface QueryResult {
            data: unknown;
            refetch: () => Promise<QueryResult>;
            toggleSorting: (desc?: boolean, isMulti?: boolean) => void;
        }
        export declare function initOpts(opts: Opts): void;
        export declare function useQueryMock(): QueryResult;
    "#;
    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("dual-callables".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("dual-callables bindgen succeeds");
    assert_valid_generated_rust(&out.code);
    assert!(
        out.warnings.is_empty(),
        "expected --strict zero warnings, got {:?}",
        out.warnings
    );
    assert_eq!(
        out.stats.degraded_types, 0,
        "expected --strict zero degraded types:\n{}",
        out.code
    );
    for expected in [
        "#[js(no_getter, mutable)]",
        "pub on_change: JsFn<(JsString, JsValue), ()>,",
        "pub format: JsFn<(JsString, JsValue), JsString>,",
        "#[js(no_getter)]",
        "pub render: JsFn<(JsString, JsValue), JsString>,",
        "pub on_optional: Option<JsFn<(JsString, JsValue), ()>>,",
        r#"#[js(method = "onChange")]"#,
        r#"#[js(method = "format")]"#,
        r#"#[js(method = "render")]"#,
        r#"#[js(method = "refetch")]"#,
        r#"#[js(method = "toggleSorting")]"#,
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "round4_blocker5_dual_callables",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke() {
            // Builder setters accept closures directly for named, callable-iface, method-syntax,
            // and optional callbacks.
            let opts = generated::Opts::builder()
                .on_change(|_v: JsString, _ev: JsValue| {})
                .format(|v: JsString| v)
                .render(|label: JsString| label)
                .on_optional(|_v: JsString| {})
                .build();
            generated::init_opts(opts);
            // Methods also work with preserved `this` and optional trailing param splitting.
            opts.on_change("a");
            opts.on_change_with("a", 2.0);
            let _: JsString = opts.format("hi");
            let _: JsString = opts.format_with("hi", "upper");
            let _: JsString = opts.render("ok");
            let _: JsString = opts.render_with("ok", true);

            // Inline properties on returned handles (`refetch`, `toggleSorting`) invoke as
            // `this`-preserving methods AND still expose builder setters!
            let q = generated::use_query_mock();
            let _: TypedPromise<generated::QueryResult> = q.refetch();
            q.toggle_sorting();
            q.toggle_sorting_with(Some(true), Some(false));

            let mock_q = generated::QueryResult::builder()
                .refetch(move || TypedPromise::<generated::QueryResult>::resolve(q))
                .toggle_sorting(|| {})
                .build();
            let _: TypedPromise<generated::QueryResult> = mock_q.refetch();
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round4_blocker6_promise_array_intersection_and_class_extends_promise() {
    let root = make_temp_test_dir("round4_blocker6_promises");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export interface Row {
                id: number;
                name: string;
            }
            export interface RowQuery extends Promise<Row[]> {
                limit(n: number): RowQuery;
            }
            export type ResponseHandle = { ok: boolean; status: number } & Promise<string>;
            export type RowIntersection = { total: number } & Promise<Row[]>;
            export declare class Job extends Promise<string> {
                cancel(): void;
            }
            export declare class RowJob extends Promise<Row[]> {
                cancel(): void;
            }
            export declare function queryRows(): RowQuery;
            export declare function fetchHandle(): ResponseHandle;
            export declare function fetchRowsIntersection(): RowIntersection;
            export declare function startJob(): Job;
            export declare function startRowJob(): RowJob;
        "#,
    )
    .expect("write promise fixture");

    let out = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("promise-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("promise-kit bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&out.code);

    for expected in [
        "impl ::core::future::IntoFuture for RowQuery {",
        "impl ::core::future::IntoFuture for ResponseHandle {",
        "impl ::core::future::IntoFuture for RowIntersection {",
        "impl ::core::future::IntoFuture for Job {",
        "impl ::core::future::IntoFuture for RowJob {",
        "impl ::core::convert::From<ResponseHandle> for ::mires::Promise {",
        "impl ::core::convert::From<Job> for ::mires::Promise {",
    ] {
        assert!(
            out.code.contains(expected),
            "missing `{expected}` in:\n{}",
            out.code
        );
    }

    assert_cargo_check_passes(
        "round4_blocker6_promises",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        async fn smoke() {
            let q = generated::query_rows();
            let _tp: TypedPromise<JsArray<generated::Row>> = q.as_promise();
            let _p: Promise = q.into();
            let _rows: Result<JsValue, JsValue> = q.await;

            let h = generated::fetch_handle();
            let _ok: bool = h.ok();
            let _p2: Promise = h.into();
            let _text: Result<JsString, JsValue> = h.await;

            let ri = generated::fetch_rows_intersection();
            let _total: f64 = ri.total();
            let _ri_res: Result<JsValue, JsValue> = ri.await;

            let job = generated::start_job();
            job.cancel();
            let _p3: Promise = job.into();
            let _job_res: Result<JsString, JsValue> = job.await;

            let rjob = generated::start_row_job();
            rjob.cancel();
            let _rjob_res: Result<JsValue, JsValue> = rjob.await;
        }
        "#,
        CargoCheckDeps::default(),
    );
}

#[test]
fn round4_blocker7_web_types_keep_members_response_mires_web_and_global_this_compact() {
    let root = make_temp_test_dir("round4_blocker7_web_types");
    let entry = root.join("index.d.ts");
    std::fs::write(
        &entry,
        r#"
            export interface MyReq extends Request {
                userId: string;
            }
            export interface KyResponse extends Response {
                json<T = unknown>(): Promise<T>;
            }
            export type EmblaWindow = Window & typeof globalThis;
            export type CustomGlobal = typeof globalThis & {
                appVersion: string;
            };
            export interface NamedMap extends Map<string, number> {
                label: string;
            }
            export interface ZonedDate extends Date {
                tz: string;
            }
            export declare function inspectReq(req: MyReq): void;
            export declare function sendRequest(): Promise<KyResponse>;
            export declare function getWin(): EmblaWindow;
            export declare function getCustomGlobal(): CustomGlobal;
            export declare function getMap(): NamedMap;
            export declare function getDate(): ZonedDate;
        "#,
    )
    .expect("write web-types fixture");

    // 1. Without `--use-mires-web`: Request, Response, Map, Date keep inherited members;
    //    `Window & typeof globalThis` stays compact (does NOT copy globalThis DOM globals!).
    let out_plain = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("web-kit".to_owned()),
            use_mires_web: false,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("plain web-kit bindgen succeeds");
    assert_valid_generated_rust(&out_plain.code);
    assert!(
        out_plain.code.len() < 30_000,
        "Window & typeof globalThis bloated output ({} bytes)!",
        out_plain.code.len()
    );
    assert!(
        !out_plain.code.contains("pub html_div_element"),
        "typeof globalThis leaked DOM constructors into output!"
    );
    let my_req_block = out_plain
        .code
        .split("pub struct MyReq {")
        .nth(1)
        .expect("MyReq struct")
        .split("\n}\n")
        .next()
        .expect("MyReq body");
    for expected in [
        "pub user_id: JsString,",
        "pub url: JsString,",
        "pub method: JsString,",
        "pub headers:",
    ] {
        assert!(
            my_req_block.contains(expected),
            "MyReq missing inherited Request member `{expected}`:\n{my_req_block}"
        );
    }
    let ky_resp_block = out_plain
        .code
        .split("pub struct KyResponse {")
        .nth(1)
        .expect("KyResponse struct")
        .split("\n}\n")
        .next()
        .expect("KyResponse body");
    for expected in [
        "pub status: f64,",
        "pub ok: bool,",
        "pub headers:",
        "pub text:",
    ] {
        assert!(
            ky_resp_block.contains(expected),
            "KyResponse missing inherited Response member `{expected}`:\n{ky_resp_block}"
        );
    }
    assert!(
        out_plain.code.contains("pub app_version: JsString,"),
        "CustomGlobal missing own property:\n{}",
        out_plain.code
    );
    assert!(
        out_plain.code.contains("pub label: JsString,")
            && out_plain.code.contains("pub fn get(&self,")
            && out_plain.code.contains("pub tz: JsString,")
            && out_plain.code.contains(r#"#[js(method = "getTime")]"#),
        "NamedMap / ZonedDate missing inherited Map/Date members:\n{}",
        out_plain.code
    );

    // 2. With `--use-mires-web`: `extends Response` MUST compile cleanly (no broken
    //    `#[js_interface(extends = mires_web::Response)]` on affine `Response`!) and keep
    //    `status`, `ok`, `headers: mires_web::Headers`, `text()`, `json()`.
    let out_web = generate_from_file(
        &entry,
        &BindgenOptions {
            module: Some("web-kit".to_owned()),
            use_mires_web: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("mires-web web-kit bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&out_web.code);
    assert!(
        !out_web.code.contains("extends = mires_web::Response"),
        "affine mires_web::Response must not appear in extends:\n{}",
        out_web.code
    );
    assert!(
        out_web
            .code
            .contains("pub type EmblaWindow = mires_web::Window;"),
        "Window & typeof globalThis should collapse to mires_web::Window:\n{}",
        out_web.code
    );

    assert_cargo_check_passes(
        "round4_blocker7_web_types_mires_web",
        &out_web.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        async fn smoke(req: generated::MyReq, resp: generated::KyResponse) {
            let _: JsString = req.user_id();
            let _: JsString = req.url();
            let _: JsString = req.method();
            let _: mires_web::Headers = req.headers();

            let _: f64 = resp.status();
            let _: bool = resp.ok();
            let _: mires_web::Headers = resp.headers();
            let _: TypedPromise<JsString> = resp.text();
            let _: Promise = resp.json();

            let _w: mires_web::Window = generated::get_win();
            let _g = generated::get_custom_global();
            let _: JsString = _g.app_version();
        }
        "#,
        CargoCheckDeps {
            mires_react: false,
            mires_web: true,
        },
    );
}

#[test]
fn round4_dx_generic_fn_types_navigate_function_and_live_mutation_query_ergonomics() {
    // 1. Generic function types stay typed `JsFn<...>` instead of degrading to `JsValue`.
    let dts = r#"
        export interface RegisterOptions { required?: boolean; }
        export interface RegisterReturn { name: string; }
        export type UseFormRegister<T> = <K extends string>(
            name: K,
            options?: RegisterOptions,
        ) => RegisterReturn;
        export type SortBy = <T>(items: T[], key?: (x: T) => unknown) => T[];
        export interface NavigateOptions { replace?: boolean; }
        export interface Path { pathname?: string; }
        export type To = string | Path;
        export interface NavigateFunction {
            (to: To, options?: NavigateOptions): void | Promise<void>;
            (delta: number): void | Promise<void>;
        }
        export declare function useNavigate(): NavigateFunction;
        export declare const sortBy: SortBy;
    "#;
    let out = generate_from_dts(
        dts,
        &BindgenOptions {
            module: Some("dx-kit".to_owned()),
            emit_header: true,
            ..BindgenOptions::default()
        },
    )
    .expect("dx-kit bindgen succeeds");
    assert_valid_generated_rust(&out.code);
    assert!(
        out.warnings.is_empty(),
        "generic function types must not emit degradation warnings under --strict: {:?}",
        out.warnings
    );
    assert!(
        out.code
            .contains("pub type UseFormRegister = JsFn<(JsValue, JsValue), RegisterReturn>;"),
        "UseFormRegister degraded to JsValue:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("pub type SortBy = JsFn<(JsArray<JsValue>, JsValue), JsArray<JsValue>>;"),
        "SortBy degraded to JsValue:\n{}",
        out.code
    );
    assert_cargo_check_passes(
        "round4_dx_generic_fn_and_navigate",
        &out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke() {
            let nav = generated::use_navigate();
            let _ = nav.call("/home");
            let opts = generated::NavigateOptions::builder().replace(Some(true)).build();
            let _ = nav.call_with("/home", opts);
            let _ = nav.call_delta(-1.0);
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 2. Live `@tanstack/react-query`: `query_key(["users"])`, `q.refetch()`, and
    //    `mutation_fn(|_| TypedPromise::from_rust_future(...))` all compile cleanly!
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repository root");
    let oracle_root = workspace_root.join("oracle").join("bindgen-real-npm");
    let rq_entry = oracle_root
        .join("node_modules")
        .join("@tanstack")
        .join("react-query")
        .join("build")
        .join("modern")
        .join("index.d.ts");
    if rq_entry.is_file() {
        let rq_out = generate_from_file(
            &rq_entry,
            &BindgenOptions {
                module: Some("@tanstack/react-query".to_owned()),
                use_mires_react: true,
                include: vec!["useQuery".to_owned(), "useMutation".to_owned()],
                emit_header: true,
                ts_resolve: true,
                js_root: Some(oracle_root),
                ..BindgenOptions::default()
            },
        )
        .expect("live react-query useQuery+useMutation succeeds");
        assert_valid_generated_rust(&rq_out.code);
        assert_cargo_check_passes(
            "round4_live_tanstack_query_and_mutation_dx",
            &rq_out.code,
            r#"
            use mires::prelude::*;
            #[allow(dead_code)]
            fn smoke() {
                let q_opts = generated::UseQueryOptions::default_builder()
                    .query_key(JsArray::from_iter(["users"]))
                    .query_fn(|| TypedPromise::<String>::from_rust_future(async move {
                        Ok(String::from("ok"))
                    }))
                    .build();
                let _q_opts2 = generated::UseQueryOptions::default_builder()
                    .query_key(["users"].into())
                    .build();
                let q = generated::use_query(q_opts);
                let _refetched = q.refetch();

                let m_opts = generated::UseMutationOptions::default_builder()
                    .mutation_fn(|_vars: JsValue| TypedPromise::<String>::from_rust_future(async move {
                        Ok(String::from("saved"))
                    }))
                    .build();
                let m = generated::use_mutation(m_opts);
                let call_opts = generated::MutateOptions::builder().build();
                m.mutate("payload".into());
                m.mutate_with("payload".into(), call_opts);
            }
            "#,
            CargoCheckDeps {
                mires_react: true,
                ..CargoCheckDeps::default()
            },
        );
    }
}

#[test]
fn round5_mouse_event_full_members_htmlelement_warning_promise_like_and_tuple_rest() {
    let root = make_temp_test_dir("round5_web_promise_tuple");

    // 1. `interface X extends MouseEvent` preserves ALL standard Event/UIEvent/MouseEvent members
    //    without `--use-mires-web` (zero silent stripping of bubbles/composedPath/stopImmediatePropagation/getModifierState).
    let mouse_entry = root.join("mouse.d.ts");
    std::fs::write(
        &mouse_entry,
        r#"
            export interface X extends MouseEvent {
                customTag: string;
            }
        "#,
    )
    .expect("write mouse fixture");
    let mouse_out = generate_from_file(
        &mouse_entry,
        &BindgenOptions {
            module: Some("mouse-kit".to_owned()),
            use_mires_web: false,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("MouseEvent bindgen succeeds");
    assert_valid_generated_rust(&mouse_out.code);
    for expected in [
        "pub custom_tag: JsString,",
        "pub bubbles: bool,",
        r#"#[js(method = "composedPath")]"#,
        r#"#[js(method = "stopImmediatePropagation")]"#,
        r#"#[js(method = "getModifierState")]"#,
    ] {
        assert!(
            mouse_out.code.contains(expected),
            "interface X extends MouseEvent missing `{expected}`:\n{}",
            mouse_out.code
        );
    }
    // Without `--use-mires-web`, `UIEvent.view: Window | null` / `initMouseEvent(..., view)`
    // truthfully warns that `Window` degraded to `JsValue` (matching 0.2.2 `--strict` behavior),
    // while `--use-mires-web` emits typed `mires_web::MouseEvent` heritage with zero warnings.
    assert!(
        mouse_out.warnings.iter().any(|w| w.contains("Window")),
        "expected Window degradation warning on MouseEvent without --use-mires-web, got: {:?}",
        mouse_out.warnings
    );
    let mouse_web = generate_from_file(
        &mouse_entry,
        &BindgenOptions {
            module: Some("mouse-kit".to_owned()),
            use_mires_web: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("MouseEvent --use-mires-web bindgen succeeds");
    assert_valid_generated_rust(&mouse_web.code);
    assert!(
        mouse_web.warnings.is_empty() && mouse_web.code.contains("extends = mires_web::MouseEvent"),
        "MouseEvent with --use-mires-web should emit zero warnings and mires_web::MouseEvent heritage: warnings={:?}\n{}",
        mouse_web.warnings,
        mouse_web.code
    );
    assert_cargo_check_passes(
        "round5_mouse_event_full_members",
        &mouse_out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke(ev: generated::X) {
            let _: JsString = ev.custom_tag();
            let _: bool = ev.bubbles();
            let _path = ev.composed_path();
            ev.stop_immediate_propagation();
            let _: bool = ev.get_modifier_state("Shift");
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 2. `interface Y extends HTMLElement` without `--use-mires-web` emits a clear warning naming
    //    `HTMLElement` and `--use-mires-web` (so `--strict` fails loudly), while `--use-mires-web`
    //    succeeds with zero warnings and typed `mires_web::HtmlElement` heritage.
    let el_entry = root.join("el.d.ts");
    std::fs::write(
        &el_entry,
        r#"
            export interface Y extends HTMLElement {
                widgetId: string;
            }
        "#,
    )
    .expect("write HTMLElement fixture");
    let el_plain = generate_from_file(
        &el_entry,
        &BindgenOptions {
            module: Some("el-kit".to_owned()),
            use_mires_web: false,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("HTMLElement plain bindgen succeeds");
    assert_valid_generated_rust(&el_plain.code);
    assert!(
        el_plain
            .warnings
            .iter()
            .any(|w| w.contains("HTMLElement") && w.contains("--use-mires-web")),
        "expected warning naming HTMLElement and --use-mires-web, got: {:?}",
        el_plain.warnings
    );
    let el_web = generate_from_file(
        &el_entry,
        &BindgenOptions {
            module: Some("el-kit".to_owned()),
            use_mires_web: true,
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("HTMLElement mires-web bindgen succeeds");
    assert_valid_generated_rust(&el_web.code);
    assert!(
        el_web.warnings.is_empty(),
        "HTMLElement with --use-mires-web must not emit warnings: {:?}",
        el_web.warnings
    );
    assert!(
        el_web.code.contains("extends = mires_web::Element"),
        "expected mires_web::Element heritage:\n{}",
        el_web.code
    );

    // 3. `interface Thenable extends PromiseLike<string>` assimilates safely via `Promise::resolve`
    //    (never panics via `.read::<::mires::Promise>()` on non-Promise thenables).
    let thenable_entry = root.join("thenable.d.ts");
    std::fs::write(
        &thenable_entry,
        r#"
            export interface Thenable extends PromiseLike<string> {
                label: string;
            }
            export declare function makeThenable(): Thenable;
        "#,
    )
    .expect("write PromiseLike fixture");
    let thenable_out = generate_from_file(
        &thenable_entry,
        &BindgenOptions {
            module: Some("thenable-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("PromiseLike bindgen succeeds");
    assert_valid_generated_rust(&thenable_out.code);
    assert!(
        thenable_out.code.contains("::mires::Promise::resolve(")
            && !thenable_out.code.contains(".read::<::mires::Promise>()"),
        "PromiseLike heritage must assimilate via Promise::resolve, not read::<Promise>():\n{}",
        thenable_out.code
    );
    assert_cargo_check_passes(
        "round5_promise_like_assimilate",
        &thenable_out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        async fn smoke() {
            let t = generated::make_thenable();
            let _: JsString = t.label();
            let _tp: TypedPromise<JsString> = t.as_promise();
            let _p: Promise = t.into();
            let _res: Result<JsString, JsValue> = t.await;
        }
        "#,
        CargoCheckDeps::default(),
    );

    // 4. Tuple-typed rest parameters expand into positional parameters (`mutate(value)` +
    //    `mutate_with(value, opts)`), AND required `JsArray<JsValue>` builder fields preserve
    //    `.read()` and `Default::default()` inference.
    let tuple_entry = root.join("tuple_rest.d.ts");
    std::fs::write(
        &tuple_entry,
        r#"
            export interface MutateOpts {
                retry?: boolean;
            }
            export type MutateFn = (...args: [value: string, opts?: MutateOpts]) => void;
            export type ConditionalMutate<T> = (
                ...args: undefined extends T
                    ? [variables?: T, opts?: MutateOpts]
                    : [variables: T, opts?: MutateOpts]
            ) => void;
            export interface Mutator {
                mutate: MutateFn;
                inlineMutate: (...args: [value: string, opts?: MutateOpts]) => void;
                genericMutate: ConditionalMutate<string>;
                items: unknown[];
            }
            export declare function createMutator(): Mutator;
        "#,
    )
    .expect("write tuple rest fixture");
    let tuple_out = generate_from_file(
        &tuple_entry,
        &BindgenOptions {
            module: Some("tuple-kit".to_owned()),
            emit_header: true,
            ts_resolve: true,
            ..BindgenOptions::default()
        },
    )
    .expect("tuple rest bindgen succeeds");
    let _ = std::fs::remove_dir_all(&root);
    assert_valid_generated_rust(&tuple_out.code);
    assert!(
        tuple_out
            .code
            .contains("pub fn mutate(&self, value: &str);")
            && tuple_out
                .code
                .contains("pub fn mutate_with(&self, value: &str, opts: MutateOpts);")
            && tuple_out
                .code
                .contains("pub fn inline_mutate(&self, value: &str);")
            && tuple_out
                .code
                .contains("pub fn generic_mutate(&self, variables: &str);"),
        "tuple-rest callables must emit positional methods:\n{}",
        tuple_out.code
    );
    assert_cargo_check_passes(
        "round5_tuple_rest_and_js_array_builder",
        &tuple_out.code,
        r#"
        use mires::prelude::*;
        #[allow(dead_code)]
        fn smoke(raw: JsValue) {
            let m = generated::create_mutator();
            let opts = generated::MutateOpts::builder().retry(Some(true)).build();
            m.mutate("x");
            m.mutate_with("x", opts);
            m.inline_mutate("y");
            m.inline_mutate_with("y", opts);
            m.generic_mutate("z");
            m.generic_mutate_with("z", opts);

            // Required `JsArray<JsValue>` builder field infers `.read()`, `Default::default()`,
            // `JsArray::from_iter(...)`, and `["users"].into()` cleanly.
            let _b1 = generated::Mutator::builder().items(raw.read()).build();
            let _b2 = generated::Mutator::builder().items(Default::default()).build();
            let _b3 = generated::Mutator::builder().items(JsArray::from_iter(["users"])).build();
            let _b4 = generated::Mutator::builder().items(["users"].into()).build();
        }
        "#,
        CargoCheckDeps::default(),
    );
}
