//! Unit tests for `#[component]` expansion and diagnostics.

use proc_macro2::TokenStream;
use quote::quote;

use super::expand_component;

fn expand_ok(attr: &str, item: &str) -> String {
    let attr_ts: TokenStream = attr.parse().expect("attr lexes");
    let item_ts: TokenStream = item.parse().expect("item lexes");
    let expanded = expand_component(attr_ts, item_ts).expect("component expands");
    // Verify expansion parses as valid Rust items.
    syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
    let text = expanded.to_string();
    assert!(
        !text.contains("unsafe"),
        "#[component] expansion must never emit `unsafe`:\n{text}"
    );
    // Every emitted #[allow(...)] must carry a `reason = "..."`.
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("allow (") {
        let after = &rest[pos..];
        let end = after.find(')').expect("closing paren for allow");
        let allow_body = &after[..=end];
        assert!(
            allow_body.contains("reason ="),
            "found #[allow(...)] without reason: {allow_body}"
        );
        rest = &after[end + 1..];
    }
    text
}

fn expand_err(attr: &str, item: &str) -> String {
    let attr_ts: TokenStream = attr.parse().expect("attr lexes");
    let item_ts: TokenStream = item.parse().expect("item lexes");
    expand_component(attr_ts, item_ts)
        .expect_err("expected #[component] to fail")
        .to_string()
}

#[test]
fn zero_arg_internal_component_skips_host_box_and_emits_marker_struct() {
    let out = expand_ok("", "pub fn Counter() -> Element { todo!() }");
    assert!(out.contains("pub fn Counter () -> Element"), "{out}");
    assert!(out.contains("pub struct Counter { }"), "{out}");
    assert!(
        out.contains("pub fn __mires_props_builder () -> __MiresBuilder_Counter"),
        "{out}"
    );
    assert!(
        out.contains(
            "pub fn __mires_component () -> :: mires_react :: __private :: Component < () >"
        ),
        "{out}"
    );
    assert!(out.contains("js_once (||"), "{out}");
    assert!(out.contains("register_component :: < () >"), "{out}");
    assert!(out.contains(r#""Counter""#), "{out}");
    assert!(
        out.contains(r#"concat ! (:: core :: module_path ! () , "::Counter")"#),
        "{out}"
    );
    assert!(out.contains("obj0 ()"), "{out}");
    assert!(out.contains("jsx_component_unkeyed"), "{out}");
    assert!(out.contains("jsx_component_keyed"), "{out}");
    assert!(
        out.contains(r#"warn_dropped_props_dev (__mires_raw , "Counter" ,)"#),
        "zero-param component must invoke dev-mode dropped-props check with display name:\n{out}"
    );
    assert!(!out.contains("props_new"), "{out}");
    assert!(!out.contains("pack_rust_props"), "{out}");
    assert!(!out.contains("unpack_rust_props"), "{out}");
    assert!(!out.contains("js_export"), "{out}");
}

#[test]
fn flattening_ssr_context_and_no_memo_expand_cleanly() {
    // Pure internal hook-free components flatten in release builds (no `c(0)` in fn body,
    // `c(0)` only in standalone `__mires_component` closure) and emit direct-to-HTML SSR.
    let flattened = expand_ok(
        "",
        r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
            bump_counter("StatCard");
            rsx! {
                <div class="stat-card" data-testid={test_id}>
                    <span>{label}</span>
                    <strong>{value}</strong>
                </div>
            }
        }"#,
    );
    let fn_end = if cfg!(feature = "ssr") {
        flattened
            .find("fn __mires_ssr_StatCard")
            .expect("support tokens follow fn")
    } else {
        flattened
            .find("struct __MiresMissing_StatCard")
            .expect("support tokens follow fn")
    };
    assert!(
        !flattened[..fn_end].contains("MemoCache :: new"),
        "{flattened}"
    );
    assert!(
        flattened[fn_end..].contains("MemoCache :: new (0_u32)"),
        "{flattened}"
    );
    assert!(
        !flattened.contains("__mires_render_keyed_cached"),
        "{flattened}"
    );
    assert!(!flattened.contains("ActiveKeyedList"), "{flattened}");
    assert!(flattened.contains("set_fresh_element_key"), "{flattened}");
    if cfg!(feature = "ssr") {
        assert!(flattened.contains("__mires_ssr_StatCard"), "{flattened}");
        assert!(flattened.contains("ssr_html_from_str"), "{flattened}");
        assert!(flattened.contains("SsrHtml"), "{flattened}");
        assert!(
            !flattened.contains("ssr_html_element"),
            "direct-tail SSR companion should return SsrHtml directly without Element wrapper:\n{flattened}"
        );
    } else {
        assert!(!flattened.contains("__mires_ssr_StatCard"), "{flattened}");
        assert!(!flattened.contains("__mires_ssr_render"), "{flattened}");
        assert!(!flattened.contains("SsrHtml"), "{flattened}");
        assert!(
            !flattened.contains("register_component_with_ssr"),
            "{flattened}"
        );
        assert!(flattened.contains("register_component :: <"), "{flattened}");
    }

    // Exported prop components emit RawExportProps + c(0) anchor for linker SSA memoization.
    let exported_memo = expand_ok(
        "export",
        r#"pub fn StatCardExport(label: &'static str) -> Element {
            bump_counter("StatCardExport");
            rsx! { <span>{label}</span> }
        }"#,
    );
    assert!(
        exported_memo.contains("MemoCache :: new (0_u32)"),
        "{exported_memo}"
    );
    assert!(
        exported_memo.contains("RawExportProps < StatCardExportProps >"),
        "{exported_memo}"
    );
    assert!(
        exported_memo.contains("assert_props_object"),
        "{exported_memo}"
    );

    // SSR companion fuses static tags and rewrites `ctx.provider(...)` into `ssr_with_context`.
    let ctx_out = expand_ok(
        "export",
        r#"pub fn Checkout() -> Element {
            let (use_eur, set_use_eur) = use_state(|| false);
            let (form, _set_form) = use_state(|| 0_i32);
            let currency = if use_eur.get() { 92_i32 } else { 100_i32 };
            let ctx = currency_context();
            ctx.provider(
                currency,
                rsx! {
                    <div>
                        <h1>"Checkout"</h1>
                        <span>{form.get()}</span>
                        <button on_click={move |_| set_use_eur.update(|e| !*e)}>"Toggle"</button>
                    </div>
                },
            )
        }"#,
    );
    assert!(ctx_out.contains("MemoCache :: new (0_u32)"), "{ctx_out}");
    if cfg!(feature = "ssr") {
        assert!(ctx_out.contains("ssr_with_context"), "{ctx_out}");
        assert!(ctx_out.contains("register_component_with_ssr"), "{ctx_out}");
    } else {
        assert!(!ctx_out.contains("ssr_with_context"), "{ctx_out}");
        assert!(
            !ctx_out.contains("register_component_with_ssr"),
            "{ctx_out}"
        );
        assert!(!ctx_out.contains("__mires_ssr_"), "{ctx_out}");
        assert!(
            ctx_out.contains("register_component :: < () >"),
            "{ctx_out}"
        );
    }

    // `no_memo` opts out of flattening, SSA `c(0)`, and Direct-DOM islands.
    let opted_out = expand_ok(
        "no_memo",
        r#"fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
            rsx! { <div data-testid={test_id}><span>{label}</span><strong>{value}</strong></div> }
        }"#,
    );
    assert!(!opted_out.contains("MemoCache"), "{opted_out}");
    assert!(!opted_out.contains("set_fresh_element_key"), "{opted_out}");

    let exported_opted_out = expand_ok(
        "export, no_memo",
        r#"pub fn App() -> Element {
            let (n, set_n) = use_state(|| 0_i32);
            rsx! { <button on_click={move |_| set_n.set(1)}>{n.get()}</button> }
        }"#,
    );
    assert!(
        exported_opted_out.contains("js_export"),
        "{exported_opted_out}"
    );
    assert!(
        !exported_opted_out.contains("MemoCache"),
        "{exported_opted_out}"
    );
    assert!(
        !exported_opted_out.contains("dom_island_dispatch"),
        "{exported_opted_out}"
    );
    assert!(
        !exported_opted_out.contains("__mires_island_body_"),
        "{exported_opted_out}"
    );

    let exported_props_opted_out = expand_ok(
        "export, no_memo",
        r#"pub fn PlainProps(label: String) -> Element {
            rsx! { <span>{label}</span> }
        }"#,
    );
    assert!(
        exported_props_opted_out.contains("js_export"),
        "{exported_props_opted_out}"
    );
    assert!(
        !exported_props_opted_out.contains("MemoCache"),
        "{exported_props_opted_out}"
    );
    assert!(
        !exported_props_opted_out.contains("dom_island_dispatch"),
        "{exported_props_opted_out}"
    );
    assert!(
        !exported_props_opted_out.contains("__mires_island_body_"),
        "{exported_props_opted_out}"
    );

    assert!(
        expand_err("no_memo = true", "pub fn A() -> Element { todo!() }")
            .contains("takes no value")
    );
    assert!(
        expand_err("no_memo, no_memo", "pub fn A() -> Element { todo!() }")
            .contains("duplicate `no_memo`")
    );
}

#[test]
fn multi_arg_component_supports_typestate_required_and_optional_props_and_mut() {
    let out = expand_ok(
        "",
        "pub fn TodoRow(mut title: String, step: Option<i32>, done: bool, children: core::option::Option<ReactNode>) -> Element { todo!() }",
    );
    assert!(out.contains("pub struct __MiresProps_TodoRow"), "{out}");
    assert!(out.contains("pub struct __MiresMissing_TodoRow"), "{out}");
    assert!(
        out.contains("pub struct __MiresSet_TodoRow < __MiresT >"),
        "{out}"
    );
    // Two required params (`title`, `done`), two optional (`step`, `children`).
    assert!(
        out.contains("pub struct __MiresBuilder_TodoRow < __MiresReq0 , __MiresReq1 >"),
        "{out}"
    );
    assert!(
        out.contains("step : :: core :: option :: Option :: None"),
        "{out}"
    );
    assert!(
        out.contains("children : :: core :: option :: Option :: None"),
        "{out}"
    );
    assert!(out.contains("pub trait __MiresProp_TodoRow_title"), "{out}");
    assert!(out.contains("pub trait __MiresProp_TodoRow_done"), "{out}");
    assert!(
        out.contains("missing required prop `title` on component `<TodoRow />`"),
        "{out}"
    );
    assert!(
        out.contains("__MiresReq0 : __MiresProp_TodoRow_title"),
        "{out}"
    );
    assert!(out.contains("unpack_rust_props :: < __MiresP"), "{out}");
    assert!(
        out.contains(r#"__mires_raw , "TodoRow" ,"#),
        "non-rest component unpack must pass component display name for dev-mode check:\n{out}"
    );
    assert!(
        out.contains(":: core :: clone :: Clone :: clone (__mires_p)"),
        "{out}"
    );
    assert!(
        out.contains("TodoRow (__mires_owned . title , __mires_owned . step , __mires_owned . done , __mires_owned . children)"),
        "{out}"
    );
    assert!(out.contains("pack_rust_props (props)"), "{out}");
}

#[test]
fn all_optional_component_has_zero_builder_generics() {
    let out = expand_ok(
        "",
        "fn Badge(label: Option<String>, count: std::option::Option<i32>) -> Element { todo!() }",
    );
    assert!(out.contains("struct __MiresBuilder_Badge {"), "{out}");
    assert!(!out.contains("__MiresMissing_Badge"), "{out}");
    assert!(!out.contains("__MiresSet_Badge"), "{out}");
    assert!(out.contains("impl __MiresBuilder_Badge"), "{out}");
}

#[test]
fn prop_doc_comments_into_default_spread_ssr_and_hook_sig_expand_cleanly() {
    let out = expand_ok(
        "export",
        r#"pub fn ProfileCard(
            /// Visible card heading.
            #[prop(into)]
            title: String,
            /// Optional numeric badge.
            #[prop(default = 1_i32)]
            count: i32,
            #[prop(default)]
            highlighted: bool,
            #[prop(into)]
            subtitle: Option<String>,
        ) -> Element {
            let (clicks, _set_clicks) = use_state(|| count);
            rsx! {
                <section>
                    <input read_only />
                    <span>"Hello " "World"</span>
                    <span>"Clicks: " {clicks.get()}</span>
                </section>
            }
        }"#,
    );
    // Doc comments and #[prop(...)] stripped from inner fn signature, forwarded onto ProfileCardProps.
    assert!(
        out.contains("pub fn ProfileCard (title : String , count : i32 , highlighted : bool , subtitle : Option < String > ,)"),
        "{out}"
    );
    assert!(out.contains("Visible card heading"), "{out}");
    assert!(
        out.contains("pub count : :: core :: option :: Option < i32 >"),
        "{out}"
    );
    assert!(
        out.contains("pub highlighted : :: core :: option :: Option < bool >"),
        "{out}"
    );
    // #[prop(into)] on required & optional props, plus __mires_spread and From<ProfileCardProps>.
    assert!(
        out.contains("__mires_value : impl :: core :: convert :: Into < String >"),
        "{out}"
    );
    assert!(
        out.contains("IntoOptionalPropInto < String , __MiresM >"),
        "{out}"
    );
    assert!(out.contains("pub fn __mires_spread"), "{out}");
    assert!(
        out.contains(
            "impl :: core :: convert :: From < ProfileCardProps > for __MiresProps_ProfileCard"
        ),
        "{out}"
    );
    // SSR fixes: `readOnly` -> `readonly=""`, static adjacent text -> `<!-- -->`, dynamic text -> `ssr_join_child`.
    if cfg!(feature = "ssr") {
        assert!(out.contains("readonly=\\\"\\\""), "{out}");
        assert!(out.contains("Hello <!-- -->World"), "{out}");
        assert!(out.contains("ssr_join_child"), "{out}");
    } else {
        assert!(!out.contains("__mires_ssr_"), "{out}");
        assert!(!out.contains("ssr_join_child"), "{out}");
        assert!(!out.contains("register_component_with_ssr"), "{out}");
    }
    // Hook signature registered for both internal & exported Fast Refresh.
    assert!(out.contains("register_component_sig"), "{out}");
    assert!(out.contains("mark_hook_sig"), "{out}");
    assert!(out.contains("__mires_hook_sig:ProfileCard:h:"), "{out}");

    // Invalid #[prop(...)] forms error clearly.
    assert!(
        expand_err("", "fn A(#[prop()] x: i32) -> Element { todo!() }")
            .contains("requires at least one argument")
    );
    assert!(
        expand_err("", "fn A(#[prop(unknown)] x: i32) -> Element { todo!() }")
            .contains("unknown `#[prop(...)]` argument")
    );
}

#[test]
fn export_variants_emit_js_export_with_name_default_chunk_and_role() {
    let named = expand_ok("export", "pub fn App() -> Element { todo!() }");
    assert!(
        named
            .contains(r#"js_export (name = "App" , crate = :: mires_react :: __private :: mires)"#),
        "{named}"
    );
    assert!(
        named.contains(r#"concat ! (:: core :: module_path ! () , "::App")"#),
        "{named}"
    );

    let renamed = expand_ok(
        r#"export = "CustomApp", chunk = "app""#,
        "pub fn App(title: String, on_click: Option<Callback<String>>) -> Element { todo!() }",
    );
    assert!(
        renamed.contains(
            r#"js_export (name = "CustomApp" , chunk = "app" , crate = :: mires_react :: __private :: mires)"#
        ),
        "{renamed}"
    );
    assert!(renamed.contains("pub struct CustomAppProps"), "{renamed}");
    assert!(renamed.contains(r#"rename_all = "camelCase""#), "{renamed}");
    assert!(
        renamed.contains("pub on_click : :: core :: option :: Option < Callback < String > >"),
        "{renamed}"
    );
    assert!(
        renamed.contains("ExportDecodeProbe :: < Callback < String > > :: NEW . decode_opt"),
        "{renamed}"
    );
    assert!(renamed.contains("pub fn __mires_export_App"), "{renamed}");
    assert!(renamed.contains(r#""CustomApp""#), "{renamed}");
    assert!(
        renamed.contains(r#"concat ! (:: core :: module_path ! () , "::CustomApp")"#),
        "{renamed}"
    );

    let flat_default = expand_ok(
        r#"export_default, rename_props = "snake_case""#,
        "pub fn Widget(initial_count: u32, on_close: Callback<()>) -> Element { todo!() }",
    );
    assert!(
        flat_default.contains(
            r#"js_export (default , name = "Widget" , crate = :: mires_react :: __private :: mires)"#
        ),
        "{flat_default}"
    );
    assert!(
        flat_default.contains("pub struct WidgetProps"),
        "{flat_default}"
    );
    assert!(
        !flat_default.contains(r#"rename_all = "camelCase""#),
        "{flat_default}"
    );
    assert!(
        flat_default.contains("pub on_close : Callback < () >"),
        "{flat_default}"
    );
    assert!(
        flat_default.contains("ExportDecodeProbe :: < Callback < () > > :: NEW . decode_req"),
        "{flat_default}"
    );

    let all_opt = expand_ok(
        "export",
        "pub fn Badge(label: Option<String>) -> Element { todo!() }",
    );
    assert!(
        all_opt.contains("props : :: core :: option :: Option < BadgeProps >"),
        "{all_opt}"
    );

    let def = expand_ok("export_default", "pub fn Root() -> Element { todo!() }");
    assert!(
        def.contains(r#"js_export (default , crate = :: mires_react :: __private :: mires)"#),
        "{def}"
    );

    let def_chunk = expand_ok(
        r#"export_default, chunk = "entry""#,
        "pub fn Root() -> Element { todo!() }",
    );
    assert!(
        def_chunk.contains(
            r#"js_export (default , chunk = "entry" , crate = :: mires_react :: __private :: mires)"#
        ),
        "{def_chunk}"
    );
}

#[test]
fn option_detection_and_raw_ident_and_cfg_forwarding() {
    let out = expand_ok(
        "",
        r#"#[cfg(feature = "ui")]
        pub fn Input(
            r#type: String,
            custom: my_mod::Option<i32>,
            opt_a: ::core::option::Option<u8>,
            opt_b: ::std::option::Option<u16>,
        ) -> Element { todo!() }"#,
    );
    // `r#type` and `my_mod::Option<i32>` are required (2 generic slots); `opt_a` & `opt_b` are optional.
    assert!(
        out.contains("pub struct __MiresBuilder_Input < __MiresReq0 , __MiresReq1 >"),
        "{out}"
    );
    assert!(out.contains("pub fn r#type"), "{out}");
    assert!(
        out.contains("opt_a : :: core :: option :: Option :: None"),
        "{out}"
    );
    assert!(
        out.contains("opt_b : :: core :: option :: Option :: None"),
        "{out}"
    );
    // `#[cfg(feature = "ui")]` is forwarded to companion items.
    assert!(
        out.matches(r#"# [cfg (feature = "ui")]"#).count() >= 5,
        "expected #[cfg] forwarded onto generated support items:\n{out}"
    );
}

#[test]
fn component_rejects_invalid_signatures_and_attributes() {
    assert!(expand_err("", "async fn A() -> Element { todo!() }").contains("async fn"));
    assert!(expand_err("", "const fn A() -> Element { todo!() }").contains("const fn"));
    assert!(expand_err("", "unsafe fn A() -> Element { todo!() }").contains("unsafe fn"));
    assert!(expand_err("", r#"extern "C" fn A() -> Element { todo!() }"#).contains("`extern`"));
    assert!(expand_err("", "fn A(&self) -> Element { todo!() }").contains("`self` receiver"));
    assert!(
        expand_err("", "fn A((a, b): (i32, i32)) -> Element { todo!() }")
            .contains("simple identifiers")
    );
    assert!(
        expand_err("", "fn A(ref x: i32) -> Element { todo!() }").contains("simple identifiers")
    );
    assert!(
        expand_err("export", "pub fn A<T>(x: T) -> Element { todo!() }")
            .contains("does not support generic parameters")
    );
    assert!(
        expand_err("", "fn A<'a>(x: &'a str) -> Element { todo!() }")
            .contains("does not support lifetime parameters")
    );
    assert!(
        expand_err("", "fn A(key: String) -> Element { todo!() }").contains("`key` is reserved")
    );
    assert!(expand_err("", "fn A(build: String) -> Element { todo!() }")
        .contains("`build` is reserved"));
    assert!(expand_err(
        r#"rename_props = "camelCase""#,
        "pub fn A() -> Element { todo!() }"
    )
    .contains("requires `export` or `export_default`"));
    assert!(expand_err(
        r#"export, rename_props = "bogus""#,
        "pub fn A() -> Element { todo!() }"
    )
    .contains("unknown `rename_props` value"));
    assert!(expand_err(
        r#"export, rename_props = "camelCase", rename_props = "none""#,
        "pub fn A() -> Element { todo!() }"
    )
    .contains("duplicate `rename_props`"));
    assert!(
        expand_err("export, export", "pub fn A() -> Element { todo!() }")
            .contains("duplicate `export`")
    );
    assert!(expand_err(
        "export_default, export_default",
        "pub fn A() -> Element { todo!() }"
    )
    .contains("duplicate `export_default`"));
    assert!(expand_err(
        "export, export_default",
        "pub fn A() -> Element { todo!() }"
    )
    .contains("cannot combine `export` and `export_default`"));
    assert!(
        expand_err(r#"export = """#, "pub fn A() -> Element { todo!() }")
            .contains("must not be empty")
    );
    assert!(
        expand_err(r#"chunk = "x""#, "pub fn A() -> Element { todo!() }")
            .contains("requires `export` or `export_default`")
    );
    assert!(
        expand_err(r#"export, chunk = """#, "pub fn A() -> Element { todo!() }")
            .contains("must not be empty")
    );
    assert!(expand_err(
        r#"export_default = "X""#,
        "pub fn A() -> Element { todo!() }"
    )
    .contains("takes no value"));
    assert!(
        expand_err("unknown_flag", "pub fn A() -> Element { todo!() }")
            .contains("unknown `#[component]` argument")
    );
}

#[test]
fn typestate_builder_pattern_and_namespace_coexistence_compile_and_run() {
    // Directly compile and exercise the exact struct/fn coexistence and builder typestate
    // pattern emitted by `#[component]`, including optional prop omission, `T`, `Some(T)`,
    // and `None`.
    #[expect(
        non_snake_case,
        reason = "verifies PascalCase component function coexists with marker struct"
    )]
    fn Sample(title: String, count: Option<i32>) -> (String, Option<i32>) {
        (title, count)
    }

    struct Sample {}
    struct Missing {}
    struct Set<T>(T);
    struct Props {
        title: String,
        count: Option<i32>,
    }
    struct Builder<R0> {
        title: R0,
        count: Option<i32>,
    }
    impl Builder<Missing> {
        fn title(self, v: String) -> Builder<Set<String>> {
            Builder {
                title: Set(v),
                count: self.count,
            }
        }
    }
    impl<R0> Builder<R0> {
        fn count<V: Into<Option<i32>>>(mut self, v: V) -> Self {
            self.count = v.into();
            self
        }
    }
    impl Builder<Set<String>> {
        fn build(self) -> Props {
            Props {
                title: self.title.0,
                count: self.count,
            }
        }
    }
    impl Sample {
        fn builder() -> Builder<Missing> {
            Builder {
                title: Missing {},
                count: None,
            }
        }
    }

    // Omitted optional prop defaults to None; string literal uses Into::into.
    let p0 = Sample::builder().title(Into::into("hi")).build();
    assert_eq!(Sample(p0.title, p0.count), (String::from("hi"), None));

    // Direct T, Some(T), and None all work cleanly with Into<Option<i32>>.
    let p1 = Sample::builder().title(Into::into("a")).count(5).build();
    assert_eq!(Sample(p1.title, p1.count), (String::from("a"), Some(5)));

    let p2 = Sample::builder()
        .count(Some(7))
        .title(Into::into("b"))
        .build();
    assert_eq!(Sample(p2.title, p2.count), (String::from("b"), Some(7)));

    let p3 = Sample::builder().count(None).title(Into::into("c")).build();
    assert_eq!(Sample(p3.title, p3.count), (String::from("c"), None));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies default, island, render=auto, render=react, and error cases together"
)]
fn linker_driven_ssa_memo_and_dom_island_dispatch() {
    // Default `#[component(export)]` uses lean React VDOM + SSA auto-memoization unless
    // the `direct-dom` feature is enabled.
    let export_zero_default = expand_ok(
        "export",
        r#"pub fn App() -> Element {
            let (count, _set_count) = use_state(|| 0i32);
            rsx! { <div>{count.get()}</div> }
        }"#,
    );
    assert!(
        export_zero_default.contains("MemoCache :: new (0_u32)"),
        "0-param export must emit c(0) anchor:\n{export_zero_default}"
    );
    if cfg!(feature = "direct-dom") {
        assert!(
            export_zero_default.contains("fn __mires_island_body_App")
                && export_zero_default.contains("dom_island_dispatch")
                && export_zero_default.contains("0u32"),
            "0-param export with direct-dom feature must emit island dispatch mode 0:\n{export_zero_default}"
        );
    } else {
        assert!(
            !export_zero_default.contains("dom_island_dispatch")
                && !export_zero_default.contains("__mires_island_body_App"),
            "default 0-param export must stay lean React VDOM without dom_island_dispatch:\n{export_zero_default}"
        );
    }

    // Explicit `island`, `render = "island"`, and `render = "auto"` opt into Direct-DOM island dispatch.
    for opt_in_attr in [
        "export, island",
        r#"export, render = "island""#,
        r#"export, render = "auto""#,
    ] {
        let export_zero = expand_ok(
            opt_in_attr,
            r#"pub fn App() -> Element {
                let (count, _set_count) = use_state(|| 0i32);
                rsx! { <div>{count.get()}</div> }
            }"#,
        );
        assert!(
            export_zero.contains("MemoCache :: new (0_u32)"),
            "{opt_in_attr} must emit c(0) anchor:\n{export_zero}"
        );
        assert!(
            export_zero.contains("fn __mires_island_body_App")
                && export_zero.contains("dom_island_dispatch")
                && export_zero.contains("0u32"),
            "{opt_in_attr} must emit linker island body fn & mode 0u32:\n{export_zero}"
        );
        assert!(
            !export_zero.contains("dom_island_available")
                && !export_zero.contains("MIRES_REACT_NO_DOM_ISLAND")
                && !export_zero.contains("__mires_dom_")
                && !export_zero.contains("memo_eq_probe"),
            "{opt_in_attr} must not emit retired syntactic memo or macro dom_island code:\n{export_zero}"
        );
    }

    // Default props export stays lean without `dom_island_dispatch` when `direct-dom` is off.
    let export_props_default = expand_ok(
        "export",
        r#"pub fn ParentDefault(items: Vec<i32>, selected: u32) -> Element {
            rsx! { <div>{selected}</div> }
        }"#,
    );
    assert!(
        export_props_default.contains("MemoCache :: new (0_u32)"),
        "default props export must keep SSA MemoCache anchor:\n{export_props_default}"
    );
    if !cfg!(feature = "direct-dom") {
        assert!(
            !export_props_default.contains("dom_island_dispatch")
                && !export_props_default.contains("__mires_island_body_ParentDefault"),
            "default props export must not force dom_island_dispatch:\n{export_props_default}"
        );
    }

    // Opt-in `island` props export emits both debug direct wrapper and release island dispatch.
    let export_props = expand_ok(
        "export, island",
        r#"pub fn Parent(items: Vec<i32>, selected: u32) -> Element {
            rsx! { <div>{selected}</div> }
        }"#,
    );
    let wrapper_start = export_props
        .find("fn __mires_export_Parent")
        .expect("emits export wrapper");
    let island_body_start = export_props
        .find("fn __mires_island_body_Parent")
        .expect("emits linker island body fn");
    let wrapper_slice = &export_props[wrapper_start..island_body_start];
    let prop_get_pos = wrapper_slice
        .rfind("js_prop_get")
        .expect("extracts raw JS props in debug export wrapper");
    let c0_pos = wrapper_slice
        .find("MemoCache :: new (0_u32)")
        .expect("emits c(0) anchor in debug export wrapper");
    let decode_pos = wrapper_slice
        .find("export_decode_prop")
        .expect("decodes props inside debug export wrapper");
    assert!(
        prop_get_pos < c0_pos && c0_pos < decode_pos,
        "c(0) must sit between raw js_prop_get and export_decode_prop:\n{wrapper_slice}"
    );
    assert!(
        wrapper_slice.contains("dom_island_dispatch"),
        "release props island export wrapper must call dom_island_dispatch:\n{wrapper_slice}"
    );
    let island_body_slice = &export_props[island_body_start..];
    let body_prop_get = island_body_slice
        .rfind("js_prop_get")
        .expect("extracts raw JS props inside island body");
    let body_c0 = island_body_slice
        .find("MemoCache :: new (0_u32)")
        .expect("emits c(0) anchor inside island body");
    let body_decode = island_body_slice
        .find("export_decode_prop")
        .expect("decodes props inside island body");
    assert!(
        body_prop_get < body_c0 && body_c0 < body_decode,
        "island body c(0) must sit between raw js_prop_get and export_decode_prop:\n{island_body_slice}"
    );
    assert!(
        !export_props.contains("dom_island_available") && !export_props.contains("__mires_dom_"),
        "props export must not emit retired macro dom_island code:\n{export_props}"
    );

    let all_opt_export = expand_ok(
        "export, island",
        r#"pub fn OptPanel(title: Option<String>) -> Element {
            rsx! { <section>{title.unwrap_or_default()}</section> }
        }"#,
    );
    let opt_body_start = all_opt_export
        .find("fn __mires_island_body_OptPanel")
        .expect("emits linker island body for all-optional island export");
    assert!(
        all_opt_export[opt_body_start..]
            .contains("let __mires_has_props = ! __mires_raw_props . is_undefined () ;"),
        "all-optional island body must guard js_prop_get on is_undefined:\n{}",
        &all_opt_export[opt_body_start..]
    );

    let flat_row = expand_ok(
        "",
        r#"fn Row(label: String) -> Element {
            rsx! { <li>{label}</li> }
        }"#,
    );
    let fn_end = if cfg!(feature = "ssr") {
        flat_row
            .find("fn __mires_ssr_Row")
            .expect("support tokens follow fn Row")
    } else {
        flat_row
            .find("struct __MiresMissing_Row")
            .expect("support tokens follow fn Row")
    };
    assert!(
        !flat_row[..fn_end].contains("MemoCache :: new"),
        "flattened stateless component fn must not emit c(0):\n{flat_row}"
    );
    assert!(
        flat_row[fn_end..].contains("MemoCache :: new (0_u32)"),
        "flattened component standalone __mires_component closure must emit c(0):\n{flat_row}"
    );
    assert!(
        !flat_row.contains("dom_island_dispatch"),
        "internal component must not emit export dom_island_dispatch:\n{flat_row}"
    );

    let stateful_internal = expand_ok(
        "",
        r#"fn Counter() -> Element {
            let (n, _set_n) = use_state(|| 0i32);
            rsx! { <span>{n.get()}</span> }
        }"#,
    );
    let counter_end = if cfg!(feature = "ssr") {
        stateful_internal
            .find("fn __mires_ssr_Counter")
            .expect("support tokens follow fn Counter")
    } else {
        stateful_internal
            .find("struct __MiresBuilder_Counter")
            .expect("support tokens follow fn Counter")
    };
    assert!(
        stateful_internal[..counter_end].contains("MemoCache :: new (0_u32)"),
        "stateful internal component fn must emit c(0):\n{stateful_internal}"
    );
    assert!(
        !stateful_internal.contains("dom_island_dispatch"),
        "internal component must not emit export dom_island_dispatch:\n{stateful_internal}"
    );

    let no_memo = expand_ok(
        "export, no_memo",
        r#"pub fn Plain() -> Element {
            rsx! { <div /> }
        }"#,
    );
    assert!(
        !no_memo.contains("MemoCache :: new")
            && !no_memo.contains("dom_island_dispatch")
            && !no_memo.contains("__mires_island_body_"),
        "no_memo component must skip c(0) and dom_island_dispatch:\n{no_memo}"
    );

    let exported_react = expand_ok(
        "export, render = \"react\"",
        r#"pub fn ReactOnlyCard(label: String) -> Element {
            rsx! { <section><span>{label}</span></section> }
        }"#,
    );
    assert!(
        exported_react.contains("MemoCache :: new (0_u32)"),
        "render=\"react\" export must preserve SSA MemoCache anchor:\n{exported_react}"
    );
    if cfg!(feature = "direct-dom") {
        assert!(
            exported_react.contains("dom_island_dispatch") && exported_react.contains("5u32"),
            "render=\"react\" export under direct-dom must pass dispatch mode 5u32:\n{exported_react}"
        );
    } else {
        assert!(
            !exported_react.contains("dom_island_dispatch"),
            "render=\"react\" export without direct-dom must avoid dom_island_dispatch:\n{exported_react}"
        );
    }

    let zero_param_react = expand_ok(
        "export, render = \"react\"",
        r#"pub fn StaticReactBadge() -> Element {
            rsx! { <span>"ok"</span> }
        }"#,
    );
    assert!(
        zero_param_react.contains("MemoCache :: new (0_u32)"),
        "zero-param render=\"react\" export must preserve SSA MemoCache anchor:\n{zero_param_react}"
    );
    if cfg!(feature = "direct-dom") {
        assert!(
            zero_param_react.contains("5u32"),
            "zero-param render=\"react\" export under direct-dom must emit mode 5u32:\n{zero_param_react}"
        );
    } else {
        assert!(
            !zero_param_react.contains("dom_island_dispatch"),
            "zero-param render=\"react\" export without direct-dom must avoid dom_island_dispatch:\n{zero_param_react}"
        );
    }

    let internal_react = expand_ok(
        "render = \"react\"",
        r#"fn InnerReactRow(id: i32) -> Element {
            rsx! { <li>{id}</li> }
        }"#,
    );
    assert!(
        internal_react.contains("register_component_react")
            && internal_react.contains("MemoCache :: new (0_u32)"),
        "internal render=\"react\" component must disable flattening, keep c(0), and use register_component_react:\n{internal_react}"
    );

    assert!(
        expand_component(
            quote! { export, render = "invalid" },
            quote! { pub fn Bad() -> Element { rsx! { <div /> } } }
        )
        .is_err(),
        "invalid render mode must be rejected"
    );
    assert!(
        expand_component(
            quote! { render = "react", render = "auto" },
            quote! { fn Dup() -> Element { rsx! { <div /> } } }
        )
        .is_err(),
        "duplicate render attribute must be rejected"
    );
    assert!(
        expand_component(
            quote! { export, island, render = "react" },
            quote! { pub fn Conflict() -> Element { rsx! { <div /> } } }
        )
        .is_err(),
        "conflicting island and render attribute must be rejected"
    );
    assert!(
        expand_component(
            quote! { export, island = true },
            quote! { pub fn BadIsland() -> Element { rsx! { <div /> } } }
        )
        .is_err(),
        "island with value must be rejected"
    );
}

#[test]
fn generic_internal_component_supports_type_const_and_where_clauses() {
    let out = expand_ok(
        "",
        r#"pub fn List<T, const N: usize>(
            items: Vec<T>,
            render_item: Callback<T>,
        ) -> Element
        where
            T: Clone + 'static,
        {
            let _ = (items, render_item, N);
            rsx! { <ul>"items: {N}"</ul> }
        }"#,
    );
    assert!(
        out.contains("pub struct __MiresProps_List < T , const N : usize >"),
        "{out}"
    );
    assert!(
        out.contains(
            "pub struct __MiresBuilder_List < T , __MiresReq0 , __MiresReq1 , const N : usize >"
        ),
        "{out}"
    );
    assert!(
        out.contains("pub fn __mires_props_builder < T , const N : usize > ()"),
        "{out}"
    );
    assert!(out.contains("T : Clone + 'static"), "{out}");
}

#[test]
fn exported_component_prop_validation_includes_component_and_js_prop_context() {
    let out = expand_ok(
        r#"export = "GreetingCard""#,
        r#"pub fn Card(user_name: String, #[prop(default = 1_u32)] retry_count: u32, subtitle: Option<String>) -> Element {
            let _ = (retry_count, subtitle);
            rsx! { <h1>{user_name}</h1> }
        }"#,
    );
    assert!(
        out.contains(r#"assert_props_object_named (__mires_raw_props , "GreetingCard" ,)"#),
        "must pass component display name to assert_props_object_named:\n{out}"
    );
    assert!(
        out.contains(
            r#"String ; :: mires_react :: __private :: export_decode_prop_named ; __mires_raw_user_name , "GreetingCard" , "userName" ,"#
        ),
        "must pass component and camelCase JS prop name to export_decode_prop_named:\n{out}"
    );
    assert!(
        out.contains(
            r#":: core :: option :: Option < u32 > ; :: mires_react :: __private :: export_decode_prop_named ; __mires_raw_retry_count , "GreetingCard" , "retryCount" ,"#
        ),
        "default prop decode must carry component and camelCase JS prop name:\n{out}"
    );
    assert!(
        out.contains(
            r#"Option < String > ; :: mires_react :: __private :: export_decode_prop_named ; __mires_raw_subtitle , "GreetingCard" , "subtitle" ,"#
        ),
        "optional prop decode must carry component and camelCase JS prop name:\n{out}"
    );

    let snake = expand_ok(
        r#"export, rename_props = "none""#,
        r#"pub fn ProfileCard(user_name: Option<String>) -> Element {
            rsx! { <span>{user_name.unwrap_or_default()}</span> }
        }"#,
    );
    assert!(
        snake.contains(r#"assert_props_object_named (__mires_v , "ProfileCard" ,)"#),
        "all-optional export must pass component name to assert_props_object_named:\n{snake}"
    );
    assert!(
        snake.contains(
            r#"Option < String > ; :: mires_react :: __private :: export_decode_prop_named ; __mires_raw_user_name , "ProfileCard" , "user_name" ,"#
        ),
        "rename_props = none must preserve snake_case prop name in error context:\n{snake}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers internal, exported, rest-only, and default-prop rest component expansions"
)]
fn rest_props_internal_and_exported_components_expand_cleanly() {
    // Internal component with HTML button mixin + declared prop collision (`disabled`).
    let internal = expand_ok(
        "",
        r#"pub fn ActionButton(
            label: String,
            disabled: Option<bool>,
            /// Extra pass-through button props.
            #[props(html = "button")]
            rest: RestProps,
        ) -> Element {
            rsx! { <button disabled={disabled} {...rest}>{label}</button> }
        }"#,
    );
    // Parameter attribute stripped from inner fn signature; only `label` is a required slot.
    assert!(
        internal.contains("pub fn ActionButton (label : String , disabled : Option < bool > , rest : RestProps ,)")
            && internal.contains("pub struct __MiresBuilder_ActionButton < __MiresReq0 >")
            && internal.contains("pub trait __MiresSpread_ActionButton"),
        "{internal}"
    );
    assert!(
        internal.contains("pub fn __mires_attr")
            && internal.contains("pub fn aria_label")
            && internal.contains("pub fn on_click")
            && internal.contains("pub fn class")
            && internal.contains("pub fn rest")
            && internal.matches("pub fn disabled").count() == 4
            && !internal.contains("__mires_lit_disabled")
            && !internal.contains("__mires_lit_label"),
        "rest-prop button builder must expose mixins and 4 `disabled` views without __mires_lit_*:\n{internal}"
    );
    assert!(
        internal.contains("match props . 1")
            && internal.contains("pack_rust_props (props . 0)")
            && internal.contains("jsx_component_unkeyed")
            && internal.contains("jsx_component_keyed")
            && internal.contains("pack_rust_props_with_rest_some (props . 0 , __mires_rest ,)"),
        "rest-prop component must branch None -> pack_rust_props + jsx_component_* and Some -> pack_rust_props_with_rest_some + jsx_component_with_ref_*:\n{internal}"
    );
    assert!(
        internal.contains("jsx_component_with_ref_unkeyed")
            && internal.contains("jsx_component_with_ref_keyed"),
        "rest-prop component Some branch must use ref-preserving jsx_component_with_ref_* helpers:\n{internal}"
    );
    assert!(
        internal.contains(r#"extract_rest_props (__mires_raw , & ["__p"])"#),
        "rest-prop component must extract hoisted rest props from __mires_raw:\n{internal}"
    );
    assert!(
        internal.contains("unpack_rust_props_declared :: < __MiresP"),
        "declared + rest component must unpack declared props via unpack_rust_props_declared:\n{internal}"
    );
    assert!(
        !internal.contains("set_fresh_element_key") && !internal.contains("clone_element_with_key"),
        "rest-prop components must disable can_flatten:\n{internal}"
    );
    assert!(
        internal.contains("props_assign_obj_val"),
        "RestProps/JsObject spreads must use by-value guard-free props_assign_obj_val:\n{internal}"
    );
    assert!(
        internal.contains("props_set_rest"),
        "__mires_attr must use by-value props_set_rest:\n{internal}"
    );
    assert!(
        !internal.contains("register_component_with_ssr"),
        "rest-prop components must skip root SSR registration:\n{internal}"
    );

    // Exported component with declared props + `#[props(html = "button")]`.
    let exported = expand_ok(
        "export",
        r#"pub fn PrimaryBtn(
            variant: String,
            on_click: Option<Callback<MouseEvent>>,
            #[props(html = "button")]
            rest: RestProps,
        ) -> Element {
            rsx! { <button class={variant} on_click={on_click} {...rest} /> }
        }"#,
    );
    let props_struct_start = exported
        .find("pub struct PrimaryBtnProps")
        .expect("emits PrimaryBtnProps");
    let props_struct_end = exported[props_struct_start..]
        .find('}')
        .expect("closes PrimaryBtnProps");
    let props_struct_def = &exported[props_struct_start..props_struct_start + props_struct_end];
    assert!(
        props_struct_def.contains("pub variant : String"),
        "{props_struct_def}"
    );
    assert!(
        props_struct_def.contains("pub on_click"),
        "{props_struct_def}"
    );
    assert!(
        !props_struct_def.contains("rest"),
        "rest param must not appear as a named field on PrimaryBtnProps:\n{props_struct_def}"
    );
    assert!(
        exported.contains("RawExportPropsWithExt < PrimaryBtnProps , :: mires_react :: __private :: RestButtonAttrs , >"),
        "{exported}"
    );
    assert!(
        exported
            .contains(r#"extract_rest_props (__mires_raw_props , & ["variant" , "onClick"] ,)"#),
        "{exported}"
    );
    let extract_pos = exported
        .find("extract_rest_props")
        .expect("extracts rest props");
    let c0_pos = exported
        .rfind("MemoCache :: new (0_u32)")
        .expect("emits MemoCache anchor in export wrapper");
    assert!(
        extract_pos < c0_pos,
        "extract_rest_props must run before MemoCache::new(0_u32):\n{exported}"
    );
    assert!(
        exported.contains("for PrimaryBtnProps"),
        "exported rest component must implement spread trait for PrimaryBtnProps:\n{exported}"
    );

    // Exported all-optional component with untyped `#[prop(rest)]`.
    let all_opt = expand_ok(
        "export",
        r#"pub fn Tag(
            label: Option<String>,
            #[prop(rest)]
            attrs: RestProps,
        ) -> Element {
            rsx! { <span {...attrs}>{label}</span> }
        }"#,
    );
    assert!(
        all_opt.contains("props : :: core :: option :: Option < :: mires_react :: __private :: RawExportPropsWithExt < TagProps , :: mires_react :: __private :: RestAnyAttrs , > >"),
        "{all_opt}"
    );
    assert!(
        all_opt.contains("if __mires_has_props { :: mires_react :: __private :: extract_rest_props (__mires_raw_props , & [\"label\"] ,) } else { :: mires_react :: __private :: empty_rest_props () }"),
        "all-optional exported component must use stable empty_rest_props() when props is None:\n{all_opt}"
    );

    // Exported rest-only component (zero declared props) omits public Rust `pub struct NativeBtnProps`
    // while emitting a private `#[cfg(mires)]` carrier inside `const _: () = { ... }` so `.d.mts`
    // exports `export type NativeBtnProps = ...` via `RawExportPropsWithExt`.
    let rest_only = expand_ok(
        "export",
        r#"pub fn NativeBtn(#[props(html = "button")] rest: RestProps) -> Element {
            rsx! { <button {...rest} /> }
        }"#,
    );
    assert!(
        !rest_only.contains("pub struct NativeBtnProps"),
        "rest-only exported component must not emit a public Rust NativeBtnProps struct:\n{rest_only}"
    );
    assert!(
        rest_only.contains("struct NativeBtnProps { }"),
        "rest-only exported component must emit private TS alias carrier struct NativeBtnProps:\n{rest_only}"
    );
    assert!(
        rest_only.contains("props : :: core :: option :: Option < :: mires_react :: __private :: RawExportPropsWithExt < NativeBtnProps , :: mires_react :: __private :: RestButtonAttrs , > >"),
        "{rest_only}"
    );
    assert!(
        rest_only.contains("extract_rest_props (__mires_raw_props , & [] ,)"),
        "{rest_only}"
    );
    assert!(
        rest_only.contains(
            "props : :: core :: option :: Option < :: mires_react :: __private :: RestProps >"
        ),
        "{rest_only}"
    );

    // Rest-only component with custom export name (`export = "CustomSvgIcon"`) and `#[props(svg)]`
    // names its private TS alias carrier `CustomSvgIconProps`.
    let rest_only_renamed_svg = expand_ok(
        r#"export = "CustomSvgIcon""#,
        r#"pub fn RawSvg(#[props(svg)] rest: RestProps) -> Element {
            rsx! { <svg {...rest} /> }
        }"#,
    );
    assert!(
        !rest_only_renamed_svg.contains("pub struct CustomSvgIconProps"),
        "{rest_only_renamed_svg}"
    );
    assert!(
        rest_only_renamed_svg.contains("struct CustomSvgIconProps { }"),
        "{rest_only_renamed_svg}"
    );
    assert!(
        rest_only_renamed_svg.contains(
            "RawExportPropsWithExt < CustomSvgIconProps , :: mires_react :: __private :: RestSvgAttrs , >"
        ),
        "{rest_only_renamed_svg}"
    );

    // Rest-only component with untyped `#[prop(rest)]` emits `RestAnyAttrs` carrier.
    let rest_only_any = expand_ok(
        "export",
        r#"pub fn AnyBox(#[prop(rest)] rest: RestProps) -> Element {
            rsx! { <div {...rest} /> }
        }"#,
    );
    assert!(
        rest_only_any.contains("struct AnyBoxProps { }")
            && rest_only_any.contains(
                "RawExportPropsWithExt < AnyBoxProps , :: mires_react :: __private :: RestAnyAttrs , >"
            ),
        "{rest_only_any}"
    );

    // Rest parameter placed before declared params + `no_memo` + `#[prop(rest, svg)]`.
    let rest_first_svg = expand_ok(
        "export, no_memo",
        r#"pub fn Icon(
            #[prop(rest, svg)]
            mut rest: RestProps,
            size: u32,
        ) -> Element {
            let _ = &mut rest;
            rsx! { <svg width={size} {...rest} /> }
        }"#,
    );
    assert!(
        rest_first_svg.contains(
            "RawExportPropsWithExt < IconProps , :: mires_react :: __private :: RestSvgAttrs , >"
        ),
        "{rest_first_svg}"
    );
    assert!(
        rest_first_svg.contains("Icon (__mires_raw_rest ,"),
        "uncached export forward must preserve rest parameter position:\n{rest_first_svg}"
    );

    // Exported `island` component with `#[props(html = "input")]`.
    let island_input = expand_ok(
        "export, island",
        r#"pub fn Field(
            name: String,
            #[props(html = "input")]
            rest: RestProps,
        ) -> Element {
            rsx! { <input name={name} {...rest} /> }
        }"#,
    );
    assert!(island_input.contains("RestInputAttrs"), "{island_input}");
    let island_start = island_input
        .find("fn __mires_island_body_Field")
        .expect("emits island body");
    assert!(
        island_input[island_start..].contains("extract_rest_props"),
        "island body must extract rest props:\n{}",
        &island_input[island_start..]
    );

    // Generic internal component with type + const generics + `#[props(html)]`.
    let generic_rest = expand_ok(
        "",
        r#"pub fn GenericCard<T: Clone + 'static, const N: usize>(
            item: T,
            #[props(html)]
            rest: RestProps,
        ) -> Element {
            let _ = (item, N);
            rsx! { <div {...rest} /> }
        }"#,
    );
    assert!(
        generic_rest.contains(
            "impl < '__mires_lt , T , __MiresReq0 , const N : usize > __MiresSpread_GenericCard"
        ),
        "{generic_rest}"
    );
}

#[test]
fn rest_props_rejects_invalid_attribute_combinations() {
    assert!(expand_err(
        "",
        "fn A(#[prop(rest)] a: RestProps, #[props(html)] b: RestProps) -> Element { todo!() }"
    )
    .contains("only one rest props parameter"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest, into)] a: RestProps) -> Element { todo!() }"
    )
    .contains("cannot combine rest props"));
    assert!(expand_err(
        "",
        "fn A(#[props(html)] #[prop(into)] a: RestProps) -> Element { todo!() }"
    )
    .contains("cannot combine rest props"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest, default)] a: RestProps) -> Element { todo!() }"
    )
    .contains("cannot combine rest props"));
    assert!(expand_err(
        "",
        "fn A(#[props(html)] #[prop(default)] a: RestProps) -> Element { todo!() }"
    )
    .contains("cannot combine rest props"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest)] a: Option<RestProps>) -> Element { todo!() }"
    )
    .contains("not `Option<...>`"));
    assert!(expand_err(
        "",
        r#"fn A(#[prop(rest = "button")] a: RestProps) -> Element { todo!() }"#
    )
    .contains("takes no value"));
    assert!(expand_err(
        "",
        r#"fn A(#[prop(html = "button")] a: RestProps) -> Element { todo!() }"#
    )
    .contains("requires `rest`"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest, rest)] a: RestProps) -> Element { todo!() }"
    )
    .contains("duplicate `rest`"));
    assert!(
        expand_err("", "fn A(#[props()] a: RestProps) -> Element { todo!() }")
            .contains("requires a mixin")
    );
    assert!(expand_err(
        "",
        "fn A(#[props(html, svg)] a: RestProps) -> Element { todo!() }"
    )
    .contains("accepts only one mixin"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest)] #[props(html)] a: RestProps) -> Element { todo!() }"
    )
    .contains("duplicate rest props attribute"));
    assert!(expand_err(
        "",
        "fn A(#[prop(rest, html, svg)] a: RestProps) -> Element { todo!() }"
    )
    .contains("duplicate HTML/SVG mixin"));
}

#[test]
fn ssr_provider_dispatch_preserves_fast_path_and_handles_refs_turbofish_and_control_flow() {
    // Direct tail `ctx.provider(val, rsx! { ... })` keeps the direct `SsrHtml` fast path.
    let direct_tail = expand_ok(
        "",
        r#"fn DirectTail(ctx: Context<i32>, val: i32) -> Element {
            ctx.provider(val, rsx! { <div /> })
        }"#,
    );
    if cfg!(feature = "ssr") {
        assert!(
            direct_tail.contains("ssr_with_context_probe (& ctx)"),
            "{direct_tail}"
        );
        assert!(direct_tail.contains("eval_html"), "{direct_tail}");
        assert!(direct_tail.contains("finish_html"), "{direct_tail}");
        assert!(
            !direct_tail.contains("let mut __mires_ssr_recv"),
            "pure place receiver should not bind __mires_ssr_recv:\n{direct_tail}"
        );
        assert!(
            !direct_tail.contains("__mires_ssr_el"),
            "direct tail provider should not fall back to Element block wrapper:\n{direct_tail}"
        );
    } else {
        assert!(
            !direct_tail.contains("ssr_with_context_probe"),
            "{direct_tail}"
        );
        assert!(!direct_tail.contains("__mires_ssr_"), "{direct_tail}");
    }

    // `LocalKey::with(|c| c.provider(...))` probes `&c` without re-evaluating or moving.
    let thread_local_out = expand_ok(
        "",
        r#"fn ThemeWrap(val: String) -> Element {
            THEME.with(|c| c.provider(val, rsx! { <Child /> }))
        }"#,
    );
    if cfg!(feature = "ssr") {
        assert!(
            thread_local_out.contains("ssr_with_context_probe (& c)"),
            "{thread_local_out}"
        );
        assert!(thread_local_out.contains(". eval ("), "{thread_local_out}");
        assert!(
            thread_local_out.contains(". finish ("),
            "{thread_local_out}"
        );
    } else {
        assert!(
            !thread_local_out.contains("ssr_with_context_probe"),
            "{thread_local_out}"
        );
    }

    // Rvalue receiver `get_ctx().provider(...)` binds `__mires_ssr_recv` once.
    let rvalue_out = expand_ok(
        "",
        r#"fn RvalueCtx(val: i32) -> Element {
            get_ctx().provider(val, rsx! { <div /> })
        }"#,
    );
    if cfg!(feature = "ssr") {
        assert!(
            rvalue_out.contains("let mut __mires_ssr_recv = get_ctx () ;"),
            "{rvalue_out}"
        );
        assert!(
            rvalue_out.contains("ssr_with_context_probe (& __mires_ssr_recv)"),
            "{rvalue_out}"
        );
    }

    // Turbofish and unescaped control flow skip the closure-based SSR probe rewrite.
    let skipped = expand_ok(
        "",
        r#"fn UserSpecial(items: Vec<i32>) -> Element {
            let mut sum = 0;
            let _t = svc.provider::<i32>(1, 2);
            for x in items {
                sum += svc.provider(x, if x < 0 { continue } else { x });
            }
            rsx! { <span>{sum}</span> }
        }"#,
    );
    assert!(
        !skipped.contains("ssr_with_context_probe"),
        "turbofish and control-flow `.provider` calls must skip probe rewrite:\n{skipped}"
    );

    // Nested `.provider(..., inner.provider(..., rsx! { ... }))` avoids assuming `inner` returns `Element`.
    let nested = expand_ok(
        "",
        r#"fn NestedProvider() -> Element {
            outer.provider(1, inner.provider(2, rsx! { <p>"ok"</p> }))
        }"#,
    );
    if cfg!(feature = "ssr") {
        assert!(
            !nested.contains("eval_html"),
            "nested provider must not assume inner returns Element:\n{nested}"
        );
        assert!(
            nested.contains("ssr_with_context_probe (& outer)")
                && nested.contains("ssr_with_context_probe (& inner)"),
            "{nested}"
        );
    }
}

#[test]
fn ssr_companions_and_render_wrappers_emit_mark_no_memo_while_client_keeps_memo_anchor() {
    // Internal component using `use_id` + `use_context`: client keeps MemoCache::new(0_u32)
    // without mark_no_memo(), while SSR companion and __mires_ssr_render emit mark_no_memo().
    let nested_id = expand_ok(
        "",
        r#"fn Line() -> Element {
            let id = use_id();
            let theme = THEME.with(|c| use_context(c).with(|t| t.clone()));
            rsx! { <p id={id}>{theme}</p> }
        }"#,
    );
    let client_end = if cfg!(feature = "ssr") {
        nested_id
            .find("fn __mires_ssr_Line")
            .expect("SSR companion follows client fn")
    } else {
        nested_id
            .find("struct __MiresBuilder_Line")
            .expect("support follows client fn")
    };
    let client_fn = &nested_id[..client_end];
    assert!(
        client_fn.contains("MemoCache :: new (0_u32)"),
        "client component must keep MemoCache::new(0_u32):\n{client_fn}"
    );
    assert!(
        !client_fn.contains("mark_no_memo"),
        "client component must not be marked no_memo:\n{client_fn}"
    );
    if cfg!(feature = "ssr") {
        let ssr_render_pos = nested_id
            .find("pub fn __mires_ssr_render")
            .expect("emits __mires_ssr_render");
        let ssr_companion = &nested_id[client_end..ssr_render_pos];
        let ssr_render = &nested_id[ssr_render_pos..];
        assert!(
            ssr_companion.contains("mark_no_memo ()"),
            "generated SSR companion must call mark_no_memo():\n{ssr_companion}"
        );
        assert!(
            !ssr_companion.contains("MemoCache :: new"),
            "generated SSR companion must never emit MemoCache::new:\n{ssr_companion}"
        );
        assert!(
            ssr_render.contains("mark_no_memo ()"),
            "generated __mires_ssr_render must call mark_no_memo():\n{ssr_render}"
        );
    }

    // Exported component with props and early return (non-direct-tail SSR companion + root SSR
    // closure): client wrapper keeps MemoCache::new(0_u32), SSR companion, IIFE closure,
    // __mires_ssr_render, and register_component_with_ssr closures emit mark_no_memo().
    let props_comp = expand_ok(
        "export",
        r#"pub fn Profile(title: String, empty: bool) -> Element {
            if empty {
                return rsx! { <p>"empty"</p> };
            }
            rsx! { <section><h1>{title}</h1><Line /></section> }
        }"#,
    );
    if cfg!(feature = "ssr") {
        let ssr_fn_pos = props_comp
            .find("fn __mires_ssr_Profile")
            .expect("emits __mires_ssr_Profile");
        let support_pos = props_comp
            .find("pub struct __MiresMissing_Profile")
            .expect("support follows SSR companion");
        let ssr_companion = &props_comp[ssr_fn_pos..support_pos];
        assert!(
            ssr_companion.matches("mark_no_memo ()").count() >= 2,
            "non-direct-tail SSR companion and its inner Element closure must both call mark_no_memo():\n{ssr_companion}"
        );

        let reg_pos = props_comp
            .find("let __mires_ssr_func =")
            .expect("emits root SSR closure");
        let reg_end = props_comp[reg_pos..]
            .find("register_component_with_ssr")
            .expect("calls register_component_with_ssr");
        let reg_slice = &props_comp[reg_pos..reg_pos + reg_end];
        assert!(
            reg_slice.matches("mark_no_memo ()").count() >= 2,
            "props root SSR JsFn and unpack_rust_props closures must both call mark_no_memo():\n{reg_slice}"
        );

        let ssr_render_pos = props_comp
            .find("pub fn __mires_ssr_render")
            .expect("emits __mires_ssr_render");
        let export_pos = props_comp
            .find("pub struct ProfileProps")
            .expect("emits ProfileProps");
        let ssr_render_slice = &props_comp[ssr_render_pos..export_pos];
        assert!(
            ssr_render_slice.contains("mark_no_memo ()"),
            "props __mires_ssr_render must call mark_no_memo():\n{ssr_render_slice}"
        );

        let export_slice = &props_comp[export_pos..];
        assert!(
            export_slice.contains("MemoCache :: new (0_u32)"),
            "exported client wrapper must retain MemoCache::new(0_u32):\n{export_slice}"
        );
        assert!(
            !export_slice.contains("mark_no_memo"),
            "exported client wrapper must not be marked no_memo:\n{export_slice}"
        );
    }

    // Zero-param root SSR registration closure also calls mark_no_memo().
    let zero_param = expand_ok(
        "export",
        r#"pub fn AppShell() -> Element {
            rsx! { <main><Line /></main> }
        }"#,
    );
    if cfg!(feature = "ssr") {
        let reg_pos = zero_param
            .find("let __mires_ssr_func =")
            .expect("emits zero-param root SSR closure");
        let reg_end = zero_param[reg_pos..]
            .find("register_component_with_ssr")
            .expect("calls register_component_with_ssr");
        let reg_slice = &zero_param[reg_pos..reg_pos + reg_end];
        assert!(
            reg_slice.contains("mark_no_memo ()"),
            "zero-param root SSR closure must call mark_no_memo():\n{reg_slice}"
        );
    }
}

#[test]
fn rest_props_hoisting_disables_flattening_and_omits_rest_from_packed_carrier() {
    // 1. RestProps-only internal component: ZST carrier, no unpack_rust_props, no flattening,
    //    packs with pack_rust_props_with_rest, unpacks with extract_rest_props(__mires_raw, &["__p"]).
    let rest_only = expand_ok(
        "",
        r#"pub fn IconButton(#[props(html = "button")] rest: RestProps) -> Element {
            rsx! { <button class="icon-btn" {...rest} /> }
        }"#,
    );
    assert!(
        rest_only.contains("pub struct __MiresProps_IconButton { }"),
        "rest-only carrier must be zero-sized without a rest field:\n{rest_only}"
    );
    assert!(
        rest_only.contains(
            "pub fn build (self) -> (__MiresProps_IconButton , :: core :: option :: Option < :: mires_react :: __private :: RestProps >)"
        ),
        "rest-only builder must return (carrier, Option<RestProps>):\n{rest_only}"
    );
    assert!(
        rest_only.contains("match props . 1")
            && rest_only.contains("pack_rust_props (props . 0)")
            && rest_only.contains("jsx_component_unkeyed")
            && rest_only.contains("jsx_component_keyed")
            && rest_only.contains("pack_rust_props_with_rest_some (props . 0 , __mires_rest ,)"),
        "{rest_only}"
    );
    assert!(
        rest_only.contains("jsx_component_with_ref_unkeyed")
            && rest_only.contains("jsx_component_with_ref_keyed"),
        "{rest_only}"
    );
    assert!(
        rest_only.contains(r#"extract_rest_props (__mires_raw , & ["__p"])"#),
        "{rest_only}"
    );
    assert!(
        !rest_only.contains("unpack_rust_props"),
        "rest-only component must not call unpack_rust_props:\n{rest_only}"
    );
    assert!(
        !rest_only.contains("warn_dropped_props_dev"),
        "rest-only component must not emit dropped-props warning:\n{rest_only}"
    );
    assert!(
        !rest_only.contains("set_fresh_element_key")
            && !rest_only.contains("clone_element_with_key"),
        "rest-only component must not flatten:\n{rest_only}"
    );
    let fn_end = rest_only
        .find("struct __MiresProps_IconButton")
        .expect("props carrier follows fn");
    assert!(
        rest_only[..fn_end].contains("MemoCache :: new (0_u32)"),
        "non-flattened rest-only component fn must keep MemoCache::new(0_u32):\n{rest_only}"
    );

    // 2. Declared + RestProps component (with rest placed FIRST): omits rest from __MiresProps_*,
    //    preserves argument order in __mires_component, disables flattening.
    let declared_and_rest = expand_ok(
        "",
        r#"pub fn PrefixButton(
            #[props(html = "button")]
            rest: RestProps,
            label: String,
            active: Option<bool>,
        ) -> Element {
            rsx! { <button data-active={active} {...rest}>{label}</button> }
        }"#,
    );
    let carrier_start = declared_and_rest
        .find("pub struct __MiresProps_PrefixButton")
        .expect("emits __MiresProps_PrefixButton");
    let carrier_end = declared_and_rest[carrier_start..]
        .find('}')
        .expect("closes __MiresProps_PrefixButton");
    let carrier_def = &declared_and_rest[carrier_start..carrier_start + carrier_end];
    assert!(
        carrier_def.contains("pub label") && carrier_def.contains("pub active"),
        "{carrier_def}"
    );
    assert!(
        !carrier_def.contains("rest"),
        "packed __MiresProps_* struct must omit the rest field:\n{carrier_def}"
    );
    assert!(
        declared_and_rest.contains("PrefixButton (__mires_rest , __mires_owned . label , __mires_owned . active)"),
        "__mires_component must forward __mires_rest in its original parameter slot:\n{declared_and_rest}"
    );
    assert!(
        declared_and_rest.contains("unpack_rust_props_declared :: < __MiresP")
            && !declared_and_rest.contains("warn_dropped_props_dev"),
        "declared + rest component must use unpack_rust_props_declared without dropped-props warning:\n{declared_and_rest}"
    );
    assert!(
        !declared_and_rest.contains("set_fresh_element_key")
            && !declared_and_rest.contains("clone_element_with_key"),
        "declared + rest component must disable can_flatten:\n{declared_and_rest}"
    );

    // 3. Exported component with declared + RestProps:
    //    - Rust rsx! path (`__mires_component` + `__mires_render_*`) hoists rest and extracts via &["__p"]
    //    - JS `.tsx` path (`__mires_export_*`) extracts via declared JS prop names &["title"]
    //    - `From<CardProps> for __MiresProps_Card` omits `rest`.
    let exported = expand_ok(
        "export",
        r#"pub fn Card(title: String, #[props(html)] rest: RestProps) -> Element {
            rsx! { <section {...rest}><h1>{title}</h1></section> }
        }"#,
    );
    let export_start = exported
        .find("pub struct CardProps")
        .expect("emits CardProps");
    let rust_path = &exported[..export_start];
    let js_export_path = &exported[export_start..];
    assert!(
        rust_path.contains(r#"extract_rest_props (__mires_raw , & ["__p"])"#)
            && rust_path.contains("pack_rust_props (props . 0)")
            && rust_path.contains("pack_rust_props_with_rest_some (props . 0 , __mires_rest ,)")
            && rust_path.contains("unpack_rust_props_declared"),
        "exported rest component Rust rsx! path must hoist & extract rest props:\n{rust_path}"
    );
    assert!(
        js_export_path.contains(r#"extract_rest_props (__mires_raw_props , & ["title"] ,)"#),
        "exported rest component JS path must keep flat declared-key exclusion:\n{js_export_path}"
    );
    let from_start = js_export_path
        .find("impl :: core :: convert :: From < CardProps > for __MiresProps_Card")
        .expect("emits From<CardProps>");
    let from_end = js_export_path[from_start..]
        .find("fn __mires_export_Card")
        .expect("host wrapper follows From");
    let from_slice = &js_export_path[from_start..from_start + from_end];
    assert!(
        !from_slice.contains("rest"),
        "From<CardProps> for __MiresProps_Card must not construct a rest field:\n{from_slice}"
    );

    // 4. Generic RestProps-only component: ZST carrier with PhantomData, no T: Clone requirement.
    let generic_rest_only = expand_ok(
        "",
        r#"pub fn GenericSlot<T>(#[props(html)] rest: RestProps) -> Element {
            let _ = core::marker::PhantomData::<T>;
            rsx! { <div {...rest} /> }
        }"#,
    );
    assert!(
        generic_rest_only.contains("pub struct __MiresProps_GenericSlot < T >")
            && !generic_rest_only.contains("T : :: core :: clone :: Clone")
            && generic_rest_only.contains(r#"extract_rest_props (__mires_raw , & ["__p"])"#)
            && !generic_rest_only.contains("unpack_rust_props"),
        "generic rest-only component must not require T: Clone or unpack __p:\n{generic_rest_only}"
    );
}

#[test]
fn non_rest_components_pass_display_name_for_dev_mode_dropped_props_check() {
    let renamed_zero = expand_ok(
        r#"export = "RenamedBadge""#,
        "pub fn Badge() -> Element { rsx! { <span /> } }",
    );
    assert!(
        renamed_zero.contains(r#"warn_dropped_props_dev (__mires_raw , "RenamedBadge" ,)"#),
        "zero-param component must pass custom display name to warn_dropped_props_dev:\n{renamed_zero}"
    );

    let renamed_props = expand_ok(
        r#"export = "RenamedCard""#,
        "pub fn Card(label: String) -> Element { rsx! { <span>{label}</span> } }",
    );
    assert!(
        renamed_props.contains(r#"unpack_rust_props :: < __MiresP , :: mires_react :: __private :: Element , > (__mires_raw , "RenamedCard" ,"#),
        "props component must pass custom display name to unpack_rust_props:\n{renamed_props}"
    );

    let generic_props = expand_ok(
        "",
        "pub fn Boxed<T: Clone + 'static>(val: T) -> Element { let _ = val; rsx! { <div /> } }",
    );
    assert!(
        generic_props.contains(r#"unpack_rust_props :: < __MiresProps_Boxed < T > , :: mires_react :: __private :: Element , > (__mires_raw , "Boxed" ,"#),
        "generic non-rest component must pass display name to unpack_rust_props:\n{generic_props}"
    );
}

#[test]
fn prop_callback_arg_names_plumb_into_export_props_and_validate_arity_and_idents() {
    let expanded = expand_ok(
        "export",
        r#"pub fn RangeSlider(
            #[prop(arg = "nextCount")]
            on_change: Callback<i32>,
            #[prop(args("min", "max"))]
            on_range: Option<Callback<(i32, i32)>>,
            on_tuple_default: Callback<(i32, i32)>,
            on_opt_tuple_default: Option<Callback<(String, bool)>>,
            #[prop(args())]
            on_reset: Callback<()>,
            #[prop(args("key", "val"))]
            on_pair: JsCallback<(String, i32), ()>,
        ) -> Element {
            let _ = (on_change, on_range, on_tuple_default, on_opt_tuple_default, on_reset, on_pair);
            rsx! { <div /> }
        }"#,
    );

    assert!(
        expanded.contains(r#"# [js_export (args ("nextCount"))]"#),
        "single arg name must be emitted on generated RangeSliderProps:\n{expanded}"
    );
    assert!(
        expanded.contains(r#"# [js_export (args ("min" , "max"))]"#),
        "tuple Callback<(i32, i32)> arg names must be emitted on RangeSliderProps:\n{expanded}"
    );
    assert!(
        expanded.contains("pub on_range : :: core :: option :: Option < Callback < (i32 , i32) > >"),
        "RangeSliderProps must keep actual Callback<(i32, i32)> field type for MIR DTS synthesis:\n{expanded}"
    );
    assert!(
        expanded.contains(
            "decode_spread_callback_opt :: < Callback < (i32 , i32) > , 2usize , _ > (__mires_raw_on_range , \"RangeSlider\" , \"onRange\" ,)"
        ),
        "Callback<(i32, i32)> WITH #[prop(args(...))] must decode via 2-arg DecodeSpreadCallbackProp:\n{expanded}"
    );
    assert!(
        expanded.contains("assert_export_callback_arity :: < Callback < (i32 , i32) > , 2usize , _ > ()"),
        "Callback<(i32, i32)> WITH #[prop(args(...))] must validate type/arity at compile time:\n{expanded}"
    );
    assert!(
        expanded.contains("pub on_tuple_default : Callback < (i32 , i32) >"),
        "plain Callback<(i32, i32)> must preserve its type on RangeSliderProps:\n{expanded}"
    );
    assert!(
        expanded.contains("ExportDecodeProbe :: < Callback < (i32 , i32) > > :: NEW . decode_req"),
        "plain Callback<(i32, i32)> WITHOUT #[prop(args(...))] must decode via ExportDecodeProbe:\n{expanded}"
    );
    assert!(
        expanded.contains("pub on_opt_tuple_default : :: core :: option :: Option < Callback < (String , bool) > >"),
        "plain Option<Callback<(String, bool)>> must preserve its type on RangeSliderProps:\n{expanded}"
    );
    assert!(
        expanded.contains("ExportDecodeProbe :: < Callback < (String , bool) > > :: NEW . decode_opt"),
        "plain Option<Callback<(String, bool)>> WITHOUT #[prop(args(...))] must decode via ExportDecodeProbe:\n{expanded}"
    );
    assert!(
        expanded.contains(r#"# [js_export (args ("key" , "val"))]"#),
        "JsCallback arg names must be emitted on RangeSliderProps:\n{expanded}"
    );
    assert!(
        expanded.contains(
            "decode_spread_callback_req :: < JsCallback < (String , i32) , () > , 2usize , _ > (__mires_raw_on_pair , \"RangeSlider\" , \"onPair\" ,)"
        ),
        "JsCallback with #[prop(args(...))] must decode via DecodeSpreadCallbackProp:\n{expanded}"
    );
    assert!(
        expanded.contains("assert_export_callback_arity :: < Callback < () > , 0usize , _ > ()"),
        "0-arg #[prop(args())] must still assert arity 0 at compile time:\n{expanded}"
    );
    // 0-arg `args()` validates without emitting an empty `#[js_export(args())]`.
    assert!(
        !expanded.contains("args ()"),
        "empty 0-arg args() must not emit an empty js_export attribute:\n{expanded}"
    );

    for (src, expected_err) in [
        (
            r#"pub fn C(#[prop(arg = "123bad")] on_pick: Callback<i32>) -> Element { rsx! { <div /> } }"#,
            "not a valid JavaScript parameter identifier",
        ),
        (
            r#"pub fn C(#[prop(arg = "class")] on_pick: Callback<i32>) -> Element { rsx! { <div /> } }"#,
            "JavaScript reserved word",
        ),
        (
            r#"pub fn C(#[prop(arg = "arguments")] on_pick: Callback<i32>) -> Element { rsx! { <div /> } }"#,
            "JavaScript reserved word",
        ),
        (
            r#"pub fn C(#[prop(args("a", "a"))] on_pick: Callback<(i32, i32)>) -> Element { rsx! { <div /> } }"#,
            "duplicate callback parameter name `a`",
        ),
        (
            r#"pub fn C(#[prop(arg = "x")] label: String) -> Element { rsx! { <div /> } }"#,
            "can only be used on callback parameters",
        ),
        (
            r#"pub fn C(#[prop(arg = "x")] on_close: Callback<()>) -> Element { rsx! { <div /> } }"#,
            "callback takes 0 arguments, but 1 parameter name",
        ),
        (
            r#"pub fn C(#[prop(arg = "x")] on_close: Callback) -> Element { rsx! { <div /> } }"#,
            "callback takes 0 arguments, but 1 parameter name",
        ),
        (
            r#"pub fn C(#[prop(args("a", "b"))] on_pick: Callback<i32>) -> Element { rsx! { <div /> } }"#,
            "callback takes 1 argument, but 2 parameter names",
        ),
        (
            r#"pub fn C(#[prop(arg = "only")] on_range: Callback<(i32, i32)>) -> Element { rsx! { <div /> } }"#,
            "callback takes 2 arguments, but 1 parameter name",
        ),
        (
            r#"pub fn C(#[prop(rest, arg = "x")] rest: RestProps) -> Element { rsx! { <div /> } }"#,
            "cannot combine rest props",
        ),
    ] {
        let err = expand_err("export", src);
        assert!(
            err.contains(expected_err),
            "expected `{expected_err}` for `{src}`, got: {err}"
        );
    }
}

#[test]
fn component_lit_children_handles_into_custom_node_and_ssr_compile_time_escaping() {
    let custom_into = expand_ok(
        "",
        r#"pub fn Wrap(#[prop(into)] children: MyNode) -> Element {
            rsx! { <div>{children.0}</div> }
        }"#,
    );
    assert!(
        custom_into.contains("pub fn __mires_lit_children_probe (& self) -> :: mires_react :: __private :: LitChildProbe < MyNode >"),
        "required `#[prop(into)] children: MyNode` must expose 2-tier LitChildProbe<MyNode>:\n{custom_into}"
    );
    assert!(
        custom_into.contains("pub fn __mires_lit_children (self , __mires_value : MyNode ,)"),
        "required `#[prop(into)] children: MyNode` must accept resolved MyNode:\n{custom_into}"
    );

    let opt_custom_into = expand_ok(
        "",
        r#"pub fn OptWrap(#[prop(into)] children: Option<MyNode>) -> Element {
            rsx! { <div>{children}</div> }
        }"#,
    );
    assert!(
        opt_custom_into.contains("pub fn __mires_lit_children_probe (& self) -> :: mires_react :: __private :: LitChildProbe < MyNode >"),
        "optional `#[prop(into)] children: Option<MyNode>` must expose 2-tier LitChildProbe<MyNode>:\n{opt_custom_into}"
    );

    let cow_into = expand_ok(
        "",
        r#"pub fn CowWrap(#[prop(into)] children: Cow<'static, str>) -> Element {
            rsx! { <p>{children.as_ref()}</p> }
        }"#,
    );
    assert!(
        cow_into.contains("LitChildProbe < Cow < 'static , str > >"),
        "`#[prop(into)] children: Cow<'static, str>` must expose LitChildProbe:\n{cow_into}"
    );

    let plain_str = expand_ok(
        "",
        r#"pub fn PlainStrWrap(children: String) -> Element {
            rsx! { <p>{children}</p> }
        }"#,
    );
    assert!(
        plain_str.contains("LitChildStrFallback < String >"),
        "non-`into` `children: String` must expose LitChildStrFallback<String>:\n{plain_str}"
    );

    let react_node_comp = expand_ok(
        "",
        r#"pub fn Card(children: ReactNode) -> Element {
            rsx! { <article>{children}</article> }
        }"#,
    );
    assert!(
        react_node_comp.contains("LitChildProbe < ReactNode >"),
        "ReactNode component builder must expose LitChildProbe<ReactNode>:\n{react_node_comp}"
    );

    #[cfg(feature = "ssr")]
    {
        let caller = expand_ok(
            "",
            r#"pub fn Page() -> Element {
                rsx! { <Card>"a < b & \"c\" 'd'"</Card> }
            }"#,
        );
        assert!(
            caller.contains(
                r#"__mires_lit_children_probe () . into_ssr_lit_child ("a < b & \"c\" 'd'" , "a &lt; b &amp; &quot;c&quot; &#x27;d&#x27;")"#
            ),
            "compiled SSR caller must pre-escape literal text child at compile time:\n{caller}"
        );
    }
}

#[test]
fn component_callbacks_and_lit_builder_emit_clean_setters_without_lit_prefix() {
    let out = expand_ok(
        "",
        r#"pub fn Controls(
            title: String,
            count: i32,
            on_change: Callback<i32>,
            on_click: Callback<()>,
            #[prop(default = Callback::noop())]
            on_reset: Callback<()>,
            on_hover: Option<Callback<String>>,
            #[prop(into)]
            on_submit: Callback<String>,
        ) -> Element {
            let _ = (title, count, on_change, on_click, on_reset, on_hover, on_submit);
            rsx! { <div /> }
        }"#,
    );
    assert!(
        out.contains("pub struct __MiresLitBuilder_Controls"),
        "{out}"
    );
    assert!(
        out.contains("pub struct __MiresClosureBuilder_Controls"),
        "{out}"
    );
    assert!(
        out.contains("pub struct __MiresClosure0Builder_Controls"),
        "{out}"
    );
    assert!(out.contains("IntoLitBuilder"), "{out}");
    assert!(out.contains("IntoClosureBuilder"), "{out}");
    assert!(out.contains("IntoClosure0Builder"), "{out}");
    // Main setters take concrete declared types (or `Into<T>` ONLY when `#[prop(into)]` is set)
    // so Rust expected-type inference (`"x".into()`, `.collect()`, `Default::default()`, etc.) works.
    assert!(
        out.contains("pub fn title (self , __mires_value : String ,)"),
        "{out}"
    );
    assert!(
        out.contains("pub fn on_change (self , __mires_value : Callback < i32 > ,)"),
        "{out}"
    );
    assert!(
        out.contains("pub fn on_click (self , __mires_value : Callback < () > ,)"),
        "{out}"
    );
    assert!(
        out.contains("pub fn on_reset (mut self , __mires_value : Callback < () >)"),
        "{out}"
    );
    assert!(
        out.contains(
            "pub fn on_hover < __MiresV : :: core :: convert :: Into < :: core :: option :: Option < Callback < String > >> , >"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "pub fn on_submit (self , __mires_value : impl :: core :: convert :: Into < Callback < String > > ,)"
        ),
        "{out}"
    );
    assert!(
        !out.contains("IntoComponentProp"),
        "main setters must never use generic IntoComponentProp:\n{out}"
    );
    assert!(
        out.contains(
            "Callback < i32 > : :: mires_react :: __private :: ComponentClosureTarget < __MiresF >"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "Callback < () > : :: mires_react :: __private :: ComponentClosure0Target < __MiresF >"
        ),
        "{out}"
    );
    assert!(
        out.contains("Callback < String > : :: mires_react :: __private :: ComponentClosureTarget < __MiresF >"),
        "{out}"
    );
    assert!(
        out.contains("pub fn count (self , __mires_value : i32 ,)"),
        "{out}"
    );
    assert!(
        !out.contains("__mires_lit_"),
        "non-children component must emit zero __mires_lit_* methods:\n{out}"
    );

    // Generic Callback<T> resolves closure bounds via ComponentClosureTarget<__MiresF> without
    // syntactic `Callback` name matching or eager `where T: 'static` on the builder impl.
    let generic = expand_ok(
        "",
        r#"pub fn Picker<T: Clone>(
            on_select: Callback<T>,
            on_clear: Callback<()>,
        ) -> Element {
            let _ = (on_select, on_clear);
            rsx! { <div /> }
        }"#,
    );
    assert!(
        generic.contains(
            "Callback < T > : :: mires_react :: __private :: ComponentClosureTarget < __MiresF >"
        ),
        "{generic}"
    );
    assert!(
        generic.contains(
            "Callback < () > : :: mires_react :: __private :: ComponentClosure0Target < __MiresF >"
        ),
        "{generic}"
    );
    assert!(!generic.contains("where () : 'static"), "{generic}");
    assert!(!generic.contains("__mires_lit_"), "{generic}");

    // Component macro emits concrete main setters and closure-only trait bounds for bare
    // `Callback`, generic `Callback<T>`, qualified `mires_react::Callback`, and type aliases —
    // zero syntactic `Callback` name matching or `JsCallback` rewrites.
    let user_cb = expand_ok(
        "",
        r#"pub fn UserComp(cb: Callback, gen_cb: Callback<i32>, opt: Option<Callback>) -> Element {
            let _ = (cb, gen_cb, opt);
            rsx! { <div /> }
        }"#,
    );
    assert!(
        user_cb.contains("pub fn cb (self , __mires_value : Callback ,)")
            && user_cb.contains("pub fn gen_cb (self , __mires_value : Callback < i32 > ,)")
            && user_cb.contains("Callback : :: mires_react :: __private :: ComponentClosureTarget < __MiresF >")
            && user_cb.contains("Callback : :: mires_react :: __private :: ComponentClosure0Target < __MiresF >")
            && !user_cb.contains("IntoComponentProp")
            && !user_cb.contains("IntoCallback")
            && !user_cb.contains("IntoOptionalCallback"),
        "component props must keep concrete main setters and closure-only trait dispatch:\n{user_cb}"
    );
    let user_cb_export = expand_ok(
        "export",
        r#"pub fn UserExportComp(cb: Callback, opt: Option<Callback>) -> Element {
            let _ = (cb, opt);
            rsx! { <div /> }
        }"#,
    );
    assert!(
        !user_cb_export.contains("JsCallback")
            && user_cb_export.contains("pub cb : Callback")
            && user_cb_export.contains("ExportDecodeProbe :: < Callback > :: NEW . decode_req")
            && user_cb_export.contains("ExportDecodeProbe :: < Callback > :: NEW . decode_opt"),
        "exported props must preserve declared field types and decode via ExportDecodeProbe:\n{user_cb_export}"
    );
    let fn_prop = expand_ok(
        "",
        r#"pub fn FnPropComp(f: fn(i32) -> i32, opt_f: Option<fn(i32) -> i32>) -> Element {
            let _ = (f, opt_f);
            rsx! { <div /> }
        }"#,
    );
    assert!(
        fn_prop.contains("pub fn f (self , __mires_value : fn (i32) -> i32 ,)")
            && !fn_prop.contains("ComponentClosureTarget")
            && !fn_prop.contains("ComponentClosure0Target"),
        "bare fn pointer props must keep direct coercion parameter types:\n{fn_prop}"
    );
}
