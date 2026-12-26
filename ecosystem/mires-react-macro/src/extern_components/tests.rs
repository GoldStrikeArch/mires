//! Unit tests for `extern_components!` expansion and diagnostics.

use proc_macro2::TokenStream;

use super::expand_extern_components;

fn expand_ok(src: &str) -> String {
    let ts: TokenStream = src.parse().expect("input lexes");
    let expanded = expand_extern_components(ts).expect("extern_components! expands");
    syn::parse2::<syn::File>(expanded.clone()).expect("expansion parses as valid Rust");
    let text = expanded.to_string();
    assert!(
        !text.contains("unsafe"),
        "extern_components! must never emit `unsafe`:\n{text}"
    );
    text
}

fn expand_err(src: &str) -> String {
    let ts: TokenStream = src.parse().expect("input lexes");
    expand_extern_components(ts)
        .expect_err("expected extern_components! to fail")
        .to_string()
}

#[test]
fn expands_named_default_compound_and_global_components() {
    let out = expand_ok(
        r#"
        module = "@mui/material";

        #[js(name = "Button")]
        pub fn MuiButton(
            variant: Option<&str>,
            disabled: Option<bool>,
            #[js(rename = "aria-label")]
            aria_label: Option<&str>,
            on_click: Option<Callback<MouseEvent>>,
            children: ReactNode,
        );

        #[js(default, module = "@mui/material/TextField")]
        pub fn TextField(label: &str, value: String) -> Element;

        #[js(name = "Dialog.Trigger", module = "@radix-ui/react-dialog")]
        pub fn DialogTrigger(as_child: Option<bool>, children: ReactNode);

        #[js(global, name = "LegacyWidget")]
        pub fn LegacyWidget(title: String);
        "#,
    );

    assert!(out.contains(r#"module = "@mui/material""#), "{out}");
    assert!(out.contains(r#"get = "Button""#), "{out}");
    assert!(out.contains(r#""variant""#), "{out}");
    assert!(out.contains(r#""disabled""#), "{out}");
    assert!(out.contains(r#""aria-label""#), "{out}");
    assert!(out.contains(r#""onClick""#), "{out}");
    assert!(out.contains("callback_to_js"), "{out}");
    assert!(
        out.contains(r#"module = "@mui/material/TextField""#),
        "{out}"
    );
    assert!(out.contains(r#"get = "default""#), "{out}");
    assert!(out.contains(r#"get = "Dialog.Trigger""#), "{out}");
    assert!(out.contains(r#""asChild""#), "{out}");
    assert!(out.contains(r#"get = "LegacyWidget" , global"#), "{out}");
    assert!(out.contains("pub fn as_component ()"), "{out}");
    assert!(out.contains("pub fn __mires_spread"), "{out}");
    if cfg!(feature = "ssr") {
        assert!(out.contains("ssr_bailout ()"), "{out}");
    } else {
        assert!(!out.contains("__mires_ssr_render"), "{out}");
        assert!(!out.contains("ssr_bailout"), "{out}");
    }
    assert!(!out.contains("marshal_prop_val"), "{out}");
    assert!(out.contains("extern_prop_probe (& __mires_ep)"), "{out}");
    assert!(out.contains(". into_extern_prop (__mires_ep)"), "{out}");
    assert!(out.contains("__mires_spread_obj"), "{out}");
    assert!(out.contains("__MiresExtSlot_MuiButton"), "{out}");
    assert!(
        out.contains(":: mires_react :: __private :: obj1 (\"children\""),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: obj2 (\"label\""),
        "{out}"
    );
    assert!(!out.contains("__mires_render_keyed_cached"), "{out}");
}

#[test]
fn extern_components_pack_required_props_via_obj_helpers_and_zero_cell_probe() {
    let out = expand_ok(
        r#"
        module = "./widgets.js";

        pub fn Empty();
        pub fn Switcher(selected: String, pick: Callback<String>);
        pub fn Grid(data: JsValue, selected: String, pick: Callback<String>, dense: Option<bool>);
        pub fn Thirteen(
            p1: String, p2: String, p3: String, p4: String,
            p5: String, p6: String, p7: String, p8: String,
            p9: String, p10: String, p11: String, p12: String,
            p13: String,
        );
        "#,
    );

    assert!(
        out.contains(":: mires_react :: __private :: obj0 ()"),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: obj2 (\"selected\" , self . __mires_r0 , \"pick\" , self . __mires_r1)"),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: obj3 (\"data\" , self . __mires_r0 , \"selected\" , self . __mires_r1 , \"pick\" , self . __mires_r2)"),
        "{out}"
    );
    assert!(
        out.contains("if let :: core :: option :: Option :: Some (__mires_ov) = self . __mires_o0"),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: obj12 (\"p1\""),
        "{out}"
    );
    assert!(
        out.contains("prop_set (& __mires_obj , \"p13\" , self . __mires_r12)"),
        "{out}"
    );
    assert!(
        out.contains("extern_prop_probe (& __mires_ep) . into_extern_prop (__mires_ep)"),
        "{out}"
    );
    assert!(!out.contains(". into_extern_prop ()"), "{out}");
}

#[test]
fn extern_components_use_zero_boxing_numeric_props_and_wide_keyed_cache() {
    let out = expand_ok(
        r#"
        module = "charts";

        pub fn WideChart(
            width: f64,
            height: Option<f64>,
            a: String,
            b: String,
            c: String,
            d: String,
            e: String,
            f: String,
            g: String,
            h: String,
            i: String,
            j: String,
            k: String,
            l: String,
            m: String,
            n: String,
            o: String,
        );
        "#,
    );
    assert!(!out.contains("marshal_prop_val"), "{out}");
    assert!(out.contains("JsValue :: erase (__mires_num)"), "{out}");
    assert!(out.contains("extern_prop_probe"), "{out}");
    assert!(!out.contains("__mires_render_keyed_cached"), "{out}");
}

#[test]
fn rejects_invalid_extern_components_syntax() {
    assert!(expand_err(r#"#[js(default)] pub fn Orphan();"#)
        .contains("requires a `module = \"..\"` specifier"));
    assert!(
        expand_err(r#"module = "lib"; #[js(default, name = "X")] pub fn Both();"#)
            .contains("cannot combine `name = \"..\"` and `default`")
    );
    assert!(
        expand_err(r#"module = "lib"; #[js(name = "X", default)] pub fn BothRev();"#)
            .contains("cannot combine `name = \"..\"` and `default`")
    );
    assert!(
        expand_err(r#"module = "lib"; #[js(default, global)] pub fn DefGlobal();"#)
            .contains("cannot be combined with `global`")
    );
    assert!(
        expand_err(r#"module = "lib"; #[js(name = "A", name = "B")] pub fn DupName();"#)
            .contains("duplicate `name`")
    );
    assert!(
        expand_err(r#"module = "lib"; #[js(default, default)] pub fn DupDef();"#)
            .contains("duplicate `default`")
    );
    assert!(
        expand_err(r#"module = "lib"; #[js(global, module = "x")] pub fn Both();"#)
            .contains("cannot combine `global`")
    );
    assert!(expand_err(r#"module = "lib"; pub fn Bad(key: String);"#).contains("`key` is reserved"));
    assert!(expand_err(r#"module = "lib"; pub fn Bad() -> u32;"#).contains("return `Element`"));
    assert!(
        expand_err(r#"module = "lib"; #[props(bogus)] pub fn Bad();"#)
            .contains("unknown `#[props(...)]` mixin")
    );
    assert!(expand_err(r#"module = "lib"; pub fn Bad<'a>(x: &'a str);"#)
        .contains("does not support lifetime parameters"));
}

#[test]
fn extern_components_support_generics_mixins_class_alias_and_extra_attrs() {
    let out = expand_ok(
        r#"
        module = "@radix-ui/react-dialog";

        #[props(html = "button")]
        pub fn Trigger(as_child: Option<bool>, children: Option<ReactNode>);

        #[props(svg)]
        pub fn Icon(size: Option<NumOrStr>);

        pub fn Table<T: Clone>(
            data: Vec<T>,
            class_name: Option<String>,
            on_select: Option<Callback<T>>,
        );
        "#,
    );
    // Trigger gains HTML button mixin props + class alias + __mires_attr.
    assert!(out.contains("pub fn disabled"), "{out}");
    assert!(out.contains("pub fn on_pointer_down"), "{out}");
    assert!(out.contains("pub fn aria_expanded"), "{out}");
    assert!(out.contains("pub fn __mires_attr"), "{out}");
    // Icon gains SVG mixin props.
    assert!(out.contains("pub fn view_box"), "{out}");
    assert!(out.contains("pub fn stroke_width"), "{out}");
    // Table preserves `<T: Clone>`, `class` alias for `class_name`, and `where T: 'static` on Callback<T>.
    assert!(
        out.contains("pub struct __MiresExtBuilder_Table < T"),
        "{out}"
    );
    assert!(out.contains("where T : Clone"), "{out}");
    assert!(out.contains("pub fn class"), "{out}");
    assert!(out.contains("__MiresExtLitBuilder_Table"), "{out}");
    assert!(out.contains("__MiresExtClosureBuilder_Table"), "{out}");
    assert!(
        !out.contains("__mires_lit_class"),
        "extern builder must not emit __mires_lit_class:\n{out}"
    );
    assert!(out.contains("where T : 'static"), "{out}");

    // Textarea and select mixins use element-specific change event types.
    let controls = expand_ok(
        r#"
        module = "ui";

        #[props(html = "textarea")]
        pub fn TextArea();

        #[props(html = "select")]
        pub fn Picker();
        "#,
    );
    assert!(
        controls.contains("Callback < :: mires_react :: __private :: TextAreaChangeEvent >"),
        "{controls}"
    );
    assert!(
        controls.contains("Callback < :: mires_react :: __private :: SelectChangeEvent >"),
        "{controls}"
    );
}

#[test]
fn extern_components_js_value_props_use_into_extern_js_prop_and_omit_undefined() {
    let out = expand_ok(
        r#"
        module = "@mui/material";

        pub fn MuiButton(
            variant: Option<JsValue>,
            color: Option<mires::JsValue>,
            sx: Option<mires::prelude::JsValue>,
            payload: JsValue,
            disabled: Option<bool>,
            children: Option<String>,
        );
        "#,
    );

    assert!(
        out.contains(":: mires_react :: __private :: IntoOptionalExternJsProp < __MiresM >"),
        "{out}"
    );
    assert!(
        out.contains(
            ":: mires_react :: __private :: IntoOptionalExternJsProp :: into_optional_extern_js_prop"
        ),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: IntoExternJsProp < __MiresM >"),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: IntoExternJsProp :: into_extern_js_prop"),
        "{out}"
    );
    assert!(
        out.contains(":: mires_react :: __private :: IntoExternOptionalProp < bool >"),
        "{out}"
    );
    assert!(
        out.contains("pub struct __MiresExtLitBuilder_MuiButton"),
        "{out}"
    );
    assert!(
        out.contains("pub struct __MiresExtClosureBuilder_MuiButton"),
        "{out}"
    );
    assert!(
        !out.contains("__mires_lit_variant") && !out.contains("__mires_lit_payload"),
        "extern attribute props must use __MiresExtLitBuilder instead of __mires_lit_*:\n{out}"
    );
    assert!(
        out.contains("pub fn __mires_lit_children_probe (& self) -> :: mires_react :: __private :: LitChildStrFallback < & 'static str >"),
        "{out}"
    );
    assert!(out.contains("pub fn __mires_lit_children"), "{out}");
}
