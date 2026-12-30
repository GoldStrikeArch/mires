//! Unit tests for `rsx!` parsing, expansion, and diagnostics.

use proc_macro2::TokenStream;
use syn::Expr;

use super::expand_rsx;

fn expand_ok(src: &str) -> String {
    let tokens: TokenStream = src.parse().expect("test input lexes");
    let expanded = expand_rsx(tokens).expect("rsx! expands");
    // Every rsx! expansion must parse as a valid Rust expression.
    syn::parse2::<Expr>(expanded.clone()).expect("expansion is a valid Rust expression");
    let text = expanded.to_string();
    assert!(
        !text.contains("unsafe"),
        "rsx! expansion must never emit `unsafe`:\n{text}"
    );
    text
}

fn expand_err(src: &str) -> String {
    let tokens: TokenStream = src.parse().expect("test input lexes");
    expand_rsx(tokens)
        .expect_err("expected rsx! to fail")
        .to_string()
}

#[test]
fn html_self_closing_and_boolean_and_keyword_and_hyphenated_attrs() {
    let out = expand_ok(
        r#"<input type="text" class="field" disabled
            data-testid="email-input" aria-label="Email" aria-checked={checked}
            tab_index={0} read_only auto_focus auto_complete="email"
            max_length={64} min_length={2}
            default_value="a" default_checked content_editable={false}
            spell_check={true} node_ref={input_ref} ref={other_ref}
            r#type="email" />"#,
    );
    // >12 props: first 12 packed in `obj12`, remaining assigned via `prop_set`.
    assert!(out.contains("obj12 ("), "{out}");
    assert!(out.contains("prop_set (& __mires_props"), "{out}");
    assert!(!out.contains("props_new"), "{out}");

    // First 12 entries live inside `obj12(...)`.
    for pair in [
        r#""type" , :: mires_react :: __private :: prop_val ("text")"#,
        r#""className" , :: mires_react :: __private :: prop_val ("field")"#,
        r#""disabled" , :: mires_react :: __private :: prop_val (true)"#,
        r#""data-testid" , :: mires_react :: __private :: prop_val ("email-input")"#,
        r#""aria-label" , :: mires_react :: __private :: prop_val ("Email")"#,
        r#""aria-checked" , :: mires_react :: __private :: prop_val (checked)"#,
        r#""tabIndex" , :: mires_react :: __private :: prop_val (0)"#,
        r#""readOnly" , :: mires_react :: __private :: prop_val (true)"#,
        r#""autoFocus" , :: mires_react :: __private :: prop_val (true)"#,
        r#""autoComplete" , :: mires_react :: __private :: prop_val ("email")"#,
        r#""maxLength" , :: mires_react :: __private :: prop_val (64)"#,
        r#""minLength" , :: mires_react :: __private :: prop_val (2)"#,
    ] {
        assert!(out.contains(pair), "missing `{pair}` in:\n{out}");
    }

    // Remaining overflow entries use `prop_set(&__mires_props, k, prop_val(v))`.
    for (js_name, val) in [
        ("defaultValue", r#""a""#),
        ("defaultChecked", "true"),
        ("contentEditable", "false"),
        ("spellCheck", "true"),
        ("ref", "input_ref"),
        ("ref", "other_ref"),
        ("type", r#""email""#),
    ] {
        let needle = format!(
            r#"prop_set (& __mires_props , "{js_name}" , :: mires_react :: __private :: prop_val ({val}))"#
        );
        assert!(out.contains(&needle), "missing `{needle}` in:\n{out}");
    }

    assert!(
        out.contains(r#"jsx_tag_with_ref_unkeyed ("input" , __mires_props)"#),
        "{out}"
    );
    assert!(!out.contains("props_set_children"), "{out}");

    // Tag-specific normalized HTML attributes on their respective elements.
    let label = expand_ok(r#"<label r#for="email" for="other" />"#);
    assert!(
        label.contains(r#""htmlFor" , :: mires_react :: __private :: prop_val ("email")"#),
        "{label}"
    );
    assert!(
        label.contains(r#""htmlFor" , :: mires_react :: __private :: prop_val ("other")"#),
        "{label}"
    );

    let cell = expand_ok(r#"<td col_span={2} row_span={3} />"#);
    assert!(
        cell.contains(r#""colSpan" , :: mires_react :: __private :: prop_val (2)"#),
        "{cell}"
    );
    assert!(
        cell.contains(r#""rowSpan" , :: mires_react :: __private :: prop_val (3)"#),
        "{cell}"
    );

    let video = expand_ok(r#"<video cross_origin="anonymous" auto_play plays_inline />"#);
    assert!(
        video.contains(r#""crossOrigin" , :: mires_react :: __private :: prop_val ("anonymous")"#),
        "{video}"
    );
    assert!(
        video.contains(r#""autoPlay" , :: mires_react :: __private :: prop_val (true)"#),
        "{video}"
    );
    assert!(
        video.contains(r#""playsInline" , :: mires_react :: __private :: prop_val (true)"#),
        "{video}"
    );

    let form = expand_ok(r#"<form no_validate />"#);
    assert!(
        form.contains(r#""noValidate" , :: mires_react :: __private :: prop_val (true)"#),
        "{form}"
    );

    let meta = expand_ok(r#"<meta http-equiv="refresh" content="30" charset="utf-8" />"#);
    assert!(
        meta.contains(r#""http-equiv" , :: mires_react :: __private :: prop_val ("refresh")"#),
        "{meta}"
    );
}

#[test]
fn html_event_handlers_map_snake_and_camel_to_typed_events() {
    let out = expand_ok(
        r#"<form
            on_click={h_click}
            on_double_click={h_dbl}
            on_mouse_down={h_md}
            on_mouse_up={h_mu}
            on_mouse_enter={h_me}
            on_mouse_leave={h_ml}
            on_mouse_move={h_mm}
            on_change={h_ch}
            on_input={h_in}
            on_submit={h_sub}
            on_key_down={h_kd}
            on_key_up={h_ku}
            on_key_press={h_kp}
            on_focus={h_f}
            on_blur={h_b}
            on:foo_bar={h_custom}
            onClick={h_camel_click}
            onScroll={h_scroll}
        />"#,
    );
    assert!(out.contains("obj12 ("), "{out}");
    for (ty, js, var) in [
        ("MouseEvent", "onClick", "h_click"),
        ("MouseEvent", "onDoubleClick", "h_dbl"),
        ("MouseEvent", "onMouseDown", "h_md"),
        ("MouseEvent", "onMouseUp", "h_mu"),
        ("MouseEvent", "onMouseEnter", "h_me"),
        ("MouseEvent", "onMouseLeave", "h_ml"),
        ("MouseEvent", "onMouseMove", "h_mm"),
        ("FormEvent", "onChange", "h_ch"),
        ("FormEvent", "onInput", "h_in"),
        ("FormEvent", "onSubmit", "h_sub"),
        ("KeyboardEvent", "onKeyDown", "h_kd"),
        ("KeyboardEvent", "onKeyUp", "h_ku"),
        ("KeyboardEvent", "onKeyPress", "h_kp"),
        ("FocusEvent", "onFocus", "h_f"),
        ("FocusEvent", "onBlur", "h_b"),
        ("SyntheticEvent", "onFooBar", "h_custom"),
        ("MouseEvent", "onClick", "h_camel_click"),
        ("SyntheticEvent", "onScroll", "h_scroll"),
    ] {
        let needle = format!(
            r#""{js}" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: {ty} , _ > ({var})"#
        );
        assert!(out.contains(&needle), "missing `{needle}` in:\n{out}");
    }
}

#[test]
fn change_and_input_events_specialize_by_html_tag() {
    let input = expand_ok(r#"<input on_change={h_ch} on_input={h_in} />"#);
    assert!(
        input.contains(
            r#""onChange" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: ChangeEvent , _ > (h_ch)"#
        ),
        "{input}"
    );
    assert!(
        input.contains(
            r#""onInput" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: ChangeEvent , _ > (h_in)"#
        ),
        "{input}"
    );

    let textarea = expand_ok(r#"<textarea on_change={h_ch} onInput={h_in} />"#);
    assert!(
        textarea.contains(
            r#""onChange" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: TextAreaChangeEvent , _ > (h_ch)"#
        ),
        "{textarea}"
    );
    assert!(
        textarea.contains(
            r#""onInput" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: TextAreaChangeEvent , _ > (h_in)"#
        ),
        "{textarea}"
    );

    let select = expand_ok(r#"<select onChange={h_ch} on_input={h_in} />"#);
    assert!(
        select.contains(
            r#""onChange" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: SelectChangeEvent , _ > (h_ch)"#
        ),
        "{select}"
    );
    assert!(
        select.contains(
            r#""onInput" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: SelectChangeEvent , _ > (h_in)"#
        ),
        "{select}"
    );

    let div = expand_ok(r#"<div on_change={h_ch} on_input={h_in} />"#);
    assert!(
        div.contains(
            r#""onChange" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: FormEvent , _ > (h_ch)"#
        ),
        "{div}"
    );
    assert!(
        div.contains(
            r#""onInput" , :: mires_react :: __private :: event_val :: < :: mires_react :: __private :: FormEvent , _ > (h_in)"#
        ),
        "{div}"
    );
}

#[test]
fn html_static_child_count_dispatches_jsx_vs_jsxs_and_extracts_key() {
    let zero = expand_ok(r#"<div key="k0"></div>"#);
    assert!(zero.contains("jsx_tag_keyed"), "{zero}");
    assert!(!zero.contains("jsxs_tag"), "{zero}");
    assert!(zero.contains("obj0 ()"), "{zero}");
    assert!(!zero.contains("Option ::"), "{zero}");
    assert!(
        !zero.contains(r#""key""#),
        "key must not be put in props:\n{zero}"
    );
    assert!(
        zero.contains(r#":: mires_react :: __private :: into_key ("k0")"#),
        "{zero}"
    );

    let one = expand_ok(r#"<li key={item.id}>"hello"</li>"#);
    assert!(one.contains("jsx_tag_keyed"), "{one}");
    assert!(!one.contains("jsxs_tag"), "{one}");
    assert!(
        one.contains(r#"obj1 ("children" , :: mires_react :: __private :: node_val ("hello"))"#),
        "{one}"
    );
    assert!(
        one.contains(":: mires_react :: __private :: into_key (item . id)"),
        "{one}"
    );

    let two = expand_ok(r#"<div><span>"a"</span>{count}</div>"#);
    assert!(two.contains("jsxs_tag_unkeyed"), "{two}");
    assert!(
        two.contains("obj1 (\"children\" , :: mires_react :: __private :: arr2 ("),
        "{two}"
    );
    assert!(!two.contains("children_from_slice"), "{two}");

    // >16 static children fall back cleanly to pure `children_from_slice` inside `obj1`.
    let seventeen = expand_ok(
        r#"<ul>
            <li>"1"</li><li>"2"</li><li>"3"</li><li>"4"</li><li>"5"</li>
            <li>"6"</li><li>"7"</li><li>"8"</li><li>"9"</li><li>"10"</li>
            <li>"11"</li><li>"12"</li><li>"13"</li><li>"14"</li><li>"15"</li>
            <li>"16"</li><li>"17"</li>
        </ul>"#,
    );
    assert!(seventeen.contains("jsxs_tag_unkeyed"), "{seventeen}");
    assert!(seventeen.contains("children_from_slice"), "{seventeen}");
    assert!(
        !seventeen.contains("props_set_children_slice"),
        "{seventeen}"
    );
}

#[test]
fn svg_and_keyword_tags_and_block_expr_children() {
    let svg =
        expand_ok(r##"<svg viewBox="0 0 24 24"><path d="M0 0" /><use href="#icon" /></svg>"##);
    assert!(svg.contains(r#"jsx_tag_unkeyed ("path""#), "{svg}");
    assert!(svg.contains(r#"jsx_tag_unkeyed ("use""#), "{svg}");
    assert!(svg.contains(r#"jsxs_tag_unkeyed ("svg""#), "{svg}");
    assert!(
        svg.contains(r#"obj2 ("viewBox" , :: mires_react :: __private :: prop_val ("0 0 24 24") , "children" , :: mires_react :: __private :: arr2"#),
        "{svg}"
    );

    let block_child = expand_ok(r#"<div>{ let x = 1; x + 2 }</div>"#);
    assert!(block_child.contains("let x = 1 ; x + 2"), "{block_child}");
}

#[test]
fn fragments_support_zero_one_and_many_children_including_compact_tokens() {
    let empty = expand_ok("<> </>");
    assert!(
        empty.contains("Element :: from_value_unchecked (:: mires_react :: __private :: mires :: JsValue :: null ())"),
        "{empty}"
    );
    assert!(!empty.contains("jsx_fragment"), "{empty}");
    assert!(!empty.contains("jsxs_fragment"), "{empty}");

    let compact_empty = expand_ok("<></>");
    assert!(
        compact_empty.contains("Element :: from_value_unchecked (:: mires_react :: __private :: mires :: JsValue :: null ())"),
        "{compact_empty}"
    );
    assert!(!compact_empty.contains("jsx_fragment"), "{compact_empty}");
    assert!(!compact_empty.contains("jsxs_fragment"), "{compact_empty}");

    let one = expand_ok(r#"<>{"only"}</>"#);
    assert!(one.contains("jsx_fragment_unkeyed"), "{one}");
    assert!(
        one.contains(r#"obj1 ("children" , :: mires_react :: __private :: node_val ("only"))"#),
        "{one}"
    );

    let many = expand_ok(r#"<><h1 class="t">"Hi"</h1><p>{body}</p></>"#);
    assert!(many.contains("jsxs_fragment_unkeyed"), "{many}");
    assert!(many.contains("arr2 ("), "{many}");
    assert!(!many.contains("children_from_slice"), "{many}");

    // >16 fragment children fall back to pure `children_from_slice` inside `obj1`.
    let many_overflow = expand_ok(
        r#"<>
            <span>"1"</span><span>"2"</span><span>"3"</span><span>"4"</span>
            <span>"5"</span><span>"6"</span><span>"7"</span><span>"8"</span>
            <span>"9"</span><span>"10"</span><span>"11"</span><span>"12"</span>
            <span>"13"</span><span>"14"</span><span>"15"</span><span>"16"</span>
            <span>"17"</span>
        </>"#,
    );
    assert!(
        many_overflow.contains("jsxs_fragment_unkeyed"),
        "{many_overflow}"
    );
    assert!(
        many_overflow.contains("children_from_slice"),
        "{many_overflow}"
    );
    assert!(
        !many_overflow.contains("props_set_children_slice"),
        "{many_overflow}"
    );
}

#[test]
fn custom_components_support_paths_props_keys_and_children() {
    let self_closing =
        expand_ok(r#"<ui::TodoRow key={item.id} title="Buy milk" done on_toggle={cb} />"#);
    assert!(
        self_closing.contains("ui :: TodoRow :: __mires_render_keyed"),
        "{self_closing}"
    );
    assert!(
        self_closing.contains("ui :: TodoRow :: __mires_props_builder ()"),
        "{self_closing}"
    );
    assert!(
        self_closing.contains(
            r#"into_lit_builder (ui :: TodoRow :: __mires_props_builder ()) . title ("Buy milk")"#
        ),
        "{self_closing}"
    );
    assert!(
        !self_closing.contains("__mires_lit_title"),
        "{self_closing}"
    );
    assert!(self_closing.contains(". done (true)"), "{self_closing}");
    assert!(self_closing.contains(". on_toggle (cb)"), "{self_closing}");
    assert!(self_closing.contains(". build ()"), "{self_closing}");
    assert!(
        self_closing.contains("into_key (item . id)"),
        "{self_closing}"
    );
    assert!(!self_closing.contains("Option ::"), "{self_closing}");

    let one_child = expand_ok(r#"<crate::Card title="Hi"><p>{"Body"}</p></crate::Card>"#);
    assert!(
        one_child.contains("crate :: Card :: __mires_render_unkeyed"),
        "{one_child}"
    );
    assert!(
        one_child.contains(". children (:: mires_react :: __private :: into_react_node"),
        "{one_child}"
    );
    assert!(!one_child.contains("children_from_slice"), "{one_child}");

    let multi_child = expand_ok(r#"<Card title="Hi"><p>"A"</p><p>"B"</p></Card>"#);
    assert!(
        multi_child.contains(
            ". children (:: mires_react :: __private :: ReactNode :: from_value (:: mires_react :: __private :: arr2 ("
        ),
        "{multi_child}"
    );
    assert!(
        !multi_child.contains("children_from_slice"),
        "{multi_child}"
    );

    // >16 component children fall back cleanly to `children_from_slice`.
    let overflow_child = expand_ok(
        r#"<Card title="Many">
            <p>"1"</p><p>"2"</p><p>"3"</p><p>"4"</p>
            <p>"5"</p><p>"6"</p><p>"7"</p><p>"8"</p>
            <p>"9"</p><p>"10"</p><p>"11"</p><p>"12"</p>
            <p>"13"</p><p>"14"</p><p>"15"</p><p>"16"</p>
            <p>"17"</p>
        </Card>"#,
    );
    assert!(
        overflow_child.contains("children_from_slice"),
        "{overflow_child}"
    );

    // Verify all Rust path prefixes and raw ident prop names.
    for path in ["super::Header", "self::Badge", "::ext::Modal"] {
        let src = format!(r#"<{path} r#type="primary" />"#);
        let out = expand_ok(&src);
        assert!(
            out.contains(r#"into_lit_builder"#) && out.contains(r#". r#type ("primary")"#),
            "{out}"
        );
        assert!(!out.contains("__mires_lit_type"), "{out}");
    }

    // Single-arg closures use `into_closure_builder`, 0-arg closures use `into_closure0_builder`,
    // and non-closure expressions/identifiers call the concrete main builder directly.
    let cb_out = expand_ok(
        r#"<Controls on_change={move |n| set_val.set(n + 1)} on_click={move || set_val.set(0)} on_reset={cb} title={"x".into()} />"#,
    );
    assert!(
        cb_out.contains("into_closure_builder (Controls :: __mires_props_builder ()) . on_change (move | n | set_val . set (n + 1))"),
        "{cb_out}"
    );
    assert!(
        cb_out.contains("into_closure0_builder (")
            && cb_out.contains(". on_click (move | | set_val . set (0))"),
        "{cb_out}"
    );
    assert!(
        cb_out.contains(". on_reset (cb) . title (\"x\" . into ())"),
        "{cb_out}"
    );
}

#[test]
fn non_event_on_attrs_closures_custom_html_tags_and_keywords() {
    let out = expand_ok(
        r#"<my-widget once open on-custom="x" in="a" as="b" loop match={m} html_for="f">
            <button on_click={move |e| { e.prevent_default(); }}>"Go"</button>
        </my-widget>"#,
    );
    assert!(out.contains("obj9 ("), "{out}");
    for pair in [
        r#""once" , :: mires_react :: __private :: prop_val (true)"#,
        r#""open" , :: mires_react :: __private :: prop_val (true)"#,
        r#""on-custom" , :: mires_react :: __private :: prop_val ("x")"#,
        r#""in" , :: mires_react :: __private :: prop_val ("a")"#,
        r#""as" , :: mires_react :: __private :: prop_val ("b")"#,
        r#""loop" , :: mires_react :: __private :: prop_val (true)"#,
        r#""match" , :: mires_react :: __private :: prop_val (m)"#,
        r#""htmlFor" , :: mires_react :: __private :: prop_val ("f")"#,
    ] {
        assert!(out.contains(pair), "missing `{pair}` in:\n{out}");
    }
    assert!(
        out.contains(r#""onClick" , :: mires_react :: __private :: event_closure_val :: < :: mires_react :: __private :: MouseEvent , _ > (move | e | { e . prevent_default () ; })"#),
        "{out}"
    );
    assert!(out.contains(r#"jsx_tag_unkeyed ("my-widget""#), "{out}");

    // Compact no-whitespace self-closing tags and nested rsx! inside braced expressions.
    let compact = expand_ok(
        r#"<div><span/><Counter/>{items.iter().map(|i| rsx!(<li key={i.id}>{i.name.clone()}</li>)).collect::<Vec<_>>()}</div>"#,
    );
    assert!(compact.contains(r#"jsx_tag_unkeyed ("span""#), "{compact}");
    assert!(
        compact.contains("Counter :: __mires_render_unkeyed"),
        "{compact}"
    );
    assert!(compact.contains(r#"jsxs_tag_unkeyed ("div""#), "{compact}");
    assert!(compact.contains("arr3 ("), "{compact}");
}

#[test]
fn rsx_rejects_invalid_syntax_with_clear_errors() {
    assert!(expand_err("").contains("expects a root"));
    assert!(expand_err("<div></div><span></span>").contains("single root node"));
    assert!(
        expand_err("<div></span>").contains("mismatched closing tag `</span>`; expected `</div>`")
    );
    assert!(expand_err("<crate::Card></Card>")
        .contains("mismatched closing tag `</Card>`; expected `</crate::Card>`"));
    assert!(expand_err("<div>").contains("unclosed `<div>`; expected `</div>`"));
    assert!(expand_err(r#"<div class="a""#).contains("unclosed opening tag `<div>`"));
    assert!(expand_err("<>").contains("unclosed fragment `<>`; expected `</>`"));
    assert!(expand_err("<></div>").contains("mismatched closing tag `</div>` for fragment `<>`"));
    assert!(expand_err("<div></>").contains("unexpected fragment closing tag `</>`"));
    assert!(expand_err(r#"<div key="a" key="b" />"#).contains("duplicate `key`"));
    assert!(expand_err(r#"<Counter key="a" key="b" />"#).contains("duplicate `key`"));
    assert!(expand_err("<div key />").contains("`key` attribute requires a value"));
    assert!(expand_err("<div ref />").contains("`ref` attribute requires a value"));
    assert!(expand_err("<div node_ref />").contains("`node_ref` attribute requires a value"));
    assert!(expand_err("<div on_click />").contains("event handler `on_click` requires a value"));
    assert!(expand_err(r#"<div on_click="nope" />"#).contains("not a string literal"));
    assert!(expand_err("<div id=123 />").contains("expected a string literal"));
    assert!(expand_err("<div>bare text</div>").contains("unexpected token in `rsx!` children"));
    assert!(expand_err("<ui::button />").contains("must end with an uppercase identifier"));
    assert!(expand_err(r#"<Counter foo-bar="1" />"#).contains("cannot contain `-`"));
    assert!(
        expand_err(r#"<Counter data-id="1" data-id="2" />"#).contains("duplicate prop `data-id`")
    );
    assert!(expand_err(r#"<Counter type="x" />"#).contains("use `r#type`"));
    assert!(expand_err("<Counter a={1} a={2} />").contains("duplicate prop `a`"));
    assert!(expand_err(r#"<Card children={x}><p>"hi"</p></Card>"#)
        .contains("cannot specify both `children` prop and child elements"));
    assert!(expand_err(r#"<div children={x}><p>"hi"</p></div>"#)
        .contains("cannot specify both a `children` attribute and child nodes"));
    assert!(expand_err("<div>{}</div>").contains("expected a Rust expression inside `{ ... }`"));
    assert!(expand_err("<div {extra} />").contains("expected `{...expr}` spread attribute"));
    assert!(expand_err("<div {...} />").contains("expected a Rust expression after `...`"));
}

#[test]
fn style_spread_and_inline_if_for_expand_cleanly() {
    let styled = expand_ok(r#"<div style={my_style} class="card">"ok"</div>"#);
    assert!(styled.contains("style_val (my_style)"), "{styled}");
    assert!(
        styled.contains(r#""className" , :: mires_react :: __private :: prop_val ("card")"#),
        "{styled}"
    );

    let spread_html = expand_ok(r#"<button class="base" {...extra} disabled>"Go"</button>"#);
    assert!(
        spread_html.contains("props_assign (& __mires_props , extra)"),
        "{spread_html}"
    );
    assert!(
        spread_html
            .contains(r#"obj1 ("className" , :: mires_react :: __private :: prop_val ("base"))"#),
        "leading static-key attr before spread must lower into obj1 literal:\n{spread_html}"
    );
    assert!(
        spread_html.contains(r#"prop_set (& __mires_props , "disabled""#),
        "{spread_html}"
    );

    let multi_lead_spread =
        expand_ok(r#"<div id={id} class="card" role="option" {...extra} data-active="true" />"#);
    assert!(
        multi_lead_spread.contains(r#"obj3 ("id" ,"#)
            && multi_lead_spread.contains(r#""className""#)
            && multi_lead_spread.contains(r#""role""#),
        "multiple unique leading static attrs before spread must batch into obj3:\n{multi_lead_spread}"
    );
    let obj3_pos = multi_lead_spread.find("obj3 (").unwrap();
    let assign_pos = multi_lead_spread.find("props_assign (").unwrap();
    let active_pos = multi_lead_spread.find(r#""data-active""#).unwrap();
    assert!(
        obj3_pos < assign_pos && assign_pos < active_pos,
        "spread precedence order must be preserved (leading obj3 < spread < trailing attr):\n{multi_lead_spread}"
    );

    let dup_before_spread = expand_ok(r#"<div id="a" id="b" {...extra} />"#);
    assert!(
        dup_before_spread.contains(r#"obj1 ("id" ,"#)
            && dup_before_spread.contains(r#"prop_set (& __mires_props , "id""#),
        "duplicate key before spread must stop batching and apply override via prop_set:\n{dup_before_spread}"
    );

    let single_spread = expand_ok(r#"<div {...rest} />"#);
    assert!(
        single_spread.contains("obj0 ()")
            && single_spread.contains("props_assign (& __mires_props , rest)")
            && !single_spread.contains("single_spread_probe"),
        "sole spread HTML element must snapshot caller-owned props via obj0() + props_assign:\n{single_spread}"
    );

    let single_spread_with_child = expand_ok(r#"<div {...rest}>"hi"</div>"#);
    assert!(
        single_spread_with_child.contains("props_assign (& __mires_props , rest)")
            && !single_spread_with_child.contains("single_spread_probe"),
        "spread element with children must still clone via props_assign:\n{single_spread_with_child}"
    );

    let spread_with_extra_attr = expand_ok(r#"<div {...rest} id="x" />"#);
    assert!(
        spread_with_extra_attr.contains("props_assign (& __mires_props , rest)")
            && !spread_with_extra_attr.contains("single_spread_probe"),
        "spread element with extra attributes must still clone via props_assign:\n{spread_with_extra_attr}"
    );

    let spread_comp = expand_ok(r#"<MuiButton variant="contained" {...extra}>"Go"</MuiButton>"#);
    assert!(
        spread_comp.contains(". __mires_spread (extra)"),
        "{spread_comp}"
    );

    let control_flow = expand_ok(
        r#"<ul>
            if show_title {
                <li>"Title"</li>
            } else if show_alt {
                <li>"Alt"</li>
            } else {
                <li>"None"</li>
            }
            if let Some(note) = opt_note {
                <li>{note}</li>
            }
            for item in items.iter() {
                <li key={item.id}>{item.name.as_str()}</li>
            }
        </ul>"#,
    );
    assert!(control_flow.contains("if show_title"), "{control_flow}");
    assert!(control_flow.contains("else if show_alt"), "{control_flow}");
    assert!(
        control_flow.contains("if let Some (note) = opt_note"),
        "{control_flow}"
    );
    assert!(
        control_flow.contains("for item in items . iter ()"),
        "{control_flow}"
    );
}

#[test]
fn multi_child_component_uses_many_render_path_for_jsxs() {
    let single_child = expand_ok(r#"<Dialog><span>"Only one"</span></Dialog>"#);
    assert!(
        single_child.contains("__mires_render_unkeyed"),
        "{single_child}"
    );
    assert!(
        !single_child.contains("__mires_render_many_unkeyed"),
        "{single_child}"
    );

    let many_unkeyed = expand_ok(r#"<Dialog><span>"One"</span><span>"Two"</span></Dialog>"#);
    assert!(
        many_unkeyed.contains("__mires_render_many_unkeyed"),
        "{many_unkeyed}"
    );

    let many_keyed =
        expand_ok(r#"<Dialog key="dlg"><span>"One"</span><span>"Two"</span></Dialog>"#);
    assert!(
        many_keyed.contains("__mires_render_many_keyed"),
        "{many_keyed}"
    );
}

#[test]
fn component_turbofish_data_aria_match_and_text_interpolation() {
    let generic = expand_ok(
        r#"<ui::Table::<Row, 4> items={rows} data-testid="tbl" aria-label={lbl} aria-busy />"#,
    );
    assert!(
        generic.contains("ui :: Table :: __mires_props_builder :: < Row , 4 > ()"),
        "{generic}"
    );
    assert!(
        generic.contains(
            r#". __mires_attr ("data-testid" , :: mires_react :: __private :: prop_val ("tbl"))"#
        ),
        "{generic}"
    );
    assert!(
        generic.contains(
            r#". __mires_attr ("aria-label" , :: mires_react :: __private :: prop_val (lbl))"#
        ),
        "{generic}"
    );
    assert!(
        generic.contains(
            r#". __mires_attr ("aria-busy" , :: mires_react :: __private :: prop_val (true))"#
        ),
        "{generic}"
    );

    let matched = expand_ok(
        r#"<div>
            match status {
                Status::Loading => { <span>"Loading"</span> }
                Status::Ready(msg) if !msg.is_empty() => <p>{msg}</p>,
                Status::Empty | Status::Ready(_) => "None",
            }
        </div>"#,
    );
    assert!(matched.contains("match status"), "{matched}");
    assert!(matched.contains("if ! msg . is_empty ()"), "{matched}");
    assert!(
        matched.contains("Status :: Empty | Status :: Ready (_)"),
        "{matched}"
    );

    let interp = expand_ok(r#"<p>"Count: {count} ({user.name}) — literal {{ok}}"</p>"#);
    assert!(interp.contains(r#"text_static ("Count: ")"#), "{interp}");
    assert!(interp.contains("text_part_js (& (count))"), "{interp}");
    assert!(
        interp.contains("text_part_js (& (user . name))"),
        "{interp}"
    );
    assert!(
        interp.contains(r#"text_static (") — literal {ok}")"#),
        "{interp}"
    );
    assert!(interp.contains("text_add"), "{interp}");

    // Escaped braces with no expressions collapse to a pure static literal.
    let escaped_only = expand_ok(r#"<p>"Literal {{braces}}"</p>"#);
    assert!(
        escaped_only.contains(r#"node_val ("Literal {braces}")"#),
        "{escaped_only}"
    );
    assert!(!escaped_only.contains("text_add"), "{escaped_only}");

    // Invalid interpolation syntax produces clear compile errors.
    assert!(expand_err(r#"<p>"Unclosed {count"</p>"#).contains("unclosed `{`"));
    assert!(expand_err(r#"<p>"Stray }"</p>"#).contains("unmatched `}`"));
    assert!(expand_err(r#"<p>"Empty {}"</p>"#).contains("empty `{}`"));
    assert!(expand_err(r#"<p>"Bad {1 + }"</p>"#).contains("invalid Rust expression"));
}

#[test]
fn single_ref_non_spread_uses_direct_ref_element_preserving_attr_order() {
    let direct = expand_ok(r#"<div class={cls} ref={node_ref} style={sty}>"ok"</div>"#);
    assert!(direct.contains("ref_prop_probe"), "{direct}");
    assert!(direct.contains("into_ref_pair"), "{direct}");
    assert!(
        direct.contains("jsx_tag_with_ref_direct_unkeyed"),
        "{direct}"
    );
    assert!(
        !direct.contains("jsx_tag_with_ref_unkeyed"),
        "single-ref non-spread must use direct-ref literal path:\n{direct}"
    );
    // Attribute before `ref` is evaluated and bound before `ref_prop_probe` to preserve order.
    let pre_pos = direct.find("__mires_pre_prop_0").expect("pre-ref binding");
    let ref_pos = direct.find("ref_prop_probe").expect("ref probe");
    let style_pos = direct.find("style_val").expect("post-ref style");
    assert!(pre_pos < ref_pos && ref_pos < style_pos, "{direct}");

    let keyed = expand_ok(r#"<g key={id} ref={edge_ref}><span>"a"</span><span>"b"</span></g>"#);
    assert!(keyed.contains("jsxs_tag_with_ref_direct_keyed"), "{keyed}");

    // Spread props may supply dynamic `key` or `ref`, so they stay on the runtime helper.
    let spread = expand_ok(r#"<div {...rest} ref={node_ref} />"#);
    assert!(
        spread.contains("jsx_tag_with_ref_unkeyed"),
        "spread must stay on runtime jsx_tag_with_ref_unkeyed:\n{spread}"
    );
    assert!(!spread.contains("jsx_tag_with_ref_direct"), "{spread}");
}

#[test]
fn component_single_text_child_uses_lit_children_setter() {
    let md = expand_ok(r#"<Markdown>"**From Rust**"</Markdown>"#);
    assert!(
        md.contains(r#". __mires_lit_children_probe () . into_lit_child ("**From Rust**")"#)
            && md.contains(". __mires_lit_children ("),
        "{md}"
    );
    assert!(!md.contains("into_react_node"), "{md}");
}

#[test]
fn validation_tables_are_strictly_sorted_and_consistent() {
    use super::validate::{
        GLOBAL_HTML_ATTRS, HTML_TAGS, MATHML_ATTRS, MATHML_TAGS, REACT_EVENTS, SVG_ATTRS, SVG_TAGS,
        TAG_SPECIFIC_HTML_ATTRS,
    };

    fn assert_strictly_sorted(name: &str, items: &[&str]) {
        for pair in items.windows(2) {
            assert!(
                pair[0] < pair[1],
                "{name} is not strictly sorted: `{}` >= `{}`",
                pair[0],
                pair[1]
            );
        }
    }

    assert_strictly_sorted("HTML_TAGS", HTML_TAGS);
    assert_strictly_sorted("SVG_TAGS", SVG_TAGS);
    assert_strictly_sorted("MATHML_TAGS", MATHML_TAGS);
    assert_strictly_sorted("GLOBAL_HTML_ATTRS", GLOBAL_HTML_ATTRS);
    assert_strictly_sorted("SVG_ATTRS", SVG_ATTRS);
    assert_strictly_sorted("MATHML_ATTRS", MATHML_ATTRS);
    assert_strictly_sorted("REACT_EVENTS", REACT_EVENTS);

    for pair in TAG_SPECIFIC_HTML_ATTRS.windows(2) {
        assert!(
            pair[0].0 < pair[1].0,
            "TAG_SPECIFIC_HTML_ATTRS keys not strictly sorted: `{}` >= `{}`",
            pair[0].0,
            pair[1].0
        );
    }
    for (attr, tags) in TAG_SPECIFIC_HTML_ATTRS {
        assert!(!tags.is_empty(), "empty tag list for HTML attr `{attr}`");
        assert_strictly_sorted(attr, tags);
        for tag in *tags {
            assert!(
                HTML_TAGS.binary_search(tag).is_ok(),
                "TAG_SPECIFIC_HTML_ATTRS entry `{attr}` references unknown HTML tag `{tag}`"
            );
        }
    }
}

#[test]
fn rsx_validates_tags_attributes_and_events_with_suggestions_and_escape_hatches() {
    // Unknown non-hyphenated tag with typo suggestion (insertion and transposition).
    let divv = expand_err(r#"<divv>"hi"</divv>"#);
    assert!(
        divv.contains("unknown HTML/SVG element '<divv>'; did you mean '<div>'?"),
        "{divv}"
    );
    let spna = expand_err(r#"<spna />"#);
    assert!(
        spna.contains("unknown HTML/SVG element '<spna>'; did you mean '<span>'?"),
        "{spna}"
    );

    // Unknown HTML attribute typos suggest valid names.
    let classs = expand_err(r#"<div classs="box" />"#);
    assert!(
        classs.contains(
            "unknown HTML attribute 'classs' on '<div>'; did you mean 'class' (or 'className')?"
        ),
        "{classs}"
    );
    let hreff = expand_err(r#"<a hreff="/home" />"#);
    assert!(
        hreff.contains("unknown HTML/SVG attribute 'hreff' on '<a>'; did you mean 'href'?"),
        "{hreff}"
    );
    let onclick_lower = expand_err(r#"<button onclick={h} />"#);
    assert!(
        onclick_lower.contains("did you mean 'on_click' (or 'onClick')?"),
        "{onclick_lower}"
    );

    // Valid HTML attribute on the wrong tag lists the valid elements and `attr:` bypass.
    let div_href = expand_err(r#"<div href="/x" />"#);
    assert!(
        div_href.contains(
            "attribute 'href' is not valid on '<div>' (valid on <a>, <area>, <base>, <link>, <style>; use 'attr:href' to bypass)"
        ),
        "{div_href}"
    );
    let a_disabled = expand_err(r#"<a disabled />"#);
    assert!(
        a_disabled.contains("attribute 'disabled' is not valid on '<a>'"),
        "{a_disabled}"
    );
    let p_src = expand_err(r#"<p src="/a.png" />"#);
    assert!(
        p_src.contains("attribute 'src' is not valid on '<p>'"),
        "{p_src}"
    );

    // Event handler typos suggest the matching snake_case or camelCase React 19 event.
    let clik = expand_err(r#"<button on_clik={h} />"#);
    assert!(
        clik.contains(
            "unknown event handler 'on_clik' on '<button>'; did you mean 'on_click'? (use 'on:...' for custom events)"
        ),
        "{clik}"
    );
    let clik_camel = expand_err(r#"<button onClik={h} />"#);
    assert!(
        clik_camel.contains(
            "unknown event handler 'onClik' on '<button>'; did you mean 'onClick'? (use 'on:...' for custom events)"
        ),
        "{clik_camel}"
    );
    let mousedown = expand_err(r#"<div on_mousedown={h} />"#);
    assert!(
        mousedown.contains("did you mean 'on_mouse_down'?"),
        "{mousedown}"
    );

    // Unknown prefix before `:` preserves the full namespaced attribute in suggestions.
    let bad_prefix = expand_err(r#"<div hx:get="/api" />"#);
    assert!(
        bad_prefix.contains("unknown attribute prefix `hx:`")
            && bad_prefix.contains("`attr:hx:get`"),
        "{bad_prefix}"
    );

    // Unknown SVG attribute typo suggests valid SVG prop.
    let bad_svg = expand_err(r#"<path stroke_widht="2" />"#);
    assert!(
        bad_svg.contains(
            "unknown SVG attribute 'stroke_widht' on '<path>'; did you mean 'stroke_width'?"
        ),
        "{bad_svg}"
    );

    // Valid HTML, React 19, SVG (camelCase, kebab-case, snake_case), MathML, custom elements,
    // `data-*`, `aria-*`, `attr:*`, and `on:*` all expand cleanly.
    let valid_html = expand_ok(
        r#"<div
            data-testid="ok"
            aria-label="Greeting"
            popover="auto"
            inert
            suppress_hydration_warning
            attr:hx-get="/api"
            attr:href="/forced"
            attr:hx-on:click="go()"
            on:custom_evt={h}
            on:my-event={h2}
            on_click_capture={h3}
            on_scroll_end={h4}
            on_before_toggle={h5}
            on_got_pointer_capture={h6}
        >
            <meta http-equiv="refresh" charset="utf-8" content="5" />
            <dialog open on_cancel={h7} on_close={h8} />
            <my-widget custom_prop="1" on_custom={h9} />
        </div>"#,
    );
    assert!(valid_html.contains(r#""hx-get""#), "{valid_html}");
    assert!(valid_html.contains(r#""hx-on:click""#), "{valid_html}");
    assert!(valid_html.contains(r#""onCustomEvt""#), "{valid_html}");
    assert!(valid_html.contains(r#""onmy-event""#), "{valid_html}");
    assert!(valid_html.contains(r#""onClickCapture""#), "{valid_html}");
    assert!(valid_html.contains(r#""onScrollEnd""#), "{valid_html}");
    assert!(valid_html.contains(r#""onBeforeToggle""#), "{valid_html}");
    assert!(valid_html.contains(r#""onCustom""#), "{valid_html}");

    let valid_svg = expand_ok(
        r##"<svg view_box="0 0 24 24" preserve_aspect_ratio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="g1" gradient_units="userSpaceOnUse" gradient_transform="rotate(45)">
                    <stop offset="0%" stop_color="#fff" stop_opacity="0.5" />
                </linearGradient>
            </defs>
            <path d="M0 0 L10 10" stroke_width="2" stroke_linecap="round" stroke_linejoin="bevel"
                stroke_dasharray="4 2" stroke_dashoffset="1" stroke_opacity="0.8"
                fill_opacity="0.5" fill_rule="evenodd" clip_rule="nonzero" clip_path="url(#c)"
                vector_effect="non-scaling-stroke" pointer_events="none" shape_rendering="crispEdges"
                marker_start="url(#m)" marker_mid="url(#m)" marker_end="url(#m)" />
            <path d="M0 0" stroke-width="2" stroke-linecap="round" fill-rule="evenodd" />
            <text text_anchor="middle" dominant_baseline="central">"Hi"</text>
            <use xlink_href="#icon" />
            <a href="#top" fill="currentColor"><circle cx="5" cy="5" r="4" /></a>
        </svg>"##,
    );
    assert!(valid_svg.contains(r#""viewBox""#), "{valid_svg}");
    assert!(
        valid_svg.contains(r#""preserveAspectRatio""#),
        "{valid_svg}"
    );
    assert!(valid_svg.contains(r#""strokeWidth""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""strokeLinecap""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""strokeLinejoin""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""strokeDasharray""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""strokeDashoffset""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""strokeOpacity""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""fillOpacity""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""fillRule""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""clipRule""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""clipPath""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""textAnchor""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""dominantBaseline""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""stopColor""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""stopOpacity""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""gradientUnits""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""gradientTransform""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""markerStart""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""vectorEffect""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""pointerEvents""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""shapeRendering""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""xlinkHref""#), "{valid_svg}");
    assert!(valid_svg.contains(r#""stroke-width""#), "{valid_svg}");

    let valid_mathml = expand_ok(
        r#"<math display="block">
            <maction actiontype="toggle">
                <menclose notation="box">
                    <mfrac linethickness="2">
                        <mi mathvariant="bold">"x"</mi>
                        <mn>"2"</mn>
                    </mfrac>
                </menclose>
            </maction>
        </math>"#,
    );
    assert!(valid_mathml.contains(r#""maction""#), "{valid_mathml}");
    assert!(valid_mathml.contains(r#""menclose""#), "{valid_mathml}");
    assert!(
        valid_mathml.contains(r#""linethickness""#),
        "{valid_mathml}"
    );
    assert!(valid_mathml.contains(r#""mathvariant""#), "{valid_mathml}");
}

#[test]
fn rsx_validation_extended_html_svg_mathml_and_namespaced_prefixes() {
    let xml_lang_colon = expand_err(r#"<html xml:lang="en" />"#);
    assert!(
        xml_lang_colon.contains("unknown attribute prefix `xml:`")
            && xml_lang_colon.contains("`attr:xml:lang`")
            && xml_lang_colon.contains("`xml_lang`"),
        "{xml_lang_colon}"
    );
    let xml_space_colon = expand_err(r#"<svg xml:space="preserve" />"#);
    assert!(
        xml_space_colon.contains("`attr:xml:space`") && xml_space_colon.contains("`xml_space`"),
        "{xml_space_colon}"
    );
    let xlink_href_colon = expand_err(r##"<use xlink:href="#icon" />"##);
    assert!(
        xlink_href_colon.contains("`attr:xlink:href`") && xlink_href_colon.contains("`xlink_href`"),
        "{xlink_href_colon}"
    );
    let xmlns_xlink_colon = expand_err(r#"<svg xmlns:xlink="http://www.w3.org/1999/xlink" />"#);
    assert!(
        xmlns_xlink_colon.contains("`attr:xmlns:xlink`")
            && xmlns_xlink_colon.contains("`xmlns_xlink`"),
        "{xmlns_xlink_colon}"
    );

    // Additional HTML5, React 19, SVG2, and snake_case mappings.
    let extended_html = expand_ok(
        r#"<html xml_lang="en">
            <body>
                <style href="theme" precedence="default">"body{{}}"</style>
                <div auto_save="s" context_menu="m" radio_group="g" elementtiming="hero" />
                <table><tr><td height="20" /><th height="24" /></tr></table>
                <iframe credentialless allow_payment_request allow_transparency />
                <a attributionsrc="/a" /><area attributionsrc /><img attributionsrc="/i" /><script attributionsrc />
                <input dir_name="d" />
                <audio media_group="g" />
                <object class_id="clsid:1" />
                <keygen key_params="p" key_type="rsa" />
            </body>
        </html>"#,
    );
    for needle in [
        r#""xmlLang""#,
        r#""href""#,
        r#""precedence""#,
        r#""autoSave""#,
        r#""contextMenu""#,
        r#""radioGroup""#,
        r#""elementtiming""#,
        r#""height""#,
        r#""credentialless""#,
        r#""allowPaymentRequest""#,
        r#""allowTransparency""#,
        r#""attributionsrc""#,
        r#""dirName""#,
        r#""mediaGroup""#,
        r#""classID""#,
        r#""keyParams""#,
        r#""keyType""#,
    ] {
        assert!(
            extended_html.contains(needle),
            "missing {needle} in:\n{extended_html}"
        );
    }

    let extended_svg = expand_ok(
        r##"<svg xml_base="/" xml_space="preserve" xmlns_xlink="http://www.w3.org/1999/xlink">
            <rect isolation="isolate" transform_box="fill-box" mix_blend_mode="multiply" />
            <rect transform-box="view-box" mix-blend-mode="screen" />
            <use xlink_href="#i" xlink_actuate="onLoad" xlink_arcrole="a" xlink_role="r"
                xlink_show="embed" xlink_title="t" xlink_type="simple" />
        </svg>"##,
    );
    for needle in [
        r#""xmlBase""#,
        r#""xmlSpace""#,
        r#""xmlnsXlink""#,
        r#""isolation""#,
        r#""transformBox""#,
        r#""mixBlendMode""#,
        r#""transform-box""#,
        r#""mix-blend-mode""#,
        r#""xlinkActuate""#,
        r#""xlinkArcrole""#,
        r#""xlinkRole""#,
        r#""xlinkShow""#,
        r#""xlinkTitle""#,
        r#""xlinkType""#,
    ] {
        assert!(
            extended_svg.contains(needle),
            "missing {needle} in:\n{extended_svg}"
        );
    }
}

#[test]
fn rsx_spread_uses_standard_jsx_last_one_wins_event_order() {
    // Order A: `{...rest} on_click={btn_handler}` assigns spread first, then overwrites `onClick`.
    let spread_then_event = expand_ok(r#"<button {...rest} on_click={btn_handler}>"Go"</button>"#);
    let assign_pos = spread_then_event
        .find("props_assign (& __mires_props , rest)")
        .expect("spread emits props_assign");
    let set_pos = spread_then_event
        .find(r#"prop_set (& __mires_props , "onClick""#)
        .expect("event emits prop_set");
    assert!(
        assign_pos < set_pos,
        "spread must run before later on_click for last-one-wins:\n{spread_then_event}"
    );
    assert!(
        !spread_then_event.contains("prop_set_event_composed")
            && !spread_then_event.contains("props_assign_compose_events"),
        "{spread_then_event}"
    );

    // Order B: `on_click={btn_handler} {...rest}` batches `onClick` into `obj1` first, then spread
    // overwrites it.
    let event_then_spread = expand_ok(r#"<button on_click={btn_handler} {...rest}>"Go"</button>"#);
    let set_pos = event_then_spread
        .find(r#"obj1 ("onClick""#)
        .expect("leading event batches into obj1");
    let assign_pos = event_then_spread
        .find("props_assign (& __mires_props , rest)")
        .expect("spread emits props_assign");
    assert!(
        set_pos < assign_pos,
        "earlier on_click must run before later spread for last-one-wins:\n{event_then_spread}"
    );
    assert!(
        !event_then_spread.contains("prop_set_event_composed")
            && !event_then_spread.contains("props_assign_compose_events"),
        "{event_then_spread}"
    );

    // Order C: `{...a} on_click={btn_handler} {...b}` preserves exact source order.
    let sandwiched = expand_ok(r#"<button {...a} on_click={btn_handler} {...b} />"#);
    let a_pos = sandwiched
        .find("props_assign (& __mires_props , a)")
        .expect("first spread");
    let ev_pos = sandwiched
        .find(r#"prop_set (& __mires_props , "onClick""#)
        .expect("middle event");
    let b_pos = sandwiched
        .find("props_assign (& __mires_props , b)")
        .expect("second spread");
    assert!(
        a_pos < ev_pos && ev_pos < b_pos,
        "sandwiched spread/event order must match source order:\n{sandwiched}"
    );
    assert!(
        !sandwiched.contains("prop_set_event_composed")
            && !sandwiched.contains("props_assign_compose_events"),
        "{sandwiched}"
    );

    // Non-spread elements never emit spread/composition helpers.
    let plain_event = expand_ok(r#"<button on_click={btn_handler}>"Go"</button>"#);
    assert!(
        !plain_event.contains("prop_set_event_composed")
            && !plain_event.contains("props_assign_compose_events"),
        "{plain_event}"
    );
}

#[test]
fn rsx_validator_rdfa_selectedcontent_escape_hatch_events_hints_and_custom_elements() {
    // 1. RDFa `content` is a global HTML attribute (valid on non-<meta> tags).
    let rdfa = expand_ok(r#"<span property="dc:title" content="Hello" />"#);
    assert!(rdfa.contains(r#""content""#), "{rdfa}");

    // 2. `<selectedcontent>` is a valid HTML5 tag.
    let selected_content = expand_ok(r#"<select><button><selectedcontent /></button></select>"#);
    assert!(
        selected_content.contains(r#"jsx_tag_unkeyed ("selectedcontent""#),
        "{selected_content}"
    );

    // 3. Explicit `<tag:...>` escape hatch bypasses tag/attr/event validation and emits raw tag name.
    let escaped = expand_ok(
        r#"<tag:futureframe class="box" custom_mode="opaque" on_custom_evt={h}>
            <tag:selectedcontent />
        </tag:futureframe>"#,
    );
    assert!(
        escaped.contains(r#"jsx_tag_unkeyed ("futureframe""#)
            && escaped.contains(r#""className""#)
            && escaped.contains(r#""custom_mode""#)
            && escaped.contains(r#""onCustomEvt""#)
            && escaped.contains(r#"jsx_tag_unkeyed ("selectedcontent""#),
        "{escaped}"
    );
    let mismatched_escaped = expand_err(r#"<tag:custom></custom>"#);
    assert!(
        mismatched_escaped.contains("mismatched closing tag `</custom>`; expected `</tag:custom>`"),
        "{mismatched_escaped}"
    );
    let bad_tag_prefix = expand_err(r#"<svg:rect />"#);
    assert!(
        bad_tag_prefix.contains("unknown tag prefix `svg:`")
            && bad_tag_prefix.contains("<tag:...>"),
        "{bad_tag_prefix}"
    );
    let unknown_tag_typo = expand_err(r#"<divv />"#);
    assert!(
        unknown_tag_typo.contains("did you mean '<div>'?")
            && unknown_tag_typo.contains("(use '<tag:...>' to bypass)"),
        "{unknown_tag_typo}"
    );
    let unknown_tag_other = expand_err(r#"<fencedframe />"#);
    assert!(
        unknown_tag_other.contains("unknown HTML/SVG element '<fencedframe>'")
            && unknown_tag_other.contains("<tag:...>"),
        "{unknown_tag_other}"
    );

    // 4. `scope` on `<td>`, `border` on `<table>`, `webkitdirectory` on `<input>`,
    //    and `onFullscreenChange` / `onFullscreenError` (+ Capture) events are all accepted.
    let valid_attrs_and_events = expand_ok(
        r#"<div
            on_fullscreen_change={h1}
            on_fullscreen_error={h2}
            on_fullscreen_change_capture={h3}
            on_fullscreen_error_capture={h4}
        >
            <table border="1"><tr><td scope="row">"A"</td></tr></table>
            <input type="file" webkitdirectory />
        </div>"#,
    );
    for needle in [
        r#""onFullscreenChange""#,
        r#""onFullscreenError""#,
        r#""onFullscreenChangeCapture""#,
        r#""onFullscreenErrorCapture""#,
        r#""border""#,
        r#""scope""#,
        r#""webkitdirectory""#,
    ] {
        assert!(
            valid_attrs_and_events.contains(needle),
            "missing {needle} in:\n{valid_attrs_and_events}"
        );
    }

    // 5. `best_attr_match` never suggests invalid kebab-case HTML attributes back to the user.
    let tab_index = expand_err(r#"<div tab-index="0" />"#);
    assert!(
        (tab_index.contains("did you mean 'tab_index'?")
            || tab_index.contains("did you mean 'tabIndex'?"))
            && !tab_index.contains("did you mean 'tab-index'"),
        "tab-index must suggest valid snake_case or camelCase, never 'tab-index':\n{tab_index}"
    );
    let read_only = expand_err(r#"<input read-only />"#);
    assert!(
        (read_only.contains("did you mean 'read_only'?")
            || read_only.contains("did you mean 'readOnly'?"))
            && !read_only.contains("did you mean 'read-only'"),
        "{read_only}"
    );
    let svg_tab_index = expand_err(r#"<svg tab-index="0" />"#);
    assert!(
        !svg_tab_index.contains("did you mean 'tab-index'"),
        "HTML global attr on <svg> must not suggest invalid kebab-case:\n{svg_tab_index}"
    );
    let svg_kebab_typo = expand_err(r#"<path stroke-widht="2" />"#);
    assert!(
        svg_kebab_typo.contains("did you mean 'stroke-width'?"),
        "valid SVG kebab-case typo should still suggest kebab-case:\n{svg_kebab_typo}"
    );

    // 6. Custom elements preserve 0.2.2's standard global React HTML prop mappings
    //    (`tab_index -> tabIndex`, `read_only -> readOnly`, `class -> className`,
    //    `html_for -> htmlFor`, `auto_focus -> autoFocus`, `auto_complete -> autoComplete`,
    //    `content_editable -> contentEditable`, `spell_check -> spellCheck`,
    //    `input_mode -> inputMode`, `enter_key_hint -> enterKeyHint`, `ref`/`node_ref -> ref`)
    //    while keeping SVG/tag-specific attributes like `font_size` verbatim (`"font_size"`).
    let custom_el = expand_ok(
        r#"<my-widget
            tab_index="0"
            read_only={true}
            class="box"
            html_for="field"
            auto_focus
            auto_complete="off"
            content_editable={true}
            spell_check={false}
            input_mode="numeric"
            enter_key_hint="done"
            font_size="14"
            attr:class="raw"
        />"#,
    );
    for expected in [
        r#""tabIndex" , :: mires_react :: __private :: prop_val ("0")"#,
        r#""readOnly" , :: mires_react :: __private :: prop_val (true)"#,
        r#""className" , :: mires_react :: __private :: prop_val ("box")"#,
        r#""htmlFor" , :: mires_react :: __private :: prop_val ("field")"#,
        r#""autoFocus" , :: mires_react :: __private :: prop_val (true)"#,
        r#""autoComplete" , :: mires_react :: __private :: prop_val ("off")"#,
        r#""contentEditable" , :: mires_react :: __private :: prop_val (true)"#,
        r#""spellCheck" , :: mires_react :: __private :: prop_val (false)"#,
        r#""inputMode" , :: mires_react :: __private :: prop_val ("numeric")"#,
        r#""enterKeyHint" , :: mires_react :: __private :: prop_val ("done")"#,
        r#""font_size" , :: mires_react :: __private :: prop_val ("14")"#,
        r#""class" , :: mires_react :: __private :: prop_val ("raw")"#,
    ] {
        assert!(
            custom_el.contains(expected),
            "missing `{expected}` in custom element expansion:\n{custom_el}"
        );
    }
    assert!(
        !custom_el.contains(r#""fontSize""#),
        "custom element must keep SVG-style attr `font_size` unmapped:\n{custom_el}"
    );
    let custom_el_ref = expand_ok(r#"<my-widget font_size="14" node_ref={el_ref} />"#);
    assert!(
        custom_el_ref.contains(r#""font_size""#)
            && !custom_el_ref.contains(r#""fontSize""#)
            && custom_el_ref.contains(r#""ref""#),
        "custom element with node_ref must preserve font_size and map node_ref -> ref:\n{custom_el_ref}"
    );
}
