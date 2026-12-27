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
        r#"<input type="text" r#for="email" for="other" class="field" disabled
            data-testid="email-input" aria-label="Email" aria-checked={checked}
            tab_index={0} read_only auto_focus auto_complete="email"
            max_length={64} min_length={2} col_span={2} row_span={3}
            default_value="a" default_checked content_editable={false}
            cross_origin="anonymous" spell_check={true} no_validate
            auto_play plays_inline node_ref={input_ref} ref={other_ref}
            r#type="email" http-equiv="refresh" />"#,
    );
    // >12 props: first 12 packed in `obj12`, remaining assigned via `prop_set`.
    assert!(out.contains("obj12 ("), "{out}");
    assert!(out.contains("prop_set (& __mires_props"), "{out}");
    assert!(!out.contains("props_new"), "{out}");

    // First 12 entries live inside `obj12(...)`.
    for pair in [
        r#""type" , :: mires_react :: __private :: prop_val ("text")"#,
        r#""htmlFor" , :: mires_react :: __private :: prop_val ("email")"#,
        r#""htmlFor" , :: mires_react :: __private :: prop_val ("other")"#,
        r#""className" , :: mires_react :: __private :: prop_val ("field")"#,
        r#""disabled" , :: mires_react :: __private :: prop_val (true)"#,
        r#""data-testid" , :: mires_react :: __private :: prop_val ("email-input")"#,
        r#""aria-label" , :: mires_react :: __private :: prop_val ("Email")"#,
        r#""aria-checked" , :: mires_react :: __private :: prop_val (checked)"#,
        r#""tabIndex" , :: mires_react :: __private :: prop_val (0)"#,
        r#""readOnly" , :: mires_react :: __private :: prop_val (true)"#,
        r#""autoFocus" , :: mires_react :: __private :: prop_val (true)"#,
        r#""autoComplete" , :: mires_react :: __private :: prop_val ("email")"#,
    ] {
        assert!(out.contains(pair), "missing `{pair}` in:\n{out}");
    }

    // Remaining overflow entries use `prop_set(&__mires_props, k, prop_val(v))`.
    for (js_name, val) in [
        ("maxLength", "64"),
        ("minLength", "2"),
        ("colSpan", "2"),
        ("rowSpan", "3"),
        ("defaultValue", r#""a""#),
        ("defaultChecked", "true"),
        ("contentEditable", "false"),
        ("crossOrigin", r#""anonymous""#),
        ("spellCheck", "true"),
        ("noValidate", "true"),
        ("autoPlay", "true"),
        ("playsInline", "true"),
        ("ref", "input_ref"),
        ("ref", "other_ref"),
        ("type", r#""email""#),
        ("http-equiv", r#""refresh""#),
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
            on_foo_bar={h_custom}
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
    assert!(!two.contains("props_set_children_slice"), "{two}");

    // >16 static children fall back cleanly to `props_set_children_slice`.
    let seventeen = expand_ok(
        r#"<ul>
            <li>"1"</li><li>"2"</li><li>"3"</li><li>"4"</li><li>"5"</li>
            <li>"6"</li><li>"7"</li><li>"8"</li><li>"9"</li><li>"10"</li>
            <li>"11"</li><li>"12"</li><li>"13"</li><li>"14"</li><li>"15"</li>
            <li>"16"</li><li>"17"</li>
        </ul>"#,
    );
    assert!(seventeen.contains("jsxs_tag_unkeyed"), "{seventeen}");
    assert!(
        seventeen.contains("props_set_children_slice"),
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
        empty.contains("jsx_fragment_unkeyed (:: mires_react :: __private :: obj0 ())"),
        "{empty}"
    );
    assert!(!empty.contains("jsxs_fragment"), "{empty}");

    let compact_empty = expand_ok("<></>");
    assert!(
        compact_empty.contains("jsx_fragment_unkeyed"),
        "{compact_empty}"
    );

    let one = expand_ok(r#"<>{"only"}</>"#);
    assert!(one.contains("jsx_fragment_unkeyed"), "{one}");
    assert!(
        one.contains(r#"obj1 ("children" , :: mires_react :: __private :: node_val ("only"))"#),
        "{one}"
    );

    let many = expand_ok(r#"<><h1 class="t">"Hi"</h1><p>{body}</p></>"#);
    assert!(many.contains("jsxs_fragment_unkeyed"), "{many}");
    assert!(many.contains("arr2 ("), "{many}");
    assert!(!many.contains("props_set_children_slice"), "{many}");

    // >16 fragment children fall back to `props_set_children_slice`.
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
        many_overflow.contains("props_set_children_slice"),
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
        self_closing.contains(r#". __mires_lit_title ("Buy milk")"#),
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
        assert!(out.contains("__mires_lit_type (\"primary\")"), "{out}");
    }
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
        single_spread.contains("single_spread_probe (& __mires_spread_in)")
            && single_spread.contains(". into_single_spread (__mires_spread_in)")
            && !single_spread.contains("props_assign (")
            && !single_spread.contains("obj0 ()"),
        "sole spread HTML element must avoid obj0() + props_assign:\n{single_spread}"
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
