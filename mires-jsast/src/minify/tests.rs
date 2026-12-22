use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::{ItemMap, LinkItem};
use mires_object::opts::{EcmaTarget, MinifyMode};

use crate::jsast::{self, AssignTarget, Expr, Stmt};
use crate::str_table::StrSet;

use super::alphabet::{
    next_item_name_fast, nth_name, LocalNameGen, Names, LOCAL_FIRST, REST, RUNTIME_INLINE_PREFIX,
};
use super::locals::{cmp_canonical_ident, rename_source_names, shorten_locals_in, Collect};
use super::scan::{for_each_ident_kind, for_each_ident_kind_lexer, IdentKind};
use super::*;

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| nth_name(LOCAL_FIRST, REST, i)).collect()
}

#[test]
fn the_alphabet_is_little_endian_and_shortest_first() {
    let generated = names(60);
    assert_eq!(generated[0], "a");
    assert_eq!(generated[25], "z");
    assert_eq!(generated[26], "A");
    assert_eq!(generated[51], "Z");
    assert_eq!(generated[52], "_");
    // 53 single character names, then the two character ones, last character fastest.
    assert_eq!(generated[53], "aa");
    assert_eq!(generated[54], "ab");
    assert!(
        generated.iter().collect::<BTreeSet<_>>().len() == 60,
        "names repeat"
    );
    assert!(generated.iter().all(|name| jsast::is_plain_ident(name)));
}

#[test]
fn item_names_never_collide_with_local_ones() {
    let none = BTreeSet::new();
    let mut items = Names::items(&none);
    let mut locals = Names::locals(&none);
    let item_names: BTreeSet<String> = (0..200).map(|_| items.take()).collect();
    let local_names: BTreeSet<String> = (0..200).map(|_| locals.take()).collect();
    assert!(item_names.iter().all(|name| name.starts_with('$')));
    assert!(local_names.iter().all(|name| !name.starts_with('$')));
    assert!(item_names.is_disjoint(&local_names));
    assert!(local_names.iter().all(|name| !jsast::is_reserved(name)));
}

#[test]
fn item_names_skip_link_generated_dollar_locals() {
    let item = |name: &str, js: &str| LinkItem {
        name: mires_object::item::JsName::new(name.to_owned()),
        kind: mires_object::item::ItemKind::Fn,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: mires_object::item::Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: mires_object::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let items = [
        item("hot$h0", "function hot$h0() { return 1; }\n"),
        item("callee$h0", "function callee$h0(x) { return x; }\n"),
        item(
            "caller$h0",
            "function caller$h0(x) { let $b = 0; $l: for (;;) { return callee$h0(x) + hot$h0() + hot$h0(); } }\n",
        ),
    ];
    let refs: Vec<&LinkItem> = items.iter().collect();
    let program: String = items.iter().map(|item| item.js.clone()).collect();
    let renames = item_renames(&program, &refs);

    assert_eq!(renames["hot$h0"], "$a");
    assert_eq!(renames["callee$h0"], "$c");
    let out = apply_renames(&program, &renames);
    assert!(out.contains("let $b = 0;"), "the local moved:\n{out}");
    assert!(
        out.contains("return $c(x) + $a() + $a();"),
        "the call was shadowed:\n{out}"
    );
    assert_eq!(renamed_len(&program, &renames), out.len());
}

#[test]
fn reserved_words_and_exclusions_are_skipped() {
    let excluded: BTreeSet<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
    let mut names = Names::locals(&excluded);
    assert_eq!(names.take(), "c");
    assert_eq!(names.take(), "d");
    // `do`, `if`, `in` are reserved and cannot be handed out.
    let none = BTreeSet::new();
    let mut all = Names::locals(&none);
    let generated: BTreeSet<String> = (0..4000).map(|_| all.take()).collect();
    for word in ["do", "if", "in", "let", "new", "var", "for", "try"] {
        assert!(!generated.contains(word), "handed out `{word}`");
    }
}

#[test]
fn the_scanner_skips_strings_comments_and_properties() {
    let mut seen = Vec::new();
    for_each_ident(
        r#"// alpha
let beta = obj.gamma + "delta" + 0x1f + eps;
"#,
        |_, ident| seen.push(ident.to_owned()),
    );
    assert_eq!(seen, ["let", "beta", "obj", "eps"]);
}

#[test]
fn the_scanner_reads_an_object_key_as_a_property() {
    let mut code = Vec::new();
    let mut properties = Vec::new();
    for_each_ident_kind(
        "f({ exp: exp, mant: d.mant }, exp);",
        |_, ident, kind| match kind {
            IdentKind::Code => code.push(ident.to_owned()),
            IdentKind::Property => properties.push(ident.to_owned()),
        },
    );
    // The two `exp`s in value position are names; the one before the `:` is a key.
    assert_eq!(code, ["f", "exp", "d", "exp"]);
    assert_eq!(properties, ["exp", "mant", "mant"]);
}

#[test]
fn an_item_sharing_a_name_with_a_field_keeps_it() {
    // `compiler_builtins` exports `exp`, and `core`'s float formatter reads a `Decoded::exp`.
    // Renaming the item would rewrite the field with it, and every read would answer
    // `undefined` — so the item keeps its name and only the other one shortens.
    let item = |name: &str, js: &str| LinkItem {
        name: mires_object::item::JsName::new(name.to_owned()),
        kind: mires_object::item::ItemKind::Fn,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: mires_object::item::Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: mires_object::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let items = [
        item("exp", "function exp(x) { return x; }\n"),
        item("helper", "function helper(d) { return { exp: d.exp }; }\n"),
    ];
    let refs: Vec<&LinkItem> = items.iter().collect();
    let program: String = items.iter().map(|item| item.js.clone()).collect();
    let out = apply_renames(&program, &item_renames(&program, &refs));
    assert!(out.contains("function exp(x)"), "`exp` was renamed:\n{out}");
    assert!(
        out.contains("{ exp: d.exp }"),
        "the field was rewritten:\n{out}"
    );
    assert!(
        !out.contains("function helper"),
        "`helper` was not renamed:\n{out}"
    );
}

/// A split program is several files printed out of one item set, so the map is computed over
/// the concatenation and applied to each file. What must hold is that a name defined in one
/// file and imported by another comes out spelled the same way in both, which is what the
/// import clause being ordinary text buys.
#[test]
fn one_map_spells_a_shared_name_the_same_way_in_every_file() {
    let item = |name: &str, js: &str| LinkItem {
        name: mires_object::item::JsName::new(name.to_owned()),
        kind: mires_object::item::ItemKind::Fn,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: mires_object::item::Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: mires_object::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let items = [
        item("shared$h0", "function shared$h0(x) { return x + 1; }\n"),
        item(
            "island_a$h0",
            "function island_a$h0() { return shared$h0(1); }\n",
        ),
        item(
            "island_b$h0",
            "function island_b$h0() { return shared$h0(2); }\n",
        ),
        item(
            "$chunk$shared",
            "import { shared$h0 } from \"./shared.js\";\n",
        ),
    ];
    let refs: Vec<&LinkItem> = items.iter().collect();
    let shared_file = items[0].js.clone();
    let island_file = format!("{}{}", items[3].js, items[1].js);
    let corpus = format!("{shared_file}{island_file}");

    let renames = item_renames(&corpus, &refs);
    let short = renames
        .get("shared$h0")
        .expect("the shared item was renamed")
        .clone();
    let shared_out = apply_renames(&shared_file, &renames);
    let island_out = apply_renames(&island_file, &renames);

    assert!(
        shared_out.contains(&format!("function {short}(")),
        "the definition:\n{shared_out}"
    );
    assert!(
        island_out.contains(&format!("import {{ {short} }} from \"./shared.js\"")),
        "the import:\n{island_out}"
    );
    assert!(
        island_out.contains(&format!("return {short}(1)")),
        "the call:\n{island_out}"
    );
}

/// An enum variant's name is a string literal in the emitted program (`value::EnumRepr`), and a
/// variant may be called anything a Rust identifier may. Both renaming passes have to leave it
/// alone, or a `switch` would compare a tag against a name the constructor no longer builds.
#[test]
fn a_variant_tag_string_is_never_renamed() {
    let item = |name: &str, js: &str| LinkItem {
        name: mires_object::item::JsName::new(name.to_owned()),
        kind: mires_object::item::ItemKind::Fn,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: mires_object::item::Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: mires_object::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    // An item named exactly like a variant, so that a pass that did not skip strings would
    // rewrite the tag with it.
    let items = [
        item("Some", "function Some(x) { return x; }\n"),
        item(
            "read",
            "function read(o) { return o.TAG === \"Some\" ? o._0 : Some(0); }\n",
        ),
    ];
    let refs: Vec<&LinkItem> = items.iter().collect();
    let program: String = items.iter().map(|item| item.js.clone()).collect();
    let out = apply_renames(&program, &item_renames(&program, &refs));
    assert!(
        out.contains(r#"o.TAG === "Some""#),
        "a tag was rewritten:\n{out}"
    );

    // The local pass renames the AST, where a tag is a string and `TAG` an object key.
    let mut decl = jsast::function(
        "build$h0",
        vec!["payload".into()],
        vec![jsast::ret(jsast::object(vec![
            ("TAG".to_owned(), jsast::string("Some")),
            ("_0".to_owned(), jsast::id("payload")),
        ]))],
    );
    shorten_locals_in(&mut decl);
    let text = jsast::stmt_to_string(&decl);
    assert!(text.contains(r#"TAG: "Some""#), "the tag moved:\n{text}");
    assert!(
        !text.contains("payload"),
        "the parameter was not renamed:\n{text}"
    );
}

#[test]
fn the_scanner_survives_escapes_and_slashes() {
    let mut seen = Vec::new();
    for_each_ident(r#"a = "x\"b" / c; d = "e"; // f"#, |_, ident| {
        seen.push(ident.to_owned())
    });
    assert_eq!(seen, ["a", "c", "d"]);
}

#[test]
fn locals_are_renamed_and_free_names_are_not() {
    // function f$h0(acc, n) { let t = acc; return __rt.add(t, n); }
    let mut decl = jsast::function(
        "f$h0",
        vec!["acc".into(), "n".into()],
        vec![
            jsast::let_("t", jsast::id("acc")),
            jsast::ret(jsast::rt_call("add", vec![jsast::id("t"), jsast::id("n")])),
        ],
    );
    shorten_locals_in(&mut decl);
    assert_eq!(
        jsast::stmt_to_string(&decl),
        "function f$h0(a, b) {\n  let c = a;\n  return __rt.add(c, b);\n}\n"
    );
}

#[test]
fn item_renaming_rebases_source_map_columns() {
    let program = "function long$h0(){let x=\"😀\";return long$h0()}\n";
    let second = program.rfind("long$h0").unwrap();
    let second_start = program[..second].encode_utf16().count() as u32;
    let second_end = second_start + "long$h0".encode_utf16().count() as u32;
    let map = ItemMap {
        sources: vec!["source.rs".to_owned()],
        names: vec!["crate::long".to_owned()],
        segments: vec![
            mires_object::item::MapSegment {
                line: 0,
                col: second_start,
                source: 0,
                src_line: 1,
                src_col: 0,
                name: Some(0),
            },
            mires_object::item::MapSegment {
                line: 0,
                col: second_end,
                source: 0,
                src_line: 1,
                src_col: 0,
                name: None,
            },
        ],
    };
    let renames = BTreeMap::from([("long$h0".to_owned(), "$a".to_owned())]);

    let (renamed, map) = apply_renames_mapped(program, &map, &renames);
    let renamed_second = renamed.rfind("$a").unwrap();
    let expected_start = renamed[..renamed_second].encode_utf16().count() as u32;

    assert_eq!(renamed, "function $a(){let x=\"😀\";return $a()}\n");
    assert_eq!(map.segments[0].col, expected_start);
    assert_eq!(map.segments[1].col, expected_start + 2);
    assert_eq!(map.names, ["crate::long"]);
}

#[test]
fn local_renaming_moves_source_map_name_keys() {
    let mut decl = jsast::function(
        "f$h0",
        vec!["payload".into()],
        vec![jsast::ret(jsast::id("payload"))],
    );
    let renames = shorten_locals_in(&mut decl);
    let mut names = vec![("payload".to_owned(), "payload".to_owned())];

    rename_source_names(&mut names, &renames);

    assert_eq!(names, [("a".to_owned(), "payload".to_owned())]);
}

#[test]
fn a_local_never_takes_a_name_the_body_already_mentions() {
    // `a` is a free identifier here (an item this function calls), so no local may become `a`.
    let mut decl = jsast::function(
        "f$h0",
        vec!["x".into()],
        vec![jsast::ret(jsast::call(
            jsast::id("a"),
            vec![jsast::id("x")],
        ))],
    );
    shorten_locals_in(&mut decl);
    assert_eq!(
        jsast::stmt_to_string(&decl),
        "function f$h0(b) {\n  return a(b);\n}\n"
    );
}

#[test]
fn labels_get_their_own_namespace() {
    let mut decl = jsast::function(
        "f$h0",
        vec!["x".into()],
        vec![jsast::loop_forever(
            "bb0",
            vec![jsast::Stmt::Break(Some("bb0".into()))],
        )],
    );
    shorten_locals_in(&mut decl);
    // The parameter took `a`; the label starts the alphabet again and takes `a` too.
    assert_eq!(
        jsast::stmt_to_string(&decl),
        "function f$h0(a) {\n  a: for (;;) {\n    break a;\n  }\n}\n"
    );
}

#[test]
fn a_raw_expr_stops_the_renaming_of_its_item() {
    let mut decl = jsast::function(
        "f$h0",
        vec!["x".into()],
        vec![jsast::ret(jsast::raw_expr("x"))],
    );
    let before = jsast::stmt_to_string(&decl);
    shorten_locals_in(&mut decl);
    assert_eq!(jsast::stmt_to_string(&decl), before);
}

#[test]
fn the_hottest_name_gets_the_shortest() {
    // Three locals, used 1, 5 and 2 times. Parameters come first regardless.
    let body = vec![
        jsast::let_("cold", jsast::num(0)),
        jsast::let_("hot", jsast::num(0)),
        jsast::let_("warm", jsast::num(0)),
        jsast::expr_stmt(jsast::assign(
            AssignTarget::ident("hot"),
            jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("warm")),
            ),
        )),
    ];
    let mut decl = jsast::function("f$h0", vec!["p".into()], body);
    shorten_locals_in(&mut decl);
    let text = jsast::stmt_to_string(&decl);
    assert!(text.starts_with("function f$h0(a) {"), "{text}");
    assert!(
        text.contains("let d = 0;\n  let b = 0;\n  let c = 0;"),
        "{text}"
    );
}

#[test]
fn shorten_locals_respects_explicit_minify_mode() {
    let make_decl = || {
        (
            jsast::function(
                "f$h0",
                vec!["payload".into()],
                vec![jsast::ret(jsast::id("payload"))],
            ),
            vec![("payload".to_owned(), "payload".to_owned())],
        )
    };

    let (mut off_decl, mut off_names) = make_decl();
    shorten_locals_decl(&mut off_decl, &mut off_names, MinifyMode::Off);
    assert_eq!(
        jsast::stmt_to_string(&off_decl),
        "function f$h0(payload) {\n  return payload;\n}\n"
    );
    assert_eq!(off_names, [("payload".to_owned(), "payload".to_owned())]);

    for mode in [MinifyMode::Locals, MinifyMode::All] {
        let (mut on_decl, mut on_names) = make_decl();
        shorten_locals_decl(&mut on_decl, &mut on_names, mode);
        assert_eq!(
            jsast::stmt_to_string(&on_decl),
            "function f$h0(a) {\n  return a;\n}\n"
        );
        assert_eq!(on_names, [("a".to_owned(), "payload".to_owned())]);
    }
}

#[test]
fn item_names_never_collide_with_inline_runtime_prefix() {
    let excluded = BTreeSet::new();
    let mut gen = Names::items(&excluded);
    for _ in 0..5_000 {
        let name = gen.take();
        assert!(
            !name.starts_with(RUNTIME_INLINE_PREFIX),
            "generated item name `{name}` collides with inline runtime prefix `{RUNTIME_INLINE_PREFIX}`"
        );
    }
}

#[test]
fn shorten_locals_len_delta_matches_clone_and_shorten() {
    let decl = jsast::function(
        "fn$h1",
        vec!["alpha_param".into(), "beta_param".into()],
        vec![
            jsast::lets(vec![
                ("long_counter".into(), Some(jsast::num(0.0))),
                ("accum_total".into(), Some(jsast::id("alpha_param"))),
            ]),
            jsast::loop_forever(
                "outer_loop",
                vec![
                    Stmt::If(
                        jsast::binary(
                            jsast::BinOp::Ge,
                            jsast::id("long_counter"),
                            jsast::id("beta_param"),
                        ),
                        vec![Stmt::Break(Some("outer_loop".into()))],
                        None,
                    ),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("accum_total"),
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::id("accum_total"),
                            jsast::id("long_counter"),
                        ),
                    )),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::ident("long_counter"),
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::id("long_counter"),
                            jsast::num(1.0),
                        ),
                    )),
                ],
            ),
            Stmt::TryCatch {
                body: vec![jsast::ret(jsast::id("accum_total"))],
                binding: "caught_err".into(),
                handler: vec![Stmt::Throw(jsast::id("caught_err"))],
            },
        ],
    );
    let raw = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Es2018,
    )
    .len() as isize;
    let delta =
        shorten_locals_len_delta(&decl, EcmaTarget::Es2018).expect("no ES2018 logical assign");
    let mut cloned = decl;
    shorten_locals_for_measurement(&mut cloned);
    let exact = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&cloned),
        jsast::Style::compact(),
        EcmaTarget::Es2018,
    )
    .len() as isize;
    assert_eq!(raw + delta, exact);
}

#[test]
fn shorten_locals_len_delta_matches_across_two_char_names_and_exclusions() {
    // 80 locals crosses the 53-entry 1-char boundary into 2-char names; include a free call
    // to `ab` so the two paths must skip the exact same 2-char identifier in little-endian order.
    let mut decls = Vec::new();
    let mut sum = jsast::call(jsast::id("ab"), Vec::new());
    for idx in 0..80 {
        let name = format!("local_var_{idx:02}");
        decls.push((name.clone(), Some(jsast::num(idx as f64))));
        sum = jsast::binary(jsast::BinOp::Add, sum, jsast::id(name));
    }
    let decl = jsast::function("many$h1", vec![], vec![jsast::lets(decls), jsast::ret(sum)]);
    let raw = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    )
    .len() as isize;
    let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");
    let mut cloned = decl;
    shorten_locals_for_measurement(&mut cloned);
    let exact = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&cloned),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    )
    .len() as isize;
    assert_eq!(raw + delta, exact);
}

#[test]
fn uninitialized_lets_sort_canonically_while_preserving_init_order() {
    // Verify `cmp_canonical_ident` matches `nth_name_into` strictly across 1- and 2-char names.
    let generated = names(400);
    for window in generated.windows(2) {
        assert_eq!(
            cmp_canonical_ident(&window[0], &window[1]),
            std::cmp::Ordering::Less,
            "canonical order mismatch between `{}` and `{}`",
            window[0],
            window[1]
        );
    }

    // Mix uninitialized runs with side-effecting initializers inside `Stmt::Lets` and
    // adjacent uninitialized `Stmt::Let` statements.
    // Frequencies (descending): `hot` (5) -> `b`, `warm` (4) -> `c`, `mid` (3) -> `d`,
    // `cool` (2) -> `e`, `first_init` (2) -> `f`, `second_init` (2) -> `g`, `cold` (1) -> `h`,
    // `tail_b` (1) -> `i`, `tail_a` (1) -> `j` (param `p` -> `a`).
    let mut decl = jsast::function(
        "sort_lets$h0",
        vec!["p".into()],
        vec![
            jsast::lets(vec![
                ("cold".into(), None),
                ("hot".into(), None),
                ("cool".into(), None),
                (
                    "first_init".into(),
                    Some(jsast::call(jsast::id("side1"), vec![jsast::id("p")])),
                ),
                (
                    "second_init".into(),
                    Some(jsast::call(
                        jsast::id("side2"),
                        vec![jsast::id("first_init")],
                    )),
                ),
                ("mid".into(), None),
                ("warm".into(), None),
            ]),
            Stmt::Let("tail_b".into(), None),
            Stmt::Let("tail_a".into(), None),
            jsast::ret(jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                    jsast::binary(jsast::BinOp::Add, jsast::id("hot"), jsast::id("hot")),
                ),
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(jsast::BinOp::Add, jsast::id("warm"), jsast::id("warm")),
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::id("warm"),
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::binary(jsast::BinOp::Add, jsast::id("mid"), jsast::id("mid")),
                            jsast::binary(
                                jsast::BinOp::Add,
                                jsast::id("cool"),
                                jsast::id("second_init"),
                            ),
                        ),
                    ),
                ),
            )),
        ],
    );
    let raw_len = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    )
    .len() as isize;
    let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");

    shorten_locals_in(&mut decl);
    let compact = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    );
    // Contiguous uninitialized runs before and after the initializers are sorted (`b,e,h` and
    // `c,d`), while `side1(a)` strictly precedes `side2(...)` in evaluation order, and adjacent
    // uninitialized `Stmt::Let` statements are sorted (`let i;let j`).
    assert!(
        compact.contains("let b,e,h,f=side1(a),g=side2(f),c,d;let i;let j;"),
        "unexpected canonical let ordering:\n{compact}"
    );
    assert_eq!(raw_len + delta, compact.len() as isize);
}

#[test]
fn es2020_emits_bigint_literals_and_lowers_logical_assignments() {
    let decl = jsast::function(
        "es2020_case$h0",
        vec!["flag_input".into()],
        vec![
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Or,
                jsast::AssignTarget::ident("flag_input"),
                jsast::bigint(0u32),
            )),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::And,
                jsast::AssignTarget::ident("flag_input"),
                jsast::bigint(42u32),
            )),
            jsast::ret(jsast::id("flag_input")),
        ],
    );

    let es2018 = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Es2018,
    );
    let es2020 = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Es2020,
    );
    let latest = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&decl),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    );

    assert!(
        es2018.contains("BigInt(\"0\")") && !es2018.contains("0n"),
        "{es2018}"
    );
    assert!(
        !es2018.contains("||=") && !es2018.contains("&&="),
        "{es2018}"
    );

    assert!(es2020.contains("0n") && es2020.contains("42n"), "{es2020}");
    assert!(!es2020.contains("BigInt("), "{es2020}");
    assert!(
        !es2020.contains("||=") && !es2020.contains("&&="),
        "{es2020}"
    );

    assert!(
        latest.contains("||=0n") && latest.contains("&&=42n"),
        "{latest}"
    );

    // Both ES2018 and ES2020 lower `&&=`/`||=` (duplicating the LHS), so
    // `shorten_locals_len_delta` must bail out to `None` while `Latest` returns `Some`.
    assert_eq!(shorten_locals_len_delta(&decl, EcmaTarget::Es2018), None);
    assert_eq!(shorten_locals_len_delta(&decl, EcmaTarget::Es2020), None);
    assert!(shorten_locals_len_delta(&decl, EcmaTarget::Latest).is_some());

    // Without logical assignments, `Es2020` computes the exact delta directly.
    let pure_bigint = jsast::function(
        "pure_bi$h0",
        vec!["long_param_name".into()],
        vec![jsast::ret(jsast::binary(
            jsast::BinOp::Add,
            jsast::id("long_param_name"),
            jsast::bigint(0u32),
        ))],
    );
    let raw_len = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&pure_bigint),
        jsast::Style::compact(),
        EcmaTarget::Es2020,
    )
    .len() as isize;
    let delta = shorten_locals_len_delta(&pure_bigint, EcmaTarget::Es2020).expect("delta");
    let mut cloned = pure_bigint;
    shorten_locals_for_measurement(&mut cloned);
    let exact = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&cloned),
        jsast::Style::compact(),
        EcmaTarget::Es2020,
    )
    .len() as isize;
    assert_eq!(raw_len + delta, exact);
}

#[test]
fn single_pass_fragment_scan_matches_three_pass_reference_on_collisions() {
    // Reference 3-pass implementation mirroring the pre-optimization algorithm verbatim.
    fn reference_item_renames(corpus: &str, items: &[&LinkItem]) -> BTreeMap<String, String> {
        let mut renamable: BTreeSet<String> = BTreeSet::new();
        let mut kept: BTreeSet<String> = BTreeSet::new();
        for item in items {
            let name = item.name.as_str().to_owned();
            if item.linkage.fixed_name().is_some() {
                kept.insert(name);
            } else {
                renamable.insert(name);
            }
        }
        if renamable.is_empty() {
            return BTreeMap::new();
        }
        let mut properties: BTreeSet<&str> = BTreeSet::new();
        for_each_ident_kind(corpus, |_, ident, kind| {
            if kind == IdentKind::Property {
                properties.insert(ident);
            }
        });
        renamable.retain(|name| !properties.contains(name.as_str()));
        if renamable.is_empty() {
            return BTreeMap::new();
        }
        for_each_ident(corpus, |_, ident| {
            if ident.starts_with('$') && !renamable.contains(ident) {
                kept.insert(ident.to_owned());
            }
        });
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for_each_ident(corpus, |_, ident| {
            if renamable.contains(ident) {
                *counts.entry(ident).or_default() += 1;
            }
        });
        let mut order: Vec<(&str, usize)> = counts.into_iter().collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let mut names = Names::items(&kept);
        order
            .into_iter()
            .map(|(name, _)| (name.to_owned(), names.take()))
            .collect()
    }

    let mk_item = |name: &str, js: &str, fixed: bool| LinkItem {
        name: mires_object::item::JsName::new(name.to_owned()),
        kind: mires_object::item::ItemKind::Fn,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: if fixed {
            mires_object::item::Linkage::exported(mires_object::item::JsName::new(name.to_owned()))
        } else {
            mires_object::item::Linkage::internal()
        },
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: mires_object::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };

    // Exercises:
    // - ordinary property collision (`exp` in `{ exp: exp }` and `d.exp`);
    // - `$`-prefixed item colliding with a property (`$a` is declared in item 0 and read as
    //   `obj.$a` in item 3 -> excluded from renamable AND reserved in `kept` so no other item
    //   receives `$a`!);
    // - `$`-prefixed non-item local (`$b`) reserving `$b`;
    // - `$`-prefixed item (`$only_prop`) that appears ONLY as a property (never in code);
    // - fixed-name export (`entry`);
    // - zero-occurrence item (`ghost$h9`).
    let items = [
        mk_item("$a", "function $a(x) { return x + 1; }\n", false),
        mk_item("exp", "function exp(x) { return x; }\n", false),
        mk_item(
            "hot$h1",
            "function hot$h1(x) { return exp(x) + $a(x); }\n",
            false,
        ),
        mk_item(
            "warm$h2",
            "function warm$h2(obj) { let $b = 1; return hot$h1(obj.$a) + hot$h1(obj?.$only_prop) + { exp: exp, k: obj.exp }.exp + $b; }\n",
            false,
        ),
        mk_item("$only_prop", "", false),
        mk_item("ghost$h9", "", false),
        mk_item(
            "entry",
            "function entry(x) { return warm$h2(x) + hot$h1(x) + \"hot$h1\"; }\n",
            true,
        ),
    ];
    let refs: Vec<&LinkItem> = items.iter().collect();
    let corpus: String = items.iter().map(|it| it.js.as_str()).collect();

    let expected = reference_item_renames(&corpus, &refs);
    let single_corpus = item_renames(&corpus, &refs);
    assert_eq!(single_corpus, expected);

    let renamable: BTreeSet<&str> = items
        .iter()
        .filter(|it| it.linkage.fixed_name().is_none())
        .map(|it| it.name.as_str())
        .collect();
    let kept: BTreeSet<&str> = items
        .iter()
        .filter(|it| it.linkage.fixed_name().is_some())
        .map(|it| it.name.as_str())
        .collect();
    let scans: Vec<ItemRenameScan<'_>> = items
        .iter()
        .map(|it| scan_js_for_renames(&it.js, |id| renamable.contains(id)))
        .collect();
    let split_result = finalize_item_renames(renamable, kept, scans);
    assert_eq!(split_result, expected);
    assert!(!split_result.contains_key("exp"));
    assert!(!split_result.contains_key("$a"));
    assert!(!split_result.contains_key("$only_prop"));
    assert!(!split_result.contains_key("ghost$h9"));
    assert_eq!(split_result["hot$h1"], "$c");
    assert_eq!(split_result["warm$h2"], "$d");
}

#[test]
fn apply_renames_mapped_with_matches_empty_and_multiline_utf16_maps() {
    let program = "function alpha$h0(x){\n  const s=\"😀\";\n  return alpha$h0(x)+beta$h1(s)+obj.alpha$h0;\n}\n";
    let renames = BTreeMap::from([
        ("alpha$h0".to_owned(), "$a".to_owned()),
        ("beta$h1".to_owned(), "$b".to_owned()),
    ]);

    // Empty source map takes the byte-slice fast path without UTF-16 position scanning.
    let empty_map = ItemMap::default();
    let (fast_js, fast_map) = apply_renames_mapped_with(program, &empty_map, |id| {
        renames.get(id).map(String::as_str)
    });
    assert_eq!(fast_js, apply_renames(program, &renames));
    assert_eq!(fast_map, empty_map);

    // Non-empty multi-line + emoji source map matches exact UTF-16 rebased columns.
    let line2 = program.lines().nth(2).unwrap();
    let col_alpha = line2.find("alpha$h0").unwrap() as u32;
    let col_beta = line2.find("beta$h1").unwrap() as u32;
    let col_prop = line2.find("obj.alpha$h0").unwrap() as u32;
    let seg = |line, col| mires_object::item::MapSegment {
        line,
        col,
        source: 0,
        src_line: line,
        src_col: col,
        name: Some(0),
    };
    let map = ItemMap {
        sources: vec!["src/lib.rs".to_owned()],
        names: vec!["alpha".to_owned()],
        segments: vec![
            seg(0, 9),
            seg(1, 8),
            seg(2, col_alpha),
            seg(2, col_beta),
            seg(2, col_prop),
        ],
    };
    let (mapped_js, mapped) = apply_renames_mapped(program, &map, &renames);
    let (mapped_with_js, mapped_with) =
        apply_renames_mapped_with(program, &map, |id| renames.get(id).map(String::as_str));
    assert_eq!(mapped_js, fast_js);
    assert_eq!(mapped_with_js, mapped_js);
    assert_eq!(mapped_with, mapped);

    let out_line2 = mapped_js.lines().nth(2).unwrap();
    assert!(out_line2[mapped.segments[2].col as usize..].starts_with("$a(x)"));
    assert!(out_line2[mapped.segments[3].col as usize..].starts_with("$b(s)"));
    assert!(out_line2[mapped.segments[4].col as usize..].starts_with("obj.alpha$h0"));
}

#[test]
fn fast_ident_scanners_match_jslex_lexer_exhaustively() {
    let deep_parens = format!(
        "{}x{}/y + if ({}c{}) /re/g.test(z)",
        "(".repeat(70),
        ")".repeat(70),
        "(".repeat(68),
        ")".repeat(68)
    );
    let cases = [
        // No-slash cases (plus leading ASCII `//` comments)
        "function f$h0(a,b){let c=a?.b+a?.5+a??.5+a??.foo+0x1f+0b101n+0o77+1e-5+1..toString()+...xs;return{k:c,m : 1,n::2,o};}",
        "\n// crate::mod::item\n// second header\nfunction g$h1(x){return \"hello\\n\\\"😀\\\"\" + 'it\\'s' + π + \\u0061 + \\u{62};}\n",
        "{ trailing_key",
        "let x = { a\u{00a0}: 1, b\u{2028}: 2 };",
        // Slash cases: comments, division, regexes, control headers, `#`, `++`/`--`
        "function s$h0(a,b){/* block */let c=a/b;c/=2;return /abc[\\/]/gi.test(s)+a++/b+a+++b;}",
        "if (cond) /re/u.exec(x); while ((a + b) / c) /re2/g; obj.return / x; this.#return / y;",
        "function c$h0(){return { a /* mid */ : a, b // eol\n : b, c :: c };}",
        "// unicode sep\u{2028}after_sep(x);",
        "a = \"x\\\"b\" / c; d = \"e/f\"; // f",
        &deep_parens,
        // Template literal fallback
        "function t$h0(x){return `a ${x + /re/g} ${ { k: x } }`; }",
    ];
    for case in cases {
        let mut fast = Vec::new();
        for_each_ident_kind(case, |at, ident, kind| fast.push((at, ident, kind)));
        let mut reference = Vec::new();
        for_each_ident_kind_lexer(case, &mut |at, ident, kind| {
            reference.push((at, ident, kind))
        });
        assert_eq!(fast, reference, "scanner mismatch on:\n{case}");
    }
}

#[test]
fn local_and_item_name_generators_match_reference_across_3char_boundary() {
    // Locals across 1-, 2-, and 3-char boundaries (4,000 names).
    let excluded_list = ["a", "_", "aa", "ab", "_a", "aaa", "aab", "Math", "__rt"];
    let excluded: BTreeSet<String> = excluded_list.iter().map(|s| (*s).to_owned()).collect();
    let mut ref_locals = Names::locals(&excluded);
    let mut collect = Collect::default();
    for &name in &excluded_list {
        collect.used(name);
    }
    let mut fast_locals = LocalNameGen::from_collect(&collect, Some("own_fn"));
    for idx in 0..4_000 {
        let expected = ref_locals.take();
        let got = fast_locals
            .next_name(Some(&collect), Some("own_fn"))
            .as_str()
            .to_owned();
        assert_eq!(got, expected, "local name mismatch at index {idx}");
    }

    // Items across 1-, 2-, and 3-char boundaries (10,000 names).
    let kept_list = ["$a", "$b", "$aa", "$ab", "$aaa", "$_a", "plain_export"];
    let kept: BTreeSet<String> = kept_list.iter().map(|s| (*s).to_owned()).collect();
    let mut ref_items = Names::items(&kept);
    let mut kept_dollar = StrSet::default();
    for &name in &kept_list {
        if name.starts_with('$') {
            kept_dollar.insert(name);
        }
    }
    let mut next = 0usize;
    for idx in 0..10_000 {
        let expected = ref_items.take();
        let got = next_item_name_fast(&mut next, &kept_dollar)
            .as_str()
            .to_owned();
        assert_eq!(got, expected, "item name mismatch at index {idx}");
    }
}

#[test]
fn shorten_locals_handles_zero_locals_catch_collision_and_let_before_arrow_param() {
    // 1. Zero declared locals / module const without arrows is a clean no-op.
    let mut no_locals = jsast::function(
        "empty$h0",
        vec![],
        vec![jsast::ret(jsast::call(jsast::id("other$h1"), vec![]))],
    );
    let before = jsast::stmt_to_string(&no_locals);
    shorten_locals_for_measurement(&mut no_locals);
    assert_eq!(jsast::stmt_to_string(&no_locals), before);
    assert_eq!(
        shorten_locals_len_delta(&no_locals, EcmaTarget::Latest),
        Some(0)
    );

    // 2. `let x = 1; const f = (x) => x;` keeps `x` out of `params` (first declared as `let`).
    let mut let_then_arrow = jsast::function(
        "lta$h0",
        vec!["p0".into()],
        vec![
            jsast::let_("x", jsast::num(1.0)),
            jsast::const_(
                "cb",
                Expr::Arrow(
                    vec!["x".into()],
                    jsast::ArrowBody::Expr(Box::new(jsast::id("x"))),
                ),
            ),
            jsast::ret(jsast::call(jsast::id("cb"), vec![jsast::id("p0")])),
        ],
    );
    shorten_locals_for_measurement(&mut let_then_arrow);
    // `p0` -> `a` (param), `x` (count 3) -> `b`, `cb` (count 2) -> `c`.
    assert_eq!(
        jsast::stmt_to_string(&let_then_arrow),
        "function lta$h0(a) {\n  let b = 1;\n  const c = (b) => b;\n  return c(a);\n}\n"
    );

    // 3. Catch binding colliding with a parameter leaves `err` unrenamed while consuming a slot.
    let mut catch_param = jsast::function(
        "cp$h0",
        vec!["err".into(), "other".into()],
        vec![Stmt::TryCatch {
            body: vec![jsast::ret(jsast::id("other"))],
            binding: "err".into(),
            handler: vec![Stmt::Throw(jsast::id("err"))],
        }],
    );
    shorten_locals_for_measurement(&mut catch_param);
    // `err` consumes slot 0 (`a`), skipped because catch binding; `other` gets slot 1 (`b`).
    assert!(
        jsast::stmt_to_string(&catch_param).contains("function cp$h0(err, b)"),
        "{}",
        jsast::stmt_to_string(&catch_param)
    );

    // 4. Already-canonical uninitialized `let`s still sort canonically.
    let mut canonical_uninit = jsast::function(
        "cu$h0",
        vec![],
        vec![
            Stmt::Let("b".into(), None),
            Stmt::Let("a".into(), None),
            jsast::ret(jsast::binary(
                jsast::BinOp::Add,
                jsast::id("a"),
                jsast::id("a"),
            )),
        ],
    );
    shorten_locals_for_measurement(&mut canonical_uninit);
    assert_eq!(
        jsast::stmt_to_string(&canonical_uninit),
        "function cu$h0() {\n  let a;\n  let b;\n  return a + a;\n}\n"
    );
}

#[test]
fn item_rename_scan_merge_and_eq_are_order_independent() {
    let names: Vec<String> = (0..40).map(|i| format!("sym_{i:02}$h{i:016x}")).collect();
    let js_a: String = names[..25]
        .iter()
        .map(|n| format!("function {n}(){{return {n}();}}\n"))
        .collect();
    let js_b: String = names[15..]
        .iter()
        .map(|n| format!("function {n}(){{return {n}();}}\n"))
        .collect();
    let set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    let mut ab = scan_js_for_renames(&js_a, |id| set.contains(id));
    ab.merge(scan_js_for_renames(&js_b, |id| set.contains(id)));
    let mut ba = scan_js_for_renames(&js_b, |id| set.contains(id));
    ba.merge(scan_js_for_renames(&js_a, |id| set.contains(id)));
    assert_eq!(ab, ba);
}

#[test]
fn apply_renames_and_noinline_annotates_only_direct_call_sites_and_rebases_maps() {
    let js = "function helper_long(x){for(let i=0;i<x;i++){}return x;}\n\
              function entry(v){const a=helper_long(v);const b=/*#__NOINLINE__*/helper_long(v);const c=new helper_long(v);return a+b+c;}\n";
    assert!(js_contains_loop_keyword(js));
    assert!(!js_contains_loop_keyword(
        "function plain(){return \"for while do\";}"
    ));
    let map = ItemMap {
        sources: vec!["src/lib.rs".to_owned()],
        names: Vec::new(),
        segments: vec![mires_object::item::MapSegment {
            line: 1,
            col: 41, // `;const b=...`
            source: 0,
            src_line: 1,
            src_col: 0,
            name: None,
        }],
    };
    let (out, rebased) = apply_renames_and_noinline_mapped_with(
        js,
        &map,
        |id| (id == "helper_long").then_some("$a"),
        |id| id == "helper_long",
    );
    assert!(out.starts_with("function $a(x){"), "{out}");
    assert!(out.contains("const a=/*#__NOINLINE__*/$a(v);"), "{out}");
    assert!(out.contains("const b=/*#__NOINLINE__*/$a(v);"), "{out}");
    assert!(!out.contains("/*#__NOINLINE__*//*#__NOINLINE__*/"), "{out}");
    assert!(out.contains("const c=new $a(v);"), "{out}");
    // Line 1: `helper_long` (11) -> `/*#__NOINLINE__*/$a` (19): +8 cols before col 41 -> 49.
    assert_eq!(rebased.segments[0].col, 49);
}
