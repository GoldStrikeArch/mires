use super::*;
use mires_marker_abi::export::{
    ClassExportOp, ExportSchemaWire, RenameRule, EXPORT_SCHEMA_CONST_NAME,
};

fn expand_str(attr: &str, item: &str) -> Result<String, String> {
    let attr_ts: TokenStream = attr.parse().expect("attr tokens parse");
    let item_ts: TokenStream = item.parse().expect("item tokens parse");
    expand_export(attr_ts, item_ts)
        .map(|tokens| tokens.to_string())
        .map_err(|err| err.to_string())
}

#[test]
fn async_fn_emits_typed_promise_and_out_section() {
    let expanded = expand_str(
        "",
        "pub async fn fetch_count(url: &str, retries: u32) -> u32 { let _ = (url, retries); 1 }",
    )
    .unwrap();
    assert!(expanded.contains("pub async fn fetch_count"), "{expanded}");
    assert!(
        expanded.contains(r#"unsafe (link_section = "mires.export.out.v1")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (export_name = "fetchCount")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (link_section = "mires.export.v1")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("url : :: mires :: __export :: String"),
        "{expanded}"
    );
    assert!(expanded.contains("url . as_str ()"), "{expanded}");
    assert!(
        expanded.contains("-> :: mires :: __export :: TypedPromise < u32 >"),
        "{expanded}"
    );
    assert!(
        expanded.contains(":: mires :: __export :: TypedPromise :: from_raw_future"),
        "{expanded}"
    );
    assert!(
        expanded.contains(":: core :: mem :: ManuallyDrop :: new (value)"),
        "{expanded}"
    );
}

#[test]
fn async_fn_handles_unit_result_static_str_name_and_crate_override() {
    let unit_expanded = expand_str(r#"name = "pingNow""#, "pub async fn ping() {}").unwrap();
    assert!(
        unit_expanded.contains(r#"unsafe (export_name = "pingNow")"#),
        "{unit_expanded}"
    );
    assert!(
        unit_expanded.contains("TypedPromise < () >"),
        "{unit_expanded}"
    );

    let res_expanded = expand_str(
        r#"name = "loadUser", crate = mires_js"#,
        "pub async fn load(tag: &'static str, scores: HashMap<String, i32>) -> Result<String, JsError> { todo!() }",
    )
    .unwrap();
    assert!(
        res_expanded.contains("tag : & 'static str"),
        "{res_expanded}"
    );
    assert!(
        res_expanded.contains("scores : mires_js :: __export :: JsMapEntries < String , i32 >"),
        "{res_expanded}"
    );
    assert!(
        res_expanded
            .contains("-> mires_js :: __export :: TypedPromise < Result < String , JsError > >"),
        "{res_expanded}"
    );
}

#[test]
fn async_fn_rejects_raw_and_type_generics() {
    let raw_err = expand_str("raw", "pub async fn fetch() -> u32 { 0 }").unwrap_err();
    assert!(
        raw_err.contains("cannot be used on `async fn`"),
        "{raw_err}"
    );

    let gen_err = expand_str("", "pub async fn fetch<T>(x: T) -> T { x }").unwrap_err();
    assert!(gen_err.contains("generic"), "{gen_err}");
}

#[test]
fn sync_fn_with_hashmap_and_btreemap_emits_entry_carriers() {
    let expanded = expand_str(
        r#"name = "mergeMaps""#,
        "pub fn merge(a: std::collections::HashMap<String, i32>, b: alloc::collections::BTreeMap<String, u64>, scale: i32) -> i32 { 0 }",
    )
    .unwrap();
    assert!(expanded.contains("pub fn merge"), "{expanded}");
    assert!(
        expanded.contains(r#"unsafe (export_name = "mergeMaps")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("a : :: mires :: __export :: JsMapEntries < String , i32 >"),
        "{expanded}"
    );
    assert!(
        expanded.contains("b : :: mires :: __export :: JsBTreeMapEntries < String , u64 >"),
        "{expanded}"
    );
    assert!(expanded.contains("scale : i32"), "{expanded}");
    assert!(
        expanded.contains(":: core :: iter :: FromIterator :: from_iter (a . 0)"),
        "{expanded}"
    );
    assert!(
        expanded.contains(":: core :: iter :: FromIterator :: from_iter (b . 0)"),
        "{expanded}"
    );
}

#[test]
fn mutable_export_parameters_require_an_owned_value() {
    for sig in [
        "pub fn increment(v: &mut i32) {}",
        "pub async fn fill(v: (&mut [u8])) {}",
        "impl Counter { pub fn append(&mut self, v: &mut Vec<u8>) {} }",
    ] {
        let err = expand_str("", sig).unwrap_err();
        assert!(err.contains("take an owned value"), "{err}");
    }
    expand_str("raw", "pub fn increment(v: &mut i32) {}").unwrap();
    expand_str("", "impl Counter { pub fn increment(&mut self) {} }").unwrap();
}

#[test]
fn sync_fn_raw_or_three_arg_hashmap_skips_map_entry_carrier() {
    let raw = expand_str("raw", "pub fn take_raw(m: HashMap<String, i32>) {}").unwrap();
    assert!(!raw.contains("JsMapEntries"), "{raw}");
    assert!(raw.contains("m : HashMap < String , i32 >"), "{raw}");

    let custom = expand_str("", "pub fn custom(m: HashMap<String, i32, MyHasher>) {}").unwrap();
    assert!(!custom.contains("JsMapEntries"), "{custom}");
    assert!(
        custom.contains("m : HashMap < String , i32 , MyHasher >"),
        "{custom}"
    );

    // Host-backed `mires::collections::HashMap` / `HashSet` (including via `use mires::collections;
    // collections::HashMap`) must NOT be intercepted as `std` entry-vector carriers, whereas
    // `collections::BTreeMap` and parenthesized `(HashMap<K, V>)` still map cleanly.
    let host_map = expand_str(
        "",
        "pub fn take_host(m: mires::collections::HashMap<String, i32>, s: ::mires::collections::HashSet<String>, m2: collections::HashMap<String, i32>, s2: collections::HashSet<String>) {}",
    )
    .unwrap();
    assert!(!host_map.contains("JsMapEntries"), "{host_map}");
    assert!(!host_map.contains("JsSetEntries"), "{host_map}");

    let parens_and_btree = expand_str(
        "",
        "pub fn take_parens(m: (HashMap<String, i32>), b: collections::BTreeMap<String, i32>) -> (BTreeSet<String>) { todo!() }",
    )
    .unwrap();
    assert!(
        parens_and_btree.contains("JsMapEntries < String , i32 >"),
        "{parens_and_btree}"
    );
    assert!(
        parens_and_btree.contains("JsBTreeMapEntries < String , i32 >"),
        "{parens_and_btree}"
    );
    assert!(
        parens_and_btree.contains("JsBTreeSetEntries < String >"),
        "{parens_and_btree}"
    );

    // Top-level `&mut T` returns are rejected on marshaled sync and async exports, but allowed on `raw`.
    let sync_mut_ret = expand_str("", "pub fn bad() -> &'static mut i32 { todo!() }").unwrap_err();
    assert!(
        sync_mut_ret.contains("cannot return a mutable reference"),
        "{sync_mut_ret}"
    );
    let async_mut_ret = expand_str(
        "",
        "pub async fn bad_async() -> &'static mut i32 { todo!() }",
    )
    .unwrap_err();
    assert!(
        async_mut_ret.contains("cannot return a mutable reference"),
        "{async_mut_ret}"
    );
    let raw_mut_ret = expand_str("raw", "pub fn raw_ok() -> &'static mut i32 { todo!() }").unwrap();
    assert!(raw_mut_ret.contains("& 'static mut i32"), "{raw_mut_ret}");

    // `Option<HashMap<K, V>>` on `#[js_export]` uses `Option<JsMapEntries<K, V>>`, matching React props.
    let opt_map = expand_str(
        "",
        "pub fn take_opt(m: Option<std::collections::HashMap<String, i32>>) {}",
    )
    .unwrap();
    assert!(
        opt_map.contains("Option < :: mires :: __export :: JsMapEntries < String , i32 > >"),
        "{opt_map}"
    );
}

#[test]
fn struct_export_passes_through_and_rejects_raw() {
    let plain = expand_str("", "pub struct Counter { value: i32 }").unwrap();
    assert_eq!(plain, "pub struct Counter { value : i32 }");

    let renamed = expand_str(r#"name = "JsCounter""#, "pub struct Counter { value: i32 }").unwrap();
    assert!(
        renamed.contains("pub struct Counter { value : i32 }"),
        "{renamed}"
    );
    assert_eq!(
        extract_schema_const(&renamed),
        Some(ExportSchemaWire::Struct {
            js_name: Some("JsCounter".to_owned()),
            fields: Vec::new(),
            field_arg_names: Vec::new(),
        })
    );

    let err = expand_str("raw", "pub struct Counter;").unwrap_err();
    assert!(err.contains("cannot be used on `struct`"), "{err}");
}

#[test]
fn impl_export_emits_drop_ctor_methods_static_and_skips_private() {
    let expanded = expand_str(
        r#"name = "JsCounter", crate = mires_js"#,
        r#"
        impl Counter {
            pub fn new(start: i32) -> Self { Self { value: start } }
            pub fn from_checked(start: i32) -> Result<Self, JsError> { Ok(Self { value: start }) }
            #[js_export(name = "getValue")]
            pub fn value(&self) -> i32 { self.value }
            pub fn add(&mut self, delta: i32, weights: HashMap<String, i32>) -> i32 { self.value }
            pub fn into_inner(self) -> i32 { self.value }
            pub fn version() -> u32 { 1 }
            pub fn duplicate(&self) -> Self { Self { value: self.value } }
            fn private_helper(&self) -> i32 { self.value }
            pub(crate) fn crate_helper(&self) -> i32 { self.value }
        }
        "#,
    )
    .unwrap();

    // Method-level #[js_export] must be stripped from the emitted original impl.
    assert!(!expanded.contains("# [js_export"), "{expanded}");

    // Zero `class_handle` slab usage remains in generated wrappers.
    assert!(!expanded.contains("class_handle"), "{expanded}");

    // Destructor.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__drop")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(
            "fn __mires_cls_drop (__mires_ptr : mires_js :: __export :: HostBox < Counter >)"
        ),
        "{expanded}"
    );
    assert!(expanded.contains("__mires_ptr . drop_now ()"), "{expanded}");

    // Constructor `new` -> direct `HostBox::new`.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$new")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("-> mires_js :: __export :: HostBox < Counter >"),
        "{expanded}"
    );
    assert!(!expanded.contains("* mut Counter"), "{expanded}");
    assert!(
        expanded.contains("mires_js :: __export :: HostBox :: new (< Counter > :: new (start))"),
        "{expanded}"
    );

    // Static fallible constructor `from_checked` (camelCase by default).
    assert!(
        expanded.contains(
            r#"unsafe (export_name = "__mires_cls$JsCounter$__static_ctor$fromChecked")"#
        ),
        "{expanded}"
    );
    assert!(
        expanded.contains("-> Result < mires_js :: __export :: HostBox < Counter > , JsError >"),
        "{expanded}"
    );
    assert!(
        expanded.contains(":: core :: result :: Result :: map (< Counter > :: from_checked (start) , mires_js :: __export :: HostBox :: new)"),
        "{expanded}"
    );

    // Renamed `&self` method.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$getValue")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("__mires_ptr . with_ref (| __mires_self |"),
        "{expanded}"
    );

    // `&mut self` method with `HashMap` param.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$add")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("weights : mires_js :: __export :: JsMapEntries < String , i32 >"),
        "{expanded}"
    );
    assert!(
        expanded.contains("__mires_ptr . with_mut (| __mires_self |"),
        "{expanded}"
    );

    // Consuming `self` method (camelCase by default).
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__take$intoInner")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("let __mires_self = __mires_ptr . into_inner () ;"),
        "{expanded}"
    );

    // Static non-ctor method.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$__static$version")"#),
        "{expanded}"
    );

    // Instance method returning `Self` substitutes `Counter` out-of-impl.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$JsCounter$duplicate")"#),
        "{expanded}"
    );
    assert!(expanded.contains(") -> Counter {"), "{expanded}");

    // Private helpers are NOT exported.
    assert!(!expanded.contains("JsCounter$private_helper"), "{expanded}");
    assert!(!expanded.contains("JsCounter$crate_helper"), "{expanded}");
}

#[test]
fn impl_export_fallible_new_constructor() {
    let expanded = expand_str(
        "",
        "impl Parser { pub fn new(src: &str) -> Result<Self, JsError> { todo!() } }",
    )
    .unwrap();
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Parser$new")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("-> Result < :: mires :: __export :: HostBox < Parser > , JsError >"),
        "{expanded}"
    );
    assert!(!expanded.contains("* mut Parser"), "{expanded}");
    assert!(!expanded.contains("class_handle"), "{expanded}");
}

#[test]
fn impl_export_encodes_dollar_class_and_method_names_unambiguously() {
    use mires_marker_abi::export::parse_class_export;

    let expanded = expand_str(
        r#"name = "Foo$Bar""#,
        r#"
        impl Foo {
            pub fn new() -> Self { Self }
            #[js_export(name = "$get")]
            pub fn get(&self) -> i32 { 1 }
            #[js_export(name = "$take")]
            pub fn take(self) -> i32 { 2 }
            #[js_export(name = "$from")]
            pub fn from_seed() -> Self { Self }
            #[js_export(name = "$ver")]
            pub fn ver() -> u32 { 3 }
        }
        "#,
    )
    .unwrap();

    for (sym, expected_op) in [
        ("__mires_cls$7$Foo$Bar$__drop", ClassExportOp::Drop),
        ("__mires_cls$7$Foo$Bar$new", ClassExportOp::Ctor),
        ("__mires_cls$7$Foo$Bar$$get", ClassExportOp::Method("$get")),
        (
            "__mires_cls$7$Foo$Bar$__take$$take",
            ClassExportOp::ConsumingMethod("$take"),
        ),
        (
            "__mires_cls$7$Foo$Bar$__static_ctor$$from",
            ClassExportOp::StaticCtor("$from"),
        ),
        (
            "__mires_cls$7$Foo$Bar$__static$$ver",
            ClassExportOp::StaticMethod("$ver"),
        ),
    ] {
        let needle = format!(r#"unsafe (export_name = "{sym}")"#);
        assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
        assert_eq!(parse_class_export(sym), Some(("Foo$Bar", expected_op)));
    }
}

#[test]
fn impl_export_rejects_invalid_forms() {
    for (attr, item, expected) in [
        ("raw", "impl Foo {}", "cannot be used on `impl`"),
        (
            "",
            "impl Default for Foo { fn default() -> Self { todo!() } }",
            "inherent `impl` blocks",
        ),
        ("", "impl<T> Foo<T> {}", "generic `impl` blocks"),
        ("", "impl Foo<i32> {}", "generic struct types"),
        (
            "",
            "impl Foo { #[js_export(name = \"x\")] fn hidden(&self) {} }",
            "non-`pub` method",
        ),
        (
            "",
            "impl Foo { pub async fn run(&self) {} }",
            "borrowed receiver cannot safely cross an `.await` while JavaScript may call `.free()`",
        ),
        (
            "",
            "impl Foo { pub async fn run_mut(&mut self) {} }",
            "borrowed receiver cannot safely cross an `.await` while JavaScript may call `.free()`",
        ),
        (
            r#"chunk = "island""#,
            "pub struct Foo;",
            "`chunk` is not supported on `#[js_export]` structs",
        ),
        (
            r#"rename_all = "camelCase""#,
            "pub struct Foo;",
            "`rename_all` on a `struct` requires named fields",
        ),
        (
            "raw, unchecked",
            "pub fn f() {}",
            "`#[js_export(unchecked)]` cannot be combined with `raw`",
        ),
        (
            "",
            r#"pub struct Bad(#[js_export(rename = "x")] i32);"#,
            "only supported on named fields",
        ),
        (
            r#"rename_all = "camelCase""#,
            "pub struct Clash { foo_bar: i32, fooBar: i32 }",
            "duplicate JavaScript property name `fooBar`",
        ),
        (
            "",
            r#"pub struct TagField { #[js_export(rename = "TAG")] x: i32 }"#,
            "`TAG` is reserved",
        ),
        (
            "skip",
            "pub fn f() {}",
            "`skip` can only be used on methods inside a `#[js_export] impl` block",
        ),
        (
            "",
            r#"impl Foo { #[js_export(skip, name = "x")] pub fn a(&self) {} }"#,
            "`skip` cannot be combined with `name`",
        ),
        (
            "",
            "impl Foo { #[js_export(skip)] fn private_skip(&self) {} }",
            "non-`pub` method",
        ),
        (
            "",
            r#"impl Foo { #[js_export(chunk = "x")] pub fn a(&self) {} }"#,
            "`chunk` is not supported on methods",
        ),
        (
            "",
            r#"impl Foo { #[js_export(rename_all = "camelCase")] pub fn a(&self) {} }"#,
            "`rename_all` must be placed on the `#[js_export] impl` block",
        ),
        (
            "",
            "impl Foo { pub fn a(&self) {} #[js_export(name = \"a\")] pub fn b(&self) {} }",
            "duplicate exported JS method",
        ),
        (
            "",
            "impl Foo { pub fn boxed(self: Box<Self>) {} }",
            "only support `&self`, `&mut self`, or `self`",
        ),
        (
            "",
            "pub trait NotSupported {}",
            "only be applied to functions, structs, enums, or inherent `impl`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `{item}`, got `{err}`"
        );
    }
}

#[test]
fn chunk_encodes_sections_on_sync_async_map_and_raw_fns() {
    let basic = expand_str(r#"chunk = "counter""#, "pub fn render() {}").unwrap();
    assert!(
        basic.contains(r#"unsafe (link_section = "mires.export.v1.chunk.counter")"#),
        "{basic}"
    );

    let renamed = expand_str(
        r#"chunk = "counter-1", rename_all = "camelCase""#,
        "pub fn render_counter() {}",
    )
    .unwrap();
    assert!(
        renamed.contains(r#"unsafe (export_name = "renderCounter")"#),
        "{renamed}"
    );
    assert!(
        renamed.contains(r#"unsafe (link_section = "mires.export.v1.chunk.counter-1")"#),
        "{renamed}"
    );

    let raw_chunk = expand_str(r#"raw, chunk = "worker_a""#, "pub fn handle_msg() {}").unwrap();
    assert!(
        raw_chunk.contains(r#"unsafe (link_section = "mires.chunk.v1.worker_a")"#),
        "{raw_chunk}"
    );
    assert!(!raw_chunk.contains("mires.export.v1"), "{raw_chunk}");

    let async_chunk = expand_str(
        r#"chunk = "rpc$1", rename_all = "camelCase""#,
        "pub async fn fetch_user(id: u32) -> String { String::new() }",
    )
    .unwrap();
    assert!(
        async_chunk.contains(r#"unsafe (link_section = "mires.export.out.v1")"#),
        "{async_chunk}"
    );
    assert!(
        async_chunk.contains(r#"unsafe (export_name = "fetchUser")"#),
        "{async_chunk}"
    );
    assert!(
        async_chunk.contains(r#"unsafe (link_section = "mires.export.v1.chunk.rpc$1")"#),
        "{async_chunk}"
    );

    let map_chunk = expand_str(
        r#"chunk = "scores", rename_all = "camelCase""#,
        "pub fn sum_scores(scores: BTreeMap<String, i32>) -> i32 { 0 }",
    )
    .unwrap();
    assert!(
        map_chunk.contains(r#"unsafe (export_name = "sumScores")"#),
        "{map_chunk}"
    );
    assert!(
        map_chunk.contains(r#"unsafe (link_section = "mires.export.v1.chunk.scores")"#),
        "{map_chunk}"
    );
}

#[test]
fn chunk_and_rename_all_reject_invalid_forms() {
    for (attr, item, expected) in [
        (r#"chunk = """#, "pub fn f() {}", "not a valid chunk name"),
        (
            r#"chunk = "a.b""#,
            "pub fn f() {}",
            "not a valid chunk name",
        ),
        (
            r#"chunk = "a/b""#,
            "pub fn f() {}",
            "not a valid chunk name",
        ),
        (
            r#"chunk = "a", chunk = "b""#,
            "pub fn f() {}",
            "duplicate `chunk`",
        ),
        (
            r#"rename_all = "TitleCase""#,
            "pub fn f() {}",
            "unknown `rename_all` convention `TitleCase`",
        ),
        (
            r#"rename_all = "camelCase", name = "foo""#,
            "pub fn render_it() {}",
            "cannot be combined with explicit `name` on a free function",
        ),
        (
            r#"raw, chunk = "x""#,
            "pub async fn f() {}",
            "cannot be used on `async fn`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]`, got `{err}`"
        );
    }
}

#[test]
fn to_camel_case_handles_snake_leading_and_trailing_underscores() {
    let apply = |s: &str| RenameRule::CamelCase.apply(s);
    assert_eq!(apply("render_markdown"), "renderMarkdown");
    assert_eq!(apply("get_2d_context"), "get2dContext");
    assert_eq!(apply("value"), "value");
    assert_eq!(apply("new"), "new");
    assert_eq!(apply("foo__bar"), "fooBar");
    assert_eq!(apply("_private_helper"), "_privateHelper");
    assert_eq!(apply("default_"), "default_");
    assert_eq!(apply("___"), "___");
}

#[test]
fn impl_export_supports_rename_all_skip_and_safe_async_methods() {
    let expanded = expand_str(
        r#"rename_all = "camelCase", crate = mires_js"#,
        r#"
        impl Session {
            pub fn new(id: u32) -> Self { Self { id } }
            pub fn from_token(tok: &str) -> Result<Self, JsError> { todo!() }
            pub fn current_id(&self) -> u32 { self.id }
            #[js_export(name = "raw_reset")]
            pub fn reset_all(&mut self) {}
            #[js_export(skip)]
            pub fn internal_generic<T>(&self, x: T) -> T { x }
            #[js_export(skip)]
            pub async fn internal_borrowed_async(&self) -> u32 { self.id }
            pub async fn fetch_remote(url: &str) -> Result<String, JsError> { todo!() }
            pub async fn flush_and_close(self, reason: &str) -> u32 { let _ = reason; self.id }
        }
        "#,
    )
    .unwrap();

    assert!(expanded.contains("allow (unexpected_cfgs"), "{expanded}");
    assert!(expanded.contains("# [cfg (mires)]"), "{expanded}");
    assert!(!expanded.contains("# [js_export"), "{expanded}");
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$new")"#),
        "{expanded}"
    );
    assert!(
        expanded
            .contains(r#"unsafe (export_name = "__mires_cls$Session$__static_ctor$fromToken")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$currentId")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$raw_reset")"#),
        "{expanded}"
    );
    assert!(!expanded.contains("internalGeneric"), "{expanded}");
    assert!(expanded.contains("pub fn internal_generic"), "{expanded}");
    assert!(!expanded.contains("Session$internal"), "{expanded}");
    assert!(!expanded.contains("internalBorrowedAsync"), "{expanded}");

    // Static async method.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$__static$fetchRemote")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (link_section = "mires.export.out.v1")"#),
        "{expanded}"
    );
    assert!(
        expanded
            .contains("-> mires_js :: __export :: TypedPromise < Result < String , JsError > >"),
        "{expanded}"
    );

    // Consuming `self` async method takes ownership BEFORE `async move`.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Session$__take$flushAndClose")"#),
        "{expanded}"
    );
    let into_owned_pos = expanded
        .find("let __mires_owned = __mires_ptr . into_inner () ;")
        .expect("into_inner precedes async move");
    let async_move_pos = expanded[into_owned_pos..]
        .find("async move")
        .expect("async move follows into_inner");
    assert!(async_move_pos > 0);
    assert!(
        expanded.contains(
            "< Session > :: flush_and_close (__mires_owned , reason . as_str ()) . await"
        ),
        "{expanded}"
    );
}

#[test]
fn struct_and_enum_rename_all_and_field_rename_emit_export_schema_const() {
    let props = expand_str(
        r#"rename_all = "camelCase""#,
        r#"
        pub struct CounterProps<T> {
            pub initial_count: i32,
            #[js_export(rename = "type")]
            pub kind: String,
            pub on_click: Option<T>,
            pub plain: bool,
        }
        "#,
    )
    .unwrap();
    assert!(!props.contains("# [js_export"), "{props}");
    assert!(!props.contains("__MIRES_EXPORT_FIELDS"), "{props}");
    assert!(!props.contains("__MIRES_EXPORT_TAG"), "{props}");
    let props_schema = extract_schema_const(&props).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(
        props_schema.field_js_name(None, "initial_count"),
        Some("initialCount")
    );
    assert_eq!(props_schema.field_js_name(None, "kind"), Some("type"));
    assert_eq!(
        props_schema.field_js_name(None, "on_click"),
        Some("onClick")
    );
    assert_eq!(props_schema.field_js_name(None, "plain"), None);
    assert!(props.contains("impl < T > CounterProps < T >"), "{props}");

    let events = expand_str(
        r#"rename_all = "camelCase""#,
        r#"
        pub enum UiEvent {
            Reset,
            Click {
                client_x: f64,
                #[js_export(rename = "y")]
                client_y: f64,
            },
        }
        "#,
    )
    .unwrap();
    assert!(!events.contains("# [js_export"), "{events}");
    assert!(!events.contains("__MIRES_EXPORT_FIELDS"), "{events}");
    let events_schema = extract_schema_const(&events).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(
        events_schema.field_js_name(Some("Click"), "client_x"),
        Some("clientX")
    );
    assert_eq!(
        events_schema.field_js_name(Some("Click"), "client_y"),
        Some("y")
    );

    let chunked_cls = expand_str(
        r#"chunk = "widget", rename_all = "camelCase""#,
        r#"
        impl Widget {
            pub fn new() -> Self { Self }
            pub fn bump_count(&mut self) -> i32 { 1 }
        }
        "#,
    )
    .unwrap();
    assert!(
        chunked_cls.contains(r#"unsafe (link_section = "mires.export.v1.chunk.widget")"#),
        "{chunked_cls}"
    );
    assert!(
        !chunked_cls.contains(r#"unsafe (link_section = "mires.export.v1")"#),
        "every class helper must inherit the chunk section:\n{chunked_cls}"
    );
}

#[test]
fn hashset_and_btreeset_params_and_returns_use_set_entry_carriers() {
    let hs = expand_str(
        "",
        r#"
        pub fn echo_hs(tags: HashSet<String>) -> HashSet<String> {
            tags
        }
        "#,
    )
    .unwrap();
    assert!(
        hs.contains("tags : :: mires :: __export :: JsSetEntries < String >"),
        "{hs}"
    );
    assert!(
        hs.contains(":: core :: iter :: FromIterator :: from_iter (tags . 0)"),
        "{hs}"
    );
    assert!(hs.contains("-> HashSet < String >"), "{hs}");

    let bts = expand_str(
        "",
        r#"
        pub fn checked_bts(items: BTreeSet<i32>) -> Result<BTreeSet<i32>, String> {
            Ok(items)
        }
        "#,
    )
    .unwrap();
    assert!(
        bts.contains("items : :: mires :: __export :: JsBTreeSetEntries < i32 >"),
        "{bts}"
    );
    assert!(
        bts.contains(
            "-> :: core :: result :: Result < :: mires :: __export :: JsBTreeSetEntries < i32 > , String >"
        ),
        "{bts}"
    );
    assert!(bts.contains("JsBTreeSetEntries"), "{bts}");

    let opt_bts = expand_str(
        "",
        r#"
        pub fn maybe_bts(items: BTreeSet<String>) -> Option<BTreeSet<String>> {
            Some(items)
        }
        "#,
    )
    .unwrap();
    assert!(
        opt_bts.contains(
            "-> :: core :: option :: Option < :: mires :: __export :: JsBTreeSetEntries < String > >"
        ),
        "{opt_bts}"
    );
}

#[test]
fn export_allows_clippy_needless_pass_by_value_on_exported_fns_and_methods() {
    let sync_fn = expand_str(
        "",
        "pub fn take_props(props: Props) -> usize { props.len() }",
    )
    .expect("expand sync fn");
    assert!(
        sync_fn.contains("clippy :: needless_pass_by_value"),
        "sync fn missing allow attribute:\n{sync_fn}"
    );

    let async_fn = expand_str(
        "",
        "pub async fn take_async(props: Props) -> usize { props.len() }",
    )
    .expect("expand async fn");
    assert!(
        async_fn.contains("clippy :: needless_pass_by_value"),
        "async fn missing allow attribute:\n{async_fn}"
    );

    let impl_block = expand_str(
        "",
        r#"
        impl Widget {
            pub fn update(&mut self, props: Props) {}

            #[js_export(skip)]
            pub fn internal_helper(&self, props: Props) {}
        }
        "#,
    )
    .expect("expand impl block");
    assert_eq!(
        impl_block
            .matches("clippy :: needless_pass_by_value")
            .count(),
        1,
        "only non-skipped exported pub methods should allow needless_pass_by_value:\n{impl_block}"
    );
}

#[test]
fn default_export_supports_sync_fn_async_fn_and_combinable_flags() {
    let sync_fn = expand_str("default", "pub fn app(x: i32) -> i32 { x }").unwrap();
    assert!(
        sync_fn.contains(r#"unsafe (export_name = "__mires_default$app")"#),
        "{sync_fn}"
    );
    assert!(
        sync_fn.contains(r#"unsafe (link_section = "mires.export.v1")"#),
        "{sync_fn}"
    );

    let renamed_fn = expand_str(
        r#"default, name = "renderApp", chunk = "entry""#,
        "pub fn render() -> String { String::new() }",
    )
    .unwrap();
    assert!(
        renamed_fn.contains(r#"unsafe (export_name = "__mires_default$renderApp")"#),
        "{renamed_fn}"
    );
    assert!(
        renamed_fn.contains(r#"unsafe (link_section = "mires.export.v1.chunk.entry")"#),
        "{renamed_fn}"
    );

    let camel_fn = expand_str(
        r#"default, rename_all = "camelCase", raw, chunk = "worker""#,
        "pub fn handle_message(x: i32) -> i32 { x }",
    )
    .unwrap();
    assert!(
        camel_fn.contains(r#"unsafe (export_name = "__mires_default$handleMessage")"#),
        "{camel_fn}"
    );
    assert!(
        camel_fn.contains(r#"unsafe (link_section = "mires.chunk.v1.worker")"#),
        "{camel_fn}"
    );

    let async_fn = expand_str(
        r#"default, crate = mires_js, rename_all = "camelCase""#,
        "pub async fn fetch_page(url: &str) -> String { url.to_owned() }",
    )
    .unwrap();
    assert!(
        async_fn.contains(r#"unsafe (export_name = "__mires_default$fetchPage")"#),
        "{async_fn}"
    );
    assert!(
        async_fn.contains(r#"unsafe (link_section = "mires.export.out.v1")"#),
        "{async_fn}"
    );
    assert!(
        async_fn.contains("-> mires_js :: __export :: TypedPromise < String >"),
        "{async_fn}"
    );
}

#[test]
fn default_export_supports_impl_classes_and_round_trips_wire_symbols() {
    use mires_marker_abi::export::{parse_class_export, parse_default_export};

    let expanded = expand_str(
        r#"default, chunk = "app", rename_all = "camelCase""#,
        r#"
        impl App {
            pub fn new(initial: i32) -> Self { Self { initial } }
            pub fn render_view(&self) -> i32 { self.initial }
            pub fn into_value(self) -> i32 { self.initial }
            pub fn from_zero() -> Self { Self { initial: 0 } }
            pub fn api_version() -> u32 { 1 }
        }
        "#,
    )
    .unwrap();

    assert!(
        expanded.contains(r#"unsafe (link_section = "mires.export.v1.chunk.app")"#),
        "{expanded}"
    );
    for (sym, expected_op) in [
        (
            "__mires_cls$19$__mires_default$App$__drop",
            ClassExportOp::Drop,
        ),
        (
            "__mires_cls$19$__mires_default$App$new",
            ClassExportOp::Ctor,
        ),
        (
            "__mires_cls$19$__mires_default$App$renderView",
            ClassExportOp::Method("renderView"),
        ),
        (
            "__mires_cls$19$__mires_default$App$__take$intoValue",
            ClassExportOp::ConsumingMethod("intoValue"),
        ),
        (
            "__mires_cls$19$__mires_default$App$__static_ctor$fromZero",
            ClassExportOp::StaticCtor("fromZero"),
        ),
        (
            "__mires_cls$19$__mires_default$App$__static$apiVersion",
            ClassExportOp::StaticMethod("apiVersion"),
        ),
    ] {
        let needle = format!(r#"unsafe (export_name = "{sym}")"#);
        assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
        let (raw_class, op) = parse_class_export(sym).expect("class symbol parses");
        assert_eq!(op, expected_op);
        assert_eq!(parse_default_export(raw_class), Some("App"));
    }

    let renamed = expand_str(
        r#"default, name = "JsApp""#,
        "impl App { pub fn new() -> Self { Self } }",
    )
    .unwrap();
    assert!(
        renamed.contains(r#"unsafe (export_name = "__mires_cls$21$__mires_default$JsApp$new")"#),
        "{renamed}"
    );
}

#[test]
fn default_export_and_host_validation_reject_invalid_forms() {
    for (attr, item, expected) in [
        (
            "default",
            "pub struct App { count: i32 }",
            "`default` is only supported on functions and `impl` blocks",
        ),
        (
            "default",
            "pub enum Mode { Light, Dark }",
            "`default` is only supported on functions and `impl` blocks",
        ),
        (
            "default, default",
            "pub fn app() {}",
            "duplicate `default`",
        ),
        (
            "default = true",
            "pub fn app() {}",
            "`default` in `#[js_export(..)]` takes no value",
        ),
        (
            "",
            "impl App { #[js_export(default)] pub fn run(&self) {} }",
            "`default` must be placed on the `#[js_export] impl` block",
        ),
        (
            "",
            "pub struct Props { #[js_export(raw)] value: i32 }",
            "only `rename = \"..\"`, `skip`, `default`, `skip_serializing_if_none`, `arg = \"..\"`, and `args(..)` are supported on struct/enum field",
        ),
        (
            "",
            "pub fn delete() {}",
            "`delete` is a JavaScript reserved word",
        ),
        (
            "default",
            "pub fn default() {}",
            "`default` is a JavaScript reserved word",
        ),
        (
            "",
            "pub unsafe fn raw_fn() {}",
            "cannot be applied to `unsafe fn`",
        ),
        (
            "default",
            "pub async unsafe fn raw_async() {}",
            "cannot be applied to `unsafe fn`",
        ),
        (
            "",
            "impl App { pub unsafe fn raw_method(&self) {} }",
            "cannot export `unsafe fn` methods",
        ),
        (
            "default",
            "impl App { pub fn a(&self) {} #[js_export(name = \"a\")] pub fn b(self) {} }",
            "duplicate exported JS method `a` on class `App`",
        ),
        (
            "",
            "impl App { pub fn from() -> Self { Self } #[js_export(name = \"from\")] pub fn other() -> u32 { 0 } }",
            "duplicate exported JS method `from` on class `App`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
        );
    }

    // Skipped unsafe methods remain allowed on host and target.
    let skipped_unsafe = expand_str(
        "",
        "impl App { #[js_export(skip)] pub unsafe fn internal(&self) {} pub fn ok(&self) {} }",
    )
    .unwrap();
    assert!(
        skipped_unsafe.contains("pub unsafe fn internal"),
        "{skipped_unsafe}"
    );
    assert!(!skipped_unsafe.contains("App$internal"), "{skipped_unsafe}");

    // Raw Rust identifiers that are valid non-reserved JS identifiers work cleanly.
    let raw_ident_fn = expand_str("", "pub fn r#match() -> i32 { 1 }").unwrap();
    assert!(
        raw_ident_fn.contains(r#"unsafe (export_name = "match")"#),
        "{raw_ident_fn}"
    );
}

#[test]
fn rename_all_supports_all_five_casings_across_items() {
    // Functions: camelCase, snake_case, PascalCase, SCREAMING_SNAKE_CASE work; kebab-case
    // rejects multi-word identifiers cleanly because JS identifiers cannot contain `-`.
    for (rule, fn_src, expected) in [
        ("camelCase", "pub fn render_view() {}", "renderView"),
        ("snake_case", "pub fn renderView() {}", "render_view"),
        ("PascalCase", "pub fn render_view() {}", "RenderView"),
        (
            "SCREAMING_SNAKE_CASE",
            "pub fn render_view() {}",
            "RENDER_VIEW",
        ),
        ("kebab-case", "pub fn ping() {}", "ping"),
    ] {
        let expanded = expand_str(&format!(r#"rename_all = "{rule}""#), fn_src).unwrap();
        let needle = format!(r#"unsafe (export_name = "{expected}")"#);
        assert!(
            expanded.contains(&needle),
            "rule `{rule}` expected {needle}:\n{expanded}"
        );
    }
    let kebab_fn_err =
        expand_str(r#"rename_all = "kebab-case""#, "pub fn render_view() {}").unwrap_err();
    assert!(
        kebab_fn_err.contains("not a valid JavaScript identifier"),
        "{kebab_fn_err}"
    );

    // Structs: all 5 rules, including kebab-case property keys.
    for (rule, expected_pair) in [
        ("camelCase", Some(("maxRetries", "firstName"))),
        ("snake_case", None),
        ("PascalCase", Some(("MaxRetries", "FirstName"))),
        ("kebab-case", Some(("max-retries", "first-name"))),
        ("SCREAMING_SNAKE_CASE", Some(("MAX_RETRIES", "FIRST_NAME"))),
    ] {
        let expanded = expand_str(
            &format!(r#"rename_all = "{rule}""#),
            "pub struct Config { pub max_retries: u32, pub first_name: String }",
        )
        .unwrap();
        match expected_pair {
            None => {
                assert!(
                    !expanded.contains("__MIRES_EXPORT_SCHEMA"),
                    "unchanged snake_case fields omit schema:\n{expanded}"
                );
            }
            Some((expected_max, expected_first)) => {
                let schema = extract_schema_const(&expanded)
                    .expect("renamed struct emits __MIRES_EXPORT_SCHEMA");
                assert_eq!(
                    schema.field_js_name(None, "max_retries"),
                    Some(expected_max),
                    "rule `{rule}`"
                );
                assert_eq!(
                    schema.field_js_name(None, "first_name"),
                    Some(expected_first),
                    "rule `{rule}`"
                );
            }
        }
    }

    // Impl blocks: PascalCase & SCREAMING_SNAKE_CASE work; kebab-case rejects hyphenated methods.
    let pascal_impl = expand_str(
        r#"rename_all = "PascalCase""#,
        "impl Counter { pub fn new() -> Self { Self } pub fn get_count(&self) -> i32 { 0 } }",
    )
    .unwrap();
    assert!(
        pascal_impl.contains(r#"unsafe (export_name = "__mires_cls$Counter$new")"#),
        "{pascal_impl}"
    );
    assert!(
        pascal_impl.contains(r#"unsafe (export_name = "__mires_cls$Counter$GetCount")"#),
        "{pascal_impl}"
    );

    let kebab_impl_err = expand_str(
        r#"rename_all = "kebab-case""#,
        "impl Counter { pub fn get_count(&self) -> i32 { 0 } }",
    )
    .unwrap_err();
    assert!(
        kebab_impl_err.contains("not a valid JavaScript method identifier"),
        "{kebab_impl_err}"
    );
}

#[test]
fn enum_tag_emits_export_schema_const_and_rejects_invalid_targets() {
    let tagged = expand_str(
        r#"tag = "kind", rename_all = "camelCase""#,
        r#"
        pub enum RpcEvent<T> {
            Ping,
            Payload { request_id: u32, body: T },
        }
        "#,
    )
    .unwrap();
    assert!(!tagged.contains("__MIRES_EXPORT_TAG"), "{tagged}");
    assert!(!tagged.contains("__MIRES_EXPORT_FIELDS"), "{tagged}");
    let tagged_schema = extract_schema_const(&tagged).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(tagged_schema.tag(), Some("kind"));
    assert_eq!(
        tagged_schema.field_js_name(Some("Payload"), "request_id"),
        Some("requestId")
    );
    assert!(tagged.contains("impl < T > RpcEvent < T >"), "{tagged}");

    // Tag without rename_all works on unit/tuple enums too.
    let unit_tagged = expand_str(r#"tag = "type""#, "pub enum Mode { Light, Dark }").unwrap();
    assert!(!unit_tagged.contains("__MIRES_EXPORT_TAG"), "{unit_tagged}");
    assert!(
        !unit_tagged.contains("__MIRES_EXPORT_FIELDS"),
        "{unit_tagged}"
    );
    let unit_schema = extract_schema_const(&unit_tagged).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(
        unit_schema,
        ExportSchemaWire::Enum {
            js_name: None,
            tag: Some("type".to_owned()),
            variants: Vec::new(),
            fields: Vec::new(),
            field_arg_names: Vec::new(),
        }
    );

    for (attr, item, expected) in [
        (
            r#"tag = "kind""#,
            "pub fn f() {}",
            "`tag` is only supported on `#[js_export]` enums",
        ),
        (
            r#"tag = "kind""#,
            "pub async fn f() {}",
            "`tag` is only supported on `#[js_export]` enums",
        ),
        (
            r#"tag = "kind""#,
            "pub struct S { a: i32 }",
            "`tag` is only supported on `#[js_export]` enums",
        ),
        (
            r#"tag = "kind""#,
            "impl Foo { pub fn a(&self) {} }",
            "`tag` is only supported on `#[js_export]` enums",
        ),
        (
            "",
            r#"impl Foo { #[js_export(tag = "kind")] pub fn a(&self) {} }"#,
            "`tag` is only supported on `#[js_export]` enums",
        ),
        (r#"tag = """#, "pub enum E { A }", "must not be empty"),
        (
            r#"tag = "bad-tag""#,
            "pub enum E { A }",
            "not a valid JavaScript identifier for `tag`",
        ),
        (
            r#"tag = "__proto__""#,
            "pub enum E { A }",
            "`__proto__` is reserved",
        ),
        (
            r#"tag = "a", tag = "b""#,
            "pub enum E { A }",
            "duplicate `tag`",
        ),
        (
            r#"tag = "kind""#,
            "pub enum E { Click { kind: String } }",
            "collides with enum discriminant `tag = \"kind\"`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
        );
    }
}

#[test]
fn js_field_rename_works_with_and_without_codec_derives() {
    // Without ToJs/FromJs derive: reads `#[js(rename = "...")]` and strips it so rustc compiles.
    let plain = expand_str(
        "",
        r#"
        pub struct User {
            #[js(rename = "firstName")]
            pub first_name: String,
            #[js_export(rename = "lastName")]
            pub last_name: String,
        }
        "#,
    )
    .unwrap();
    assert!(!plain.contains("# [js"), "{plain}");
    let plain_schema = extract_schema_const(&plain).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(
        plain_schema.field_js_name(None, "first_name"),
        Some("firstName")
    );
    assert_eq!(
        plain_schema.field_js_name(None, "last_name"),
        Some("lastName")
    );

    // With #[derive(ToJs, FromJs)]: reads `#[js(rename = "...")]` AND preserves `#[js(...)]`!
    let derived = expand_str(
        r#"rename_all = "camelCase""#,
        r#"
        #[derive(Debug, mires::ToJs, FromJs)]
        pub struct Order {
            #[js(rename = "qty", default)]
            pub quantity: u32,
            #[js(skip_serializing_if_none)]
            pub promo_code: Option<String>,
        }
        "#,
    )
    .unwrap();
    assert!(
        derived.contains(r#"# [js (rename = "qty" , default)]"#),
        "must preserve #[js(..)] when ToJs/FromJs derive is present:\n{derived}"
    );
    assert!(
        derived.contains("# [js (skip_serializing_if_none)]"),
        "{derived}"
    );
    let derived_schema = extract_schema_const(&derived).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(derived_schema.field_js_name(None, "quantity"), Some("qty"));
    assert_eq!(
        derived_schema.field_js_name(None, "promo_code"),
        Some("promoCode")
    );

    // Rejects specifying both #[js_export(rename)] and #[js(rename)] on the same field.
    let dup_err = expand_str(
        "",
        r#"
        pub struct Dup {
            #[js_export(rename = "a")]
            #[js(rename = "b")]
            pub x: i32,
        }
        "#,
    )
    .unwrap_err();
    assert!(dup_err.contains("duplicate field rename"), "{dup_err}");
}

#[test]
fn impl_export_supports_getters_and_setters_with_pairing_and_validation() {
    use mires_marker_abi::export::parse_class_export;

    let expanded = expand_str(
        r#"rename_all = "camelCase", crate = mires_js"#,
        r#"
        impl Counter {
            pub fn new(start: i32) -> Self { Self { count: start, max_count: 100 } }
            /// Current count value.
            #[js_export(getter)]
            pub fn count(&self) -> i32 { self.count }
            /// Updates count value.
            #[js_export(setter)]
            pub fn set_count(&mut self, value: i32) { self.count = value; }
            #[js_export(getter)]
            pub fn max_count(&self) -> i32 { self.max_count }
            #[js_export(setter)]
            pub fn set_max_count(&mut self, value: i32) -> () { self.max_count = value; }
            #[js_export(getter, name = "aliasProp")]
            pub fn read_alias(&self) -> i32 { self.count }
            #[js_export(setter, name = "aliasProp")]
            pub fn write_alias(&mut self, v: i32) { self.count = v; }
            #[js_export(setter)]
            pub fn direct_label(&mut self, s: String) { let _ = s; }
        }
        "#,
    )
    .unwrap();

    assert!(!expanded.contains("# [js_export"), "{expanded}");
    for (sym, expected_op) in [
        (
            "__mires_cls$Counter$__get$count",
            ClassExportOp::Getter("count"),
        ),
        (
            "__mires_cls$Counter$__set$count",
            ClassExportOp::Setter("count"),
        ),
        (
            "__mires_cls$Counter$__get$maxCount",
            ClassExportOp::Getter("maxCount"),
        ),
        (
            "__mires_cls$Counter$__set$maxCount",
            ClassExportOp::Setter("maxCount"),
        ),
        (
            "__mires_cls$Counter$__get$aliasProp",
            ClassExportOp::Getter("aliasProp"),
        ),
        (
            "__mires_cls$Counter$__set$aliasProp",
            ClassExportOp::Setter("aliasProp"),
        ),
        (
            "__mires_cls$Counter$__set$directLabel",
            ClassExportOp::Setter("directLabel"),
        ),
    ] {
        let needle = format!(r#"unsafe (export_name = "{sym}")"#);
        assert!(expanded.contains(&needle), "missing {needle}:\n{expanded}");
        assert_eq!(parse_class_export(sym), Some(("Counter", expected_op)));
    }
    assert!(
        expanded.contains("__mires_ptr . with_ref (| __mires_self |"),
        "{expanded}"
    );
    assert!(
        expanded.contains("__mires_ptr . with_mut (| __mires_self |"),
        "{expanded}"
    );
    assert!(!expanded.contains("class_handle"), "{expanded}");

    for (attr, item, expected) in [
        (
            "getter",
            "pub fn f() -> i32 { 0 }",
            "`getter` can only be used on methods",
        ),
        (
            "setter",
            "pub fn f(_v: i32) {}",
            "`setter` can only be used on methods",
        ),
        (
            "",
            "impl C { #[js_export(getter, setter)] pub fn x(&self) -> i32 { 0 } }",
            "`getter` and `setter` cannot be combined",
        ),
        (
            "",
            "impl C { #[js_export(skip, getter)] pub fn x(&self) -> i32 { 0 } }",
            "`skip` cannot be combined with `getter` or `setter`",
        ),
        (
            "",
            "impl C { #[js_export(skip, setter)] pub fn set_x(&mut self, v: i32) {} }",
            "`skip` cannot be combined with `getter` or `setter`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x(&mut self) -> i32 { 0 } }",
            "`#[js_export(getter)]` method must take `&self`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x(self) -> i32 { 0 } }",
            "`#[js_export(getter)]` method must take `&self`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x() -> i32 { 0 } }",
            "`#[js_export(getter)]` method must take `&self`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x(&self, extra: i32) -> i32 { extra } }",
            "cannot take parameters other than `&self`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x(&self) {} }",
            "must return a non-unit value",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn x(&self) -> () {} }",
            "must return a non-unit value",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub async fn x(&self) -> i32 { 0 } }",
            "`#[js_export(getter)]` cannot be `async`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_x(&self, v: i32) {} }",
            "`#[js_export(setter)]` method must take `&mut self`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_x(self, v: i32) {} }",
            "`#[js_export(setter)]` method must take `&mut self`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_x(&mut self) {} }",
            "exactly one value parameter",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_x(&mut self, a: i32, b: i32) {} }",
            "exactly one value parameter",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_x(&mut self, v: i32) -> i32 { v } }",
            "`#[js_export(setter)]` method must return `()`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub async fn set_x(&mut self, v: i32) {} }",
            "`#[js_export(setter)]` cannot be `async`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn a(&self) -> i32 { 0 } #[js_export(getter, name = \"a\")] pub fn b(&self) -> i32 { 0 } }",
            "duplicate exported JS method `a`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_a(&mut self, v: i32) {} #[js_export(setter, name = \"a\")] pub fn set_b(&mut self, v: i32) {} }",
            "duplicate exported JS method `a`",
        ),
        (
            "",
            "impl C { pub fn count(&self) -> i32 { 0 } #[js_export(getter, name = \"count\")] pub fn get_count(&self) -> i32 { 0 } }",
            "duplicate exported JS method `count`",
        ),
        (
            "",
            "impl C { #[js_export(getter)] pub fn count(&self) -> i32 { 0 } #[js_export(name = \"count\")] pub fn method_count(&self) -> i32 { 0 } }",
            "duplicate exported JS method `count`",
        ),
        (
            "",
            "impl C { #[js_export(setter)] pub fn set_count(&mut self, v: i32) {} pub fn count(&self) -> i32 { 0 } }",
            "duplicate exported JS method `count`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
        );
    }
}

fn extract_schema_const(expanded: &str) -> Option<ExportSchemaWire> {
    let marker = format!("pub const {EXPORT_SCHEMA_CONST_NAME} : & 'static str = ");
    let start = expanded.find(&marker)? + marker.len();
    let rest = &expanded[start..];
    let end = rest.find(" ;")?;
    let lit: syn::LitStr = syn::parse_str(&rest[..end]).expect("parse schema string literal");
    mires_marker_abi::export::parse_export_schema(&lit.value())
}

#[test]
fn unified_export_schema_emits_struct_and_tuple_flags_and_default_asserts() {
    let expanded = expand_str(
        r#"rename_all = "camelCase""#,
        r#"
        pub struct Profile {
            pub display_name: String,
            #[js(default)]
            pub retry_count: u32,
            #[js_export(skip)]
            pub internal_id: usize,
            #[js_export(default, skip_serializing_if_none)]
            pub bio: Option<String>,
            #[js(rename = "nextNode", default)]
            pub next: Option<Box<Self>>,
        }
        "#,
    )
    .unwrap();
    assert!(!expanded.contains("# [js"), "{expanded}");
    let schema = extract_schema_const(&expanded).expect("__MIRES_EXPORT_SCHEMA emitted");
    assert_eq!(schema.tag(), None);
    assert!(matches!(schema, ExportSchemaWire::Struct { .. }));
    assert_eq!(
        schema.field_js_name(None, "display_name"),
        Some("displayName")
    );
    assert_eq!(
        schema.field_js_name(None, "retry_count"),
        Some("retryCount")
    );
    assert!(schema.field_flags(None, "retry_count").is_default());
    assert!(schema.field_flags(None, "internal_id").is_skip());
    assert_eq!(schema.field_js_name(None, "internal_id"), None);
    assert!(schema.field_flags(None, "bio").is_default());
    assert!(schema.field_flags(None, "bio").skip_if_none());
    assert_eq!(schema.field_js_name(None, "next"), Some("nextNode"));
    assert!(schema.field_flags(None, "next").is_default());

    // Compile-time Default checks emitted for non-generic struct with Self substituted.
    assert!(
        expanded.contains("_mires_assert_default :: < u32 > ()"),
        "{expanded}"
    );
    assert!(
        expanded.contains("_mires_assert_default :: < usize > ()"),
        "{expanded}"
    );
    assert!(
        expanded.contains("_mires_assert_default :: < Option < String > > ()"),
        "{expanded}"
    );
    assert!(
        expanded.contains("_mires_assert_default :: < Option < Box < Profile > > > ()"),
        "{expanded}"
    );

    // Generic structs omit compile-time Default checks to avoid spurious bounds.
    let generic = expand_str(
        "",
        r#"
        pub struct Boxed<T> {
            #[js(default)]
            pub item: T,
            #[js(skip)]
            pub cache: usize,
        }
        "#,
    )
    .unwrap();
    assert!(!generic.contains("_mires_assert_default"), "{generic}");
    let g_schema = extract_schema_const(&generic).expect("generic schema emitted");
    assert!(g_schema.field_flags(None, "item").is_default());
    assert!(g_schema.field_flags(None, "cache").is_skip());

    // Tuple structs support `skip` and `default` keyed by positional index.
    let tuple = expand_str(
        "",
        r#"
        pub struct Pair(
            pub i32,
            #[js(default)] pub String,
            #[js_export(skip)] pub usize,
        );
        "#,
    )
    .unwrap();
    assert!(!tuple.contains("# [js"), "{tuple}");
    let t_schema = extract_schema_const(&tuple).expect("tuple schema emitted");
    assert!(t_schema.field_flags(None, "1").is_default());
    assert!(t_schema.field_flags(None, "2").is_skip());
    assert!(
        tuple.contains("_mires_assert_default :: < String > ()"),
        "{tuple}"
    );
    assert!(
        tuple.contains("_mires_assert_default :: < usize > ()"),
        "{tuple}"
    );
}

#[test]
fn unified_export_schema_supports_enum_variant_renames_flags_and_derive_preservation() {
    // Standalone #[js_export] enum with variant rename / rename_all and field flags.
    let standalone = expand_str(
        r#"tag = "kind""#,
        r#"
        pub enum RpcEvent {
            #[js(rename = "ping-pong")]
            PingPong,
            #[js_export(rename = "order-submitted", rename_all = "camelCase")]
            Submitted {
                order_id: u64,
                #[js(default)]
                retries: u32,
                #[js(skip)]
                kind: usize,
                #[js(skip_serializing_if_none)]
                note: Option<String>,
            },
            TupleVal(#[js(default)] i32, #[js(skip)] String),
        }
        "#,
    )
    .unwrap();
    assert!(!standalone.contains("# [js"), "{standalone}");
    let schema = extract_schema_const(&standalone).expect("enum schema emitted");
    assert_eq!(schema.tag(), Some("kind"));
    assert_eq!(schema.variant_js_name("PingPong"), Some("ping-pong"));
    assert_eq!(schema.variant_js_name("Submitted"), Some("order-submitted"));
    assert_eq!(
        schema.field_js_name(Some("Submitted"), "order_id"),
        Some("orderId")
    );
    assert!(schema
        .field_flags(Some("Submitted"), "retries")
        .is_default());
    assert!(schema.field_flags(Some("Submitted"), "kind").is_skip());
    assert!(schema.field_flags(Some("Submitted"), "note").skip_if_none());
    assert!(schema.field_flags(Some("TupleVal"), "0").is_default());
    assert!(schema.field_flags(Some("TupleVal"), "1").is_skip());
    assert!(
        standalone.contains("_mires_assert_default :: < u32 > ()"),
        "{standalone}"
    );
    assert!(
        standalone.contains("_mires_assert_default :: < i32 > ()"),
        "{standalone}"
    );

    // Paired with #[derive(ToJs, FromJs)]: reads container/variant/field #[js(..)] AND keeps all #[js(..)] intact!
    let derived = expand_str(
        "",
        r#"
        #[derive(mires::ToJs, mires::FromJs)]
        #[js(tag = "kind", rename_all = "kebab-case")]
        pub enum CodecEvent {
            PingPong,
            #[js(rename_all = "camelCase")]
            OrderSubmitted {
                order_id: u64,
                #[js(default, skip_serializing_if_none)]
                coupon_code: Option<String>,
            },
        }
        "#,
    )
    .unwrap();
    assert!(
        derived.contains(r#"# [js (tag = "kind" , rename_all = "kebab-case")]"#),
        "{derived}"
    );
    assert!(
        derived.contains(r#"# [js (rename_all = "camelCase")]"#),
        "{derived}"
    );
    assert!(
        derived.contains("# [js (default , skip_serializing_if_none)]"),
        "{derived}"
    );
    let d_schema = extract_schema_const(&derived).expect("derived enum schema emitted");
    assert_eq!(d_schema.tag(), Some("kind"));
    assert_eq!(d_schema.variant_js_name("PingPong"), Some("ping-pong"));
    assert_eq!(
        d_schema.variant_js_name("OrderSubmitted"),
        Some("order-submitted")
    );
    assert_eq!(
        d_schema.field_js_name(Some("OrderSubmitted"), "order_id"),
        Some("orderId")
    );
    assert_eq!(
        d_schema.field_js_name(Some("OrderSubmitted"), "coupon_code"),
        Some("couponCode")
    );
    assert!(d_schema
        .field_flags(Some("OrderSubmitted"), "coupon_code")
        .is_default());
    assert!(d_schema
        .field_flags(Some("OrderSubmitted"), "coupon_code")
        .skip_if_none());
}

#[test]
fn unified_export_schema_rejects_invalid_variant_and_field_forms() {
    for (attr, item, expected) in [
        (
            "",
            r#"pub enum E { #[js(rename = "")] A(i32) }"#,
            "`rename` on a non-unit enum variant must not be empty",
        ),
        (
            "",
            r#"pub enum E { #[js_export(rename = "")] A { x: i32 } }"#,
            "`rename` on a non-unit enum variant must not be empty",
        ),
        (
            "",
            r#"pub enum E { #[js(rename = "")] A, #[js_export(rename = "")] B }"#,
            "duplicate JavaScript enum variant name ``",
        ),
        (
            "",
            r#"pub struct S { #[js(rename = "")] x: i32 }"#,
            "`rename` on a field must not be empty",
        ),
        (
            "",
            r#"pub enum E { #[js(rename = "dup")] A, #[js_export(rename = "dup")] B }"#,
            "duplicate JavaScript enum variant name `dup`",
        ),
        (
            "",
            r#"pub enum E { #[js(rename_all = "camelCase")] Unit }"#,
            "`rename_all` on an enum variant requires named fields",
        ),
        (
            "",
            "pub struct T(#[js(skip_serializing_if_none)] Option<i32>);",
            "`skip_serializing_if_none` is only supported on named fields",
        ),
        (
            "",
            "pub struct S { #[js(default)] #[js_export(default)] a: i32 }",
            "duplicate `default` on field",
        ),
        (
            "",
            "pub struct S { #[js(skip)] #[js_export(skip)] a: i32 }",
            "duplicate `skip` on field",
        ),
        (
            "",
            r#"pub enum E { #[js(rename = "a")] #[js_export(rename = "b")] A }"#,
            "duplicate variant rename",
        ),
        (
            "skip_serializing_if_none",
            "pub fn f() {}",
            "`skip_serializing_if_none` can only be used on named fields",
        ),
        (
            "",
            "pub struct S { #[js(skip, skip_serializing_if_none)] a: Option<i32> }",
            "`skip_serializing_if_none` cannot be combined with `skip`",
        ),
        (
            "",
            "pub struct S { #[js_export(skip, default)] a: i32 }",
            "`default` cannot be combined with `skip`",
        ),
        (
            "",
            "pub struct S { #[js(skip)] #[js_export(skip_serializing_if_none)] a: Option<i32> }",
            "`skip` cannot be combined with `skip_serializing_if_none`",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got `{err}`"
        );
    }
}

#[test]
fn unified_export_schema_allows_empty_rename_on_unit_enum_variants() {
    let standalone = expand_str(
        "",
        r#"
        pub enum Dir {
            #[js(rename = "")]
            Empty,
            #[js_export(rename = "ltr")]
            Ltr,
            #[js(rename = "rtl")]
            Rtl,
        }
        "#,
    )
    .expect("standalone #[js_export] unit enum allows empty rename");
    let schema = extract_schema_const(&standalone).expect("export schema emitted");
    assert_eq!(schema.variant_js_name("Empty"), Some(""));
    assert_eq!(schema.variant_js_name("Ltr"), Some("ltr"));
    assert_eq!(schema.variant_js_name("Rtl"), Some("rtl"));
    assert!(
        !standalone.contains(r#"rename = """#),
        "standalone #[js_export] strips #[js(rename = \"\")] from item:\n{standalone}"
    );

    let derived = expand_str(
        "",
        r#"
        #[derive(ToJs, FromJs)]
        pub enum InteractionType {
            #[js(rename = "")]
            Empty,
            #[js(rename = "mouse")]
            Mouse,
        }
        "#,
    )
    .expect("#[js_export] + #[derive(ToJs, FromJs)] preserves empty unit variant rename");
    assert!(
        derived.contains(r#"# [js (rename = "")]"#),
        "derived item must preserve #[js(rename = \"\")]:\n{derived}"
    );
    let d_schema = extract_schema_const(&derived).expect("derived export schema emitted");
    assert_eq!(d_schema.variant_js_name("Empty"), Some(""));
    assert_eq!(d_schema.variant_js_name("Mouse"), Some("mouse"));
}

#[test]
fn camel_case_default_and_rename_all_none_opt_out_across_items() {
    // Free sync function defaults to camelCase; `rename_all = "none"` preserves snake_case; `raw` preserves snake_case.
    let fn_default = expand_str("", "pub fn get_user_name() -> String { String::new() }").unwrap();
    assert!(
        fn_default.contains(r#"unsafe (export_name = "getUserName")"#),
        "{fn_default}"
    );
    let fn_none = expand_str(
        r#"rename_all = "none""#,
        "pub fn get_user_name() -> String { String::new() }",
    )
    .unwrap();
    assert!(
        fn_none.contains(r#"unsafe (export_name = "get_user_name")"#),
        "{fn_none}"
    );
    let fn_raw = expand_str("raw", "pub fn get_user_name() -> i32 { 1 }").unwrap();
    assert!(
        fn_raw.contains(r#"unsafe (export_name = "get_user_name")"#),
        "{fn_raw}"
    );

    // Struct fields default to camelCase; `rename_all = "none"` opts out; tuple structs do not error.
    let s_default = expand_str("", "pub struct User { pub first_name: String }").unwrap();
    let s_schema = extract_schema_const(&s_default).expect("camelCase schema emitted");
    assert_eq!(
        s_schema.field_js_name(None, "first_name"),
        Some("firstName")
    );
    let s_none = expand_str(
        r#"rename_all = "none""#,
        "pub struct User { pub first_name: String }",
    )
    .unwrap();
    assert_eq!(extract_schema_const(&s_none), None);
    let s_tuple = expand_str("", "pub struct Pt(pub i32, pub i32);").unwrap();
    assert_eq!(extract_schema_const(&s_tuple), None);

    // Enum: `#[js_export(rename_all = "...")]` renames variant names; struct-variant fields default to camelCase
    // and honor variant-level `#[js(rename_all = "none")]`.
    let e = expand_str(
        r#"rename_all = "kebab-case""#,
        r#"
        pub enum Action {
            SignIn { user_name: String },
            #[js(rename_all = "none")]
            RawEvent { raw_payload: String },
        }
        "#,
    )
    .unwrap();
    let e_schema = extract_schema_const(&e).expect("enum schema emitted");
    assert_eq!(e_schema.variant_js_name("SignIn"), Some("sign-in"));
    assert_eq!(e_schema.variant_js_name("RawEvent"), Some("raw-event"));
    assert_eq!(
        e_schema.field_js_name(Some("SignIn"), "user_name"),
        Some("userName")
    );
    assert_eq!(
        e_schema.field_js_name(Some("RawEvent"), "raw_payload"),
        None
    );
}

#[test]
fn multiple_impl_blocks_emit_distinct_drop_symbols_and_async_ctors_return_host_box() {
    use mires_marker_abi::export::parse_class_export;

    let impl_a = expand_str(
        "",
        r#"
        impl Client {
            pub fn new() -> Self { Self }
            pub fn try_open(url: &str) -> Option<Self> { let _ = url; None }
        }
        "#,
    )
    .unwrap();
    let impl_b = expand_str(
        "",
        r#"
        impl Client {
            pub async fn create(url: &str) -> Self { let _ = url; Self }
            pub async fn new(url: &str) -> Result<Self, JsError> { let _ = url; Ok(Self) }
            pub async fn find_opt(id: u32) -> Option<Self> { let _ = id; None }
        }
        "#,
    )
    .unwrap();

    // impl_a has sync `new` -> canonical `__drop`; impl_b has no sync `new` -> suffixed `__drop$<hash>`.
    assert!(
        impl_a.contains(r#"unsafe (export_name = "__mires_cls$Client$__drop")"#),
        "{impl_a}"
    );
    assert!(
        !impl_b.contains(r#"unsafe (export_name = "__mires_cls$Client$__drop")"#),
        "second impl block must not collide on canonical __drop:\n{impl_b}"
    );
    let drop_prefix = r#"unsafe (export_name = "__mires_cls$Client$__drop$"#;
    let start = impl_b
        .find(drop_prefix)
        .expect("suffixed drop symbol present")
        + r#"unsafe (export_name = ""#.len();
    let end = start + impl_b[start..].find('"').unwrap();
    let drop_sym = &impl_b[start..end];
    assert_eq!(
        parse_class_export(drop_sym),
        Some(("Client", ClassExportOp::Drop))
    );

    // Option<Self> sync factory maps into Option<HostBox<Client>> via StaticOptCtor.
    assert!(
        impl_a.contains(r#"unsafe (export_name = "__mires_cls$Client$__static_opt_ctor$tryOpen")"#),
        "{impl_a}"
    );
    assert!(
        impl_a.contains("-> Option < :: mires :: __export :: HostBox < Client > >"),
        "{impl_a}"
    );

    // Async static constructors (`create`, `new`, `find_opt`) box into HostBox<Client> inside TypedPromise.
    assert!(
        impl_b.contains(r#"unsafe (export_name = "__mires_cls$Client$__async_ctor$create")"#),
        "{impl_b}"
    );
    assert!(
        impl_b.contains("-> :: mires :: __export :: TypedPromise < :: mires :: __export :: HostBox < Client > >"),
        "{impl_b}"
    );
    assert!(
        impl_b.contains(r#"unsafe (export_name = "__mires_cls$Client$__async_ctor$new")"#),
        "{impl_b}"
    );
    assert!(
        impl_b.contains("-> :: mires :: __export :: TypedPromise < Result < :: mires :: __export :: HostBox < Client > , JsError > >"),
        "{impl_b}"
    );
    assert!(
        impl_b.contains(r#"unsafe (export_name = "__mires_cls$Client$__async_opt_ctor$findOpt")"#),
        "{impl_b}"
    );
    assert!(
        impl_b.contains("-> :: mires :: __export :: TypedPromise < Option < :: mires :: __export :: HostBox < Client > > >"),
        "{impl_b}"
    );
}

#[test]
fn async_fn_promotes_borrowed_slices_and_refs_and_supports_unchecked() {
    let expanded = expand_str(
        "unchecked",
        "pub async fn hash_bytes(data: &[u8], cfg: &Config) -> u32 { let _ = (data, cfg); 0 }",
    )
    .unwrap();
    assert!(
        expanded.contains(r#"unsafe (export_name = "hashBytes")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"unsafe (link_section = "mires.export.unchecked.v1")"#),
        "{expanded}"
    );
    assert!(
        expanded.contains("data : :: mires :: __export :: Vec < u8 >"),
        "{expanded}"
    );
    assert!(expanded.contains("data . as_slice ()"), "{expanded}");
    assert!(expanded.contains("cfg : Config"), "{expanded}");
    assert!(expanded.contains("& cfg"), "{expanded}");

    let impl_unchecked = expand_str(
        "",
        r#"
        impl Fast {
            #[js_export(unchecked)]
            pub fn hot_path(&self, x: i32) -> i32 { x }
        }
        "#,
    )
    .unwrap();
    assert!(
        impl_unchecked.contains(r#"unsafe (link_section = "mires.export.unchecked.v1")"#),
        "{impl_unchecked}"
    );
}

#[test]
fn js_export_propagates_cfg_to_wrappers_schemas_asserts_and_class_methods() {
    for item in [
        r#"#[cfg(feature = "a")] pub fn f() -> u32 { 1 }"#,
        r#"#[cfg(feature = "a")] pub async fn af() -> u32 { 1 }"#,
        r#"#[cfg(feature = "a")] pub struct S { #[js(default)] pub x: u32 }"#,
        r#"#[cfg(feature = "a")] #[js(tag = "kind")] pub enum E { A { #[js(default)] x: u32 } }"#,
        r#"#[cfg(feature = "a")] impl S { pub fn new() -> Self { S { x: 0 } } }"#,
    ] {
        let expanded = expand_str("", item).unwrap();
        let file = syn::parse_file(&expanded).expect("valid Rust");
        assert!(file.items.len() >= 2, "{expanded}");
        for emitted in &file.items[1..] {
            let rendered = quote::quote!(#emitted).to_string();
            assert!(
                rendered.starts_with(r#"# [cfg (feature = "a")]"#),
                "sibling item missing cfg gate: {rendered}"
            );
        }
    }

    let method_cfg = expand_str(
        "",
        r#"
        impl S {
            #[cfg(feature = "b")]
            pub fn only_b(&self) -> u32 { 1 }
        }
        "#,
    )
    .unwrap();
    syn::parse_file(&method_cfg).expect("method cfg parses as valid Rust");
    assert!(
        method_cfg.contains(r#"# [cfg (feature = "b")] const _ : () ="#),
        "{method_cfg}"
    );
}

#[test]
fn impl_export_allows_mutually_exclusive_cfg_methods_and_disambiguates_cfg_ctors() {
    let expanded = expand_str(
        "",
        r#"
        impl Counter {
            pub fn new(v: u32) -> Self { Self(v) }

            #[cfg(feature = "v2")]
            pub fn value(&self) -> u32 { self.0 * 2 }

            #[cfg(not(feature = "v2"))]
            pub fn value(&self) -> u32 { self.0 }
        }
        "#,
    )
    .expect("mutually-exclusive cfg methods must be accepted");
    syn::parse_file(&expanded).expect("valid Rust");
    assert!(
        expanded.contains(r#"# [cfg (feature = "v2")] const _ : () ="#),
        "{expanded}"
    );
    assert!(
        expanded.contains(r#"# [cfg (not (feature = "v2"))] const _ : () ="#),
        "{expanded}"
    );
    // Unconditional `new` still owns the canonical unsuffixed `__drop`.
    assert!(
        expanded.contains(r#"unsafe (export_name = "__mires_cls$Counter$__drop")"#),
        "{expanded}"
    );

    // True duplicates (same cfg or unconditional + gated) must still be rejected.
    let same_cfg_err = expand_str(
        "",
        r#"
        impl Counter {
            #[cfg(all(feature = "a", feature = "b"))]
            pub fn value(&self) -> u32 { 1 }

            #[core::cfg(feature = "b")]
            #[cfg(feature = "a")]
            pub fn value(&self) -> u32 { 2 }
        }
        "#,
    )
    .unwrap_err();
    assert!(
        same_cfg_err.contains("duplicate exported JS method `value`"),
        "{same_cfg_err}"
    );

    let uncond_err = expand_str(
        "",
        r#"
        impl Counter {
            pub fn value(&self) -> u32 { 1 }

            #[cfg(feature = "v2")]
            pub fn value(&self) -> u32 { 2 }
        }
        "#,
    )
    .unwrap_err();
    assert!(
        uncond_err.contains("duplicate exported JS method `value`"),
        "{uncond_err}"
    );

    // Two impl blocks with mutually-exclusive `#[cfg]` constructors must emit distinct suffixed
    // drop symbols rather than colliding on canonical `__drop`.
    let ctor_a = expand_str(
        "",
        r#"
        impl DualCtor {
            #[cfg(feature = "v2")]
            pub fn new() -> Self { Self }
        }
        "#,
    )
    .unwrap();
    let ctor_b = expand_str(
        "",
        r#"
        impl DualCtor {
            #[cfg(not(feature = "v2"))]
            pub fn new() -> Self { Self }
        }
        "#,
    )
    .unwrap();
    let canonical_drop = r#"unsafe (export_name = "__mires_cls$DualCtor$__drop")"#;
    assert!(!ctor_a.contains(canonical_drop), "{ctor_a}");
    assert!(!ctor_b.contains(canonical_drop), "{ctor_b}");
    let prefix = r#"unsafe (export_name = "__mires_cls$DualCtor$__drop$"#;
    let sym_a = ctor_a
        .split(prefix)
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    let sym_b = ctor_b
        .split(prefix)
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert_ne!(
        sym_a, sym_b,
        "mutually-exclusive cfg ctor drop symbols must differ"
    );
}

#[test]
fn export_struct_and_enum_propagate_field_and_variant_level_cfg() {
    let st = expand_str(
        r#"rename_all = "camelCase""#,
        r#"
        pub struct CfgDefaultStruct {
            pub x: u32,
            #[cfg(feature = "extra")]
            #[js(default)]
            pub missing: MissingType,
        }
        "#,
    )
    .unwrap();
    let _file = syn::parse_file(&st).expect("struct expansion parses as valid Rust");
    assert!(
        st.contains(r#"# [cfg (feature = "extra")] _mires_assert_default :: < MissingType > ()"#),
        "Default assertion must be gated by field cfg: {st}"
    );
    assert!(
        st.contains("__MIRES_ITEMS"),
        "schema const must filter cfg-gated fields at compile time: {st}"
    );

    let en = expand_str(
        r#"tag = "kind""#,
        r#"
        pub enum CfgDefaultEnum {
            #[cfg(feature = "v_extra")]
            Extra {
                #[cfg(feature = "f_extra")]
                #[js(default)]
                missing: MissingType,
            },
            Keep(u32),
        }
        "#,
    )
    .unwrap();
    let _file = syn::parse_file(&en).expect("enum expansion parses as valid Rust");
    assert!(
        en.contains(
            r#"# [cfg (feature = "v_extra")] # [cfg (feature = "f_extra")] _mires_assert_default :: < MissingType > ()"#
        ),
        "enum Default assertion must combine variant and field cfgs: {en}"
    );
}

#[test]
fn impl_rename_all_none_and_optional_new_classify_cleanly() {
    let opt_out = expand_str(
        r#"rename_all = "none""#,
        r#"
        impl Counter {
            pub fn new() -> Self { Self }
            pub fn get_count(&self) -> i32 { 0 }
            #[js_export(getter)]
            pub fn max_value(&self) -> i32 { 10 }
            #[js_export(setter)]
            pub fn set_max_value(&mut self, _v: i32) {}
            pub fn from_seed() -> Self { Self }
            pub fn api_version() -> u32 { 1 }
        }
        "#,
    )
    .unwrap();
    for sym in [
        "__mires_cls$Counter$__drop",
        "__mires_cls$Counter$new",
        "__mires_cls$Counter$get_count",
        "__mires_cls$Counter$__get$max_value",
        "__mires_cls$Counter$__set$max_value",
        "__mires_cls$Counter$__static_ctor$from_seed",
        "__mires_cls$Counter$__static$api_version",
    ] {
        let needle = format!(r#"unsafe (export_name = "{sym}")"#);
        assert!(opt_out.contains(&needle), "missing {needle}:\n{opt_out}");
    }

    // `pub fn new() -> Option<Self>` cannot be a primary JS constructor, so it classifies as
    // `StaticOptCtor("new")` and uses a disambiguated drop symbol.
    let opt_new = expand_str(
        "",
        "impl Maybe { pub fn new(ok: bool) -> Option<Self> { ok.then_some(Self) } }",
    )
    .unwrap();
    assert!(
        opt_new.contains(r#"unsafe (export_name = "__mires_cls$Maybe$__static_opt_ctor$new")"#),
        "{opt_new}"
    );
    assert!(
        !opt_new.contains(r#"unsafe (export_name = "__mires_cls$Maybe$__drop")"#),
        "{opt_new}"
    );
    assert!(
        opt_new.contains(r#"unsafe (export_name = "__mires_cls$Maybe$__drop$"#),
        "{opt_new}"
    );
}

#[test]
fn struct_and_enum_callback_arg_names_emit_schema_and_validate_arity_and_idents() {
    let expanded = expand_str(
        "",
        r#"
        pub struct SliderProps {
            #[js(arg = "nextCount")]
            pub on_change: JsCallback<(i32,), ()>,
            #[js(args("min", "max"))]
            pub on_range: Option<JsFn<(i32, i32), bool>>,
            #[js_export(args("reason"))]
            pub on_dispose: DisposableCallback<(String,), ()>,
            #[js(args())]
            pub on_reset: JsCallback<(), ()>,
        }
        "#,
    )
    .expect("valid callback arg names expand cleanly");
    assert!(!expanded.contains("# [js"), "{expanded}");
    assert!(!expanded.contains("# [js_export"), "{expanded}");
    let schema = extract_schema_const(&expanded).expect("emits __MIRES_EXPORT_SCHEMA");
    assert_eq!(
        schema.field_arg_names(None, "on_change"),
        Some(&["nextCount".to_owned()][..])
    );
    assert_eq!(
        schema.field_arg_names(None, "on_range"),
        Some(&["min".to_owned(), "max".to_owned()][..])
    );
    assert_eq!(
        schema.field_arg_names(None, "on_dispose"),
        Some(&["reason".to_owned()][..])
    );
    // 0-arg `args()` validates arity 0 == 0 without emitting an empty wire entry.
    assert_eq!(schema.field_arg_names(None, "on_reset"), None);

    // Combined with `#[derive(ToJs, FromJs)]`: strips `arg`/`args` from `#[js(..)]` while
    // retaining codec entries (`rename`) for the derive macro.
    let derived = expand_str(
        "",
        r#"
        #[derive(ToJs, FromJs)]
        pub struct FormHooks {
            #[js(rename = "onSubmit", arg = "payload")]
            pub submit_cb: JsCallback<(String,), ()>,
            #[js(args("x", "y"))]
            pub on_move: JsCallback<(f64, f64), ()>,
        }
        "#,
    )
    .expect("codec derive preserves rename and strips arg/args");
    assert!(
        derived.contains(r#"# [js (rename = "onSubmit")]"#),
        "rename must remain for ToJs/FromJs:\n{derived}"
    );
    assert!(
        !derived.contains(r#"arg = "payload""#) && !derived.contains(r#"args ("x" , "y")"#),
        "arg/args must be stripped before codec derives:\n{derived}"
    );
    let derived_schema = extract_schema_const(&derived).expect("emits schema");
    assert_eq!(
        derived_schema.field_js_name(None, "submit_cb"),
        Some("onSubmit")
    );
    assert_eq!(
        derived_schema.field_arg_names(None, "submit_cb"),
        Some(&["payload".to_owned()][..])
    );
    assert_eq!(
        derived_schema.field_arg_names(None, "on_move"),
        Some(&["x".to_owned(), "y".to_owned()][..])
    );

    // Enum variant callback fields emit variant-scoped arg names.
    let enum_expanded = expand_str(
        r#"tag = "kind""#,
        r#"
        pub enum Action {
            Move {
                #[js(args("x", "y"))]
                handler: JsCallback<(i32, i32), ()>,
            },
            Reset(#[js(arg = "force")] JsCallback<(bool,), ()>),
        }
        "#,
    )
    .expect("enum callback arg names expand");
    let enum_schema = extract_schema_const(&enum_expanded).expect("emits enum schema");
    assert_eq!(
        enum_schema.field_arg_names(Some("Move"), "handler"),
        Some(&["x".to_owned(), "y".to_owned()][..])
    );
    assert_eq!(
        enum_schema.field_arg_names(Some("Reset"), "0"),
        Some(&["force".to_owned()][..])
    );

    // Reject invalid identifiers, reserved words, duplicate names, non-callback fields, and wrong arity.
    for (item, expected_err) in [
        (
            r#"pub struct S { #[js(arg = "123bad")] pub cb: JsCallback<(i32,), ()> }"#,
            "not a valid JavaScript parameter identifier",
        ),
        (
            r#"pub struct S { #[js(arg = "class")] pub cb: JsCallback<(i32,), ()> }"#,
            "JavaScript reserved word",
        ),
        (
            r#"pub struct S { #[js(arg = "arguments")] pub cb: JsCallback<(i32,), ()> }"#,
            "JavaScript reserved word",
        ),
        (
            r#"pub struct S { #[js(args("x", "x"))] pub cb: JsCallback<(i32, i32), ()> }"#,
            "duplicate callback parameter name `x`",
        ),
        (
            r#"pub struct S { #[js(arg = "next")] pub count: i32 }"#,
            "can only be used on callback fields",
        ),
        (
            r#"pub struct S { #[js(arg = "next")] pub cb: JsCallback<(), ()> }"#,
            "callback takes 0 arguments, but 1 parameter name",
        ),
        (
            r#"pub struct S { #[js(args("a", "b"))] pub cb: JsCallback<(i32,), ()> }"#,
            "callback takes 1 argument, but 2 parameter names",
        ),
        (
            r#"pub struct S { #[js(arg = "a")] pub cb: JsCallback<(i32, i32), ()> }"#,
            "callback takes 2 arguments, but 1 parameter name",
        ),
        (
            r#"pub struct S { #[js(skip, arg = "a")] pub cb: JsCallback<(i32,), ()> }"#,
            "cannot be combined with `skip`",
        ),
    ] {
        let err = expand_str("", item).unwrap_err();
        assert!(
            err.contains(expected_err),
            "expected `{expected_err}` for `{item}`, got: {err}"
        );
    }
}

#[test]
fn client_export_flag_encodes_sections_and_rejects_invalid_placements() {
    let sync_fn = expand_str("client", "pub fn use_store() -> i32 { 1 }").unwrap();
    syn::parse_file(&sync_fn).unwrap();
    assert!(
        sync_fn.contains(r#"unsafe (link_section = "mires.export.v1.client")"#),
        "{sync_fn}"
    );

    let unchecked_fn =
        expand_str("client, unchecked", "pub fn use_fast(x: i32) -> i32 { x }").unwrap();
    syn::parse_file(&unchecked_fn).unwrap();
    assert!(
        unchecked_fn.contains(r#"unsafe (link_section = "mires.export.unchecked.v1.client")"#),
        "{unchecked_fn}"
    );

    let raw_fn = expand_str("raw, client", "pub fn use_raw() -> i32 { 1 }").unwrap();
    syn::parse_file(&raw_fn).unwrap();
    assert!(
        raw_fn.contains(r#"unsafe (link_section = "mires.client.v1")"#),
        "{raw_fn}"
    );

    let chunk_fn = expand_str(
        r#"client, chunk = "widget""#,
        "pub fn use_widget() -> i32 { 1 }",
    )
    .unwrap();
    syn::parse_file(&chunk_fn).unwrap();
    assert!(
        chunk_fn.contains(r#"unsafe (link_section = "mires.export.v1.chunk.widget.client")"#),
        "{chunk_fn}"
    );

    let async_fn = expand_str("client", "pub async fn load_client() -> i32 { 1 }").unwrap();
    syn::parse_file(&async_fn).unwrap();
    assert!(
        async_fn.contains(r#"unsafe (link_section = "mires.export.v1.client")"#),
        "{async_fn}"
    );

    let impl_cls = expand_str(
        "client",
        r#"
        impl Store {
            pub fn new() -> Self { Self }
            #[js_export(unchecked)]
            pub fn value(&self) -> i32 { 1 }
        }
        "#,
    )
    .unwrap();
    syn::parse_file(&impl_cls).unwrap();
    assert!(
        impl_cls.contains(r#"unsafe (link_section = "mires.export.v1.client")"#),
        "{impl_cls}"
    );
    assert!(
        impl_cls.contains(r#"unsafe (link_section = "mires.export.unchecked.v1.client")"#),
        "{impl_cls}"
    );

    for (attr, item, expected) in [
        ("client = true", "pub fn f() {}", "takes no value"),
        ("client, client", "pub fn f() {}", "duplicate `client`"),
        (
            "client",
            "pub struct S { pub x: i32 }",
            "not supported on `#[js_export]` structs",
        ),
        (
            "client",
            "pub enum E { A }",
            "not supported on `#[js_export]` enums",
        ),
        (
            "",
            "impl S { #[js_export(client)] pub fn m(&self) {} }",
            "must be placed on the `#[js_export] impl` block",
        ),
    ] {
        let err = expand_str(attr, item).unwrap_err();
        assert!(
            err.contains(expected),
            "expected `{expected}` for `#[js_export({attr})]` on `{item}`, got: {err}"
        );
    }
}
