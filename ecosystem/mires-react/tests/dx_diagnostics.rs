//! Empirical rustc diagnostic regression tests for `#[component]`, `extern_components!`,
//! built-in boundaries, string-literal prop typo hints, and closure prop inference.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

struct TempCrateDir(PathBuf);

impl TempCrateDir {
    fn new(label: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mires-react-dx-diag-{label}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join("src")).expect("create temp crate src dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCrateDir {
    fn drop(&mut self) {
        if self.0.exists() {
            if let Err(err) = std::fs::remove_dir_all(&self.0) {
                eprintln!(
                    "warning: failed to remove temp crate dir {}: {err}",
                    self.0.display()
                );
            }
        }
    }
}

fn run_cargo_check(label: &str, lib_rs: &str) -> (bool, String) {
    let crate_dir = TempCrateDir::new(label);
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ecosystem_dir = manifest_dir
        .parent()
        .expect("ecosystem dir is parent of mires-react");
    let repo_root = ecosystem_dir
        .parent()
        .expect("repo root is parent of ecosystem");
    let toml_path = |p: &Path| p.to_string_lossy().replace('\\', "/");

    let cargo_toml = format!(
        "[workspace]\n\n\
         [package]\n\
         name = \"react_dx_diag\"\n\
         version = \"0.1.0\"\n\
         edition = \"2021\"\n\n\
         [dependencies]\n\
         mires = {{ path = \"{}\" }}\n\
         mires-react = {{ path = \"{}\" }}\n",
        toml_path(&repo_root.join("mires")),
        toml_path(&manifest_dir),
    );
    std::fs::write(crate_dir.path().join("Cargo.toml"), cargo_toml).expect("write Cargo.toml");
    std::fs::write(crate_dir.path().join("src").join("lib.rs"), lib_rs).expect("write lib.rs");

    let shared_target_dir = std::env::temp_dir().join("mires-react-dx-diag-target");
    let output = Command::new(env!("CARGO"))
        .arg("check")
        .arg("--offline")
        .arg("--manifest-path")
        .arg(crate_dir.path().join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", &shared_target_dir)
        .output()
        .expect("invoke cargo check");

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), stderr)
}

#[test]
fn prop_typo_hints_suggest_real_prop_names_without_mires_lit_prefix() {
    // 1. Positive smoke: valid string-literal props, typed numeric props, `#[prop(into)]`,
    //    generics, `Callback<T>` / `Callback<()>` / `Option<Callback<T>>` closures, and
    //    `extern_components!` all compile cleanly.
    let (ok, stderr) = run_cargo_check(
        "positive",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Card(
    title: String,
    count: i32,
    #[prop(into)] subtitle: String,
    on_change: Callback<i32>,
    on_click: Callback<()>,
    on_opt: Option<Callback<String>>,
) -> Element {
    let _ = (title, count, subtitle, on_change, on_click, on_opt);
    rsx! { <div /> }
}

#[component]
pub fn Picker<T: Clone + 'static>(items: Vec<T>, on_select: Callback<T>) -> Element {
    let _ = (items, on_select);
    rsx! { <div /> }
}

extern_components! {
    module = "ui";
    pub fn ExternComp(title: String, variant: Option<String>);
}

pub fn valid(cb: Callback<String>) -> Element {
    rsx! {
        <div>
            <Card
                title="Hello"
                count={1}
                subtitle="World"
                on_change={move |n| { let _ = n.abs(); }}
                on_click={move || {}}
                on_opt={move |s| { let _ = s.len(); }}
            />
            <Card
                title="Hello"
                count={2}
                subtitle="World"
                on_change={Callback::new(|n| { let _ = n + 1; })}
                on_click={move |_| {}}
                on_opt={Some(cb)}
            />
            <Card
                title="Hello"
                count={3}
                subtitle="World"
                on_change={move |n| { let _ = n + 1; }}
                on_click={move || {}}
                on_opt={None}
            />
            <Picker items={vec![1_i32, 2]} on_select={move |n| { let _ = n.abs(); }} />
            <ExternComp title="Hi" variant="primary" />
        </div>
    }
}
"#,
    );
    assert!(ok, "valid DX smoke crate should compile:\n{stderr}");

    // 2. `<Card titel="Hello" />` suggests `title` and never mentions `__mires_lit_`.
    let (ok, stderr) = run_cargo_check(
        "card-lit-typo",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Card(title: String, count: i32) -> Element {
    let _ = (title, count);
    rsx! { <div /> }
}

pub fn bad() -> Element {
    rsx! { <Card titel="Hello" count={1} /> }
}
"#,
    );
    assert!(!ok, "typo prop must fail to compile");
    assert!(
        stderr.contains("no method named `titel`"),
        "expected `no method named \\`titel\\`` in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("title"),
        "expected suggestion mentioning `title` in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak internal `__mires_lit_` method names:\n{stderr}"
    );

    // 3. `<Card count="123" />` gives a clean type mismatch (`expected `i32`, found `&str``)
    //    instead of `no method named __mires_lit_count`.
    let (ok, stderr) = run_cargo_check(
        "card-primitive-lit-mismatch",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Card(title: String, count: i32) -> Element {
    let _ = (title, count);
    rsx! { <div /> }
}

pub fn bad() -> Element {
    rsx! { <Card title="Hello" count="123" /> }
}
"#,
    );
    assert!(!ok, "string literal for i32 prop must fail to compile");
    assert!(
        stderr.contains("expected `i32`, found `&str`")
            || (stderr.contains("i32") && stderr.contains("&str")),
        "expected clean type mismatch for `count=\"123\"`:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak `__mires_lit_`:\n{stderr}"
    );

    // 4. `<Card titel={x} />` (braced typo) suggests `title` and never mentions `__mires_lit_`.
    let (ok, stderr) = run_cargo_check(
        "card-expr-typo",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Card(title: String) -> Element {
    let _ = title;
    rsx! { <div /> }
}

pub fn bad(x: String) -> Element {
    rsx! { <Card titel={x} /> }
}
"#,
    );
    assert!(!ok, "braced typo prop must fail to compile");
    assert!(
        stderr.contains("no method named `titel`") && stderr.contains("title"),
        "expected `titel` -> `title` suggestion in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak `__mires_lit_`:\n{stderr}"
    );

    // 5. `<Card on_chang={move |n| n.abs()} />` suggests `on_change` with zero `__mires_lit_`.
    let (ok, stderr) = run_cargo_check(
        "card-closure-typo",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Card(on_change: Callback<i32>) -> Element {
    let _ = on_change;
    rsx! { <div /> }
}

pub fn bad() -> Element {
    rsx! { <Card on_chang={move |n: i32| { let _ = n.abs(); }} /> }
}
"#,
    );
    assert!(!ok, "closure typo prop must fail to compile");
    assert!(
        stderr.contains("no method named `on_chang`") && stderr.contains("on_change"),
        "expected `on_chang` -> `on_change` suggestion in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak `__mires_lit_`:\n{stderr}"
    );

    // 6. `<ExternComp titel="Hello" />` suggests `title` and never mentions `__mires_lit_`.
    let (ok, stderr) = run_cargo_check(
        "extern-lit-typo",
        r#"
use mires_react::prelude::*;

extern_components! {
    module = "ui";
    pub fn ExternComp(title: String, variant: Option<String>);
}

pub fn bad() -> Element {
    rsx! { <ExternComp titel="Hello" /> }
}
"#,
    );
    assert!(!ok, "extern component typo prop must fail to compile");
    assert!(
        stderr.contains("no method named `titel`"),
        "expected `no method named \\`titel\\`` in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("title"),
        "expected suggestion mentioning `title` in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak `__mires_lit_`:\n{stderr}"
    );

    // 7. Zero-param component `<Empty titel="Hello" />` reports `no method named `titel`` cleanly.
    let (ok, stderr) = run_cargo_check(
        "zero-param-lit-typo",
        r#"
use mires_react::prelude::*;

#[component]
pub fn Empty() -> Element {
    rsx! { <div /> }
}

pub fn bad() -> Element {
    rsx! { <Empty titel="Hello" /> }
}
"#,
    );
    assert!(
        !ok,
        "zero-param component unknown prop must fail to compile"
    );
    assert!(
        stderr.contains("no method named `titel`"),
        "expected `no method named \\`titel\\`` in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_") && !stderr.contains("IntoLitBuilder"),
        "zero-param component typo must not leak `__mires_lit_` or `IntoLitBuilder`:\n{stderr}"
    );

    // 8. Built-in `<Suspense fallbck="Loading..." />` suggests `fallback` without `__mires_lit_`.
    let (ok, stderr) = run_cargo_check(
        "suspense-lit-typo",
        r#"
use mires_react::prelude::*;

pub fn bad() -> Element {
    rsx! { <Suspense fallbck="Loading..."><div /></Suspense> }
}
"#,
    );
    assert!(!ok, "Suspense typo prop must fail to compile");
    assert!(
        stderr.contains("no method named `fallbck`") && stderr.contains("fallback"),
        "expected `fallbck` -> `fallback` suggestion in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("__mires_lit_"),
        "stderr must never leak `__mires_lit_`:\n{stderr}"
    );
}

#[test]
fn type_based_callback_resolution_handles_bare_aliases_fn_ptrs_and_user_callbacks() {
    // 1. Positive: bare Callback, Option<Callback>, Callback<i32>, Callback<(i32, i32)>,
    //    #[prop(args(...))], type aliases, fn(i32) -> i32, AND user-defined struct Callback /
    //    struct Callback<T> all compile cleanly in both #[component] and #[component(export)].
    let (ok, stderr) = run_cargo_check(
        "type-based-callbacks-positive",
        r#"
use mires_react::prelude::*;

type OnClose = Callback;
type OnChange = Callback<i32>;

#[component(export)]
pub fn ExportDialog(
    on_close: Callback,
    opt_close: Option<Callback>,
    on_alias_close: OnClose,
    on_alias_change: OnChange,
    #[prop(arg = "next")] on_change: Callback<i32>,
    #[prop(args("min", "max"))] on_range: Option<Callback<(i32, i32)>>,
) -> Element {
    let _ = (on_close, opt_close, on_alias_close, on_alias_change, on_change, on_range);
    rsx! { <div /> }
}

#[component]
pub fn FnPropComp(f: fn(i32) -> i32, opt_f: Option<fn(i32) -> i32>) -> Element {
    let _ = (f, opt_f);
    rsx! { <div /> }
}

#[component]
pub fn AliasComp(cb: OnChange, on_close: OnClose) -> Element {
    let _ = (cb, on_close);
    rsx! { <div /> }
}

mod user_generic {
    use mires_react::prelude::{component, rsx, Element};

    #[derive(Clone)]
    pub struct Callback<T>(pub T);

    #[component]
    pub fn UserGeneric(cb: Callback<i32>, opt: Option<Callback<String>>) -> Element {
        let _ = (cb, opt);
        rsx! { <div /> }
    }

    #[component(export)]
    pub fn ExportUserGeneric(cb: Callback<i32>, opt: Option<Callback<String>>) -> Element {
        let _ = (cb, opt);
        rsx! { <div /> }
    }

    pub fn ok() -> Element {
        rsx! { <UserGeneric cb={Callback(1)} opt={Callback(String::from("a"))} /> }
    }
}

pub fn ok(set_count: StateSetter<i32>) -> Element {
    rsx! {
        <div>
            <ExportDialog
                on_close={move || set_count.set(0)}
                opt_close={move || set_count.set(1)}
                on_alias_close={move |_| set_count.set(2)}
                on_alias_change={move |n| set_count.set(n.abs())}
                on_change={move |n| set_count.set(n + 1)}
                on_range={move |(a, b)| set_count.set(a + b)}
            />
            <AliasComp cb={move |n| set_count.set(n.abs())} on_close={move || {}} />
            <FnPropComp f={|x| x + 1} opt_f={|x| x * 2} />
            {user_generic::ok()}
        </div>
    }
}
"#,
    );
    assert!(
        ok,
        "type-based callback positive crate must compile:\n{stderr}"
    );

    // 2. Negative: #[prop(arg = "x")] on a user-defined generic `struct Callback<T>` in
    //    #[component(export)] must fail loudly at compile time via DecodeSpreadCallbackProp.
    let (ok, stderr) = run_cargo_check(
        "user-callback-prop-arg-rejected",
        r#"
use mires_react::prelude::{component, rsx, Element};

#[derive(Clone)]
pub struct Callback<T>(pub T);

#[component(export)]
pub fn BadExport(#[prop(arg = "x")] cb: Callback<i32>) -> Element {
    let _ = cb;
    rsx! { <div /> }
}
"#,
    );
    assert!(
        !ok,
        "#[prop(arg = \"x\")] on user-defined struct Callback<T> must fail to compile"
    );
    assert!(
        stderr.contains("not valid for") || stderr.contains("DecodeSpreadCallbackProp"),
        "expected clear compile-time arity/callback error:\n{stderr}"
    );
}

#[test]
fn expected_type_inference_compiles_for_component_default_option_and_extern_props() {
    let (ok, stderr) = run_cargo_check(
        "blocker1-expected-type-inference",
        r#"
use std::rc::Rc;
use mires_react::prelude::*;

#[derive(Clone, Default)]
pub struct Cfg {
    pub retries: u32,
}

#[derive(Clone)]
pub struct Item {
    pub id: u32,
}

#[derive(Clone)]
pub struct Target {
    pub id: u32,
}

impl From<Item> for Target {
    fn from(item: Item) -> Self {
        Self { id: item.id }
    }
}

type OnUser = Callback<i32>;

#[component]
pub fn RequiredAll(
    title: String,
    s: i32,
    v: Vec<i32>,
    c: Cfg,
    r: Rc<dyn Fn(i32) -> i32>,
    item: Target,
) -> Element {
    let _ = (title, s, v, c.retries, r(1), item.id);
    rsx! { <div /> }
}

#[component]
pub fn DefaultedAll(
    #[prop(default)] title: String,
    #[prop(default)] s: i32,
    #[prop(default)] v: Vec<i32>,
    #[prop(default)] c: Cfg,
    #[prop(default = Rc::new(|n| n))] r: Rc<dyn Fn(i32) -> i32>,
    #[prop(default = Target { id: 0 })] item: Target,
) -> Element {
    let _ = (title, s, v, c.retries, r(1), item.id);
    rsx! { <div /> }
}

#[component]
pub fn OptionalAll(
    title: Option<String>,
    s: Option<i32>,
    v: Option<Vec<i32>>,
    c: Option<Cfg>,
    item: Option<Target>,
) -> Element {
    let _ = (title, s, v, c, item);
    rsx! { <div /> }
}

#[component]
pub fn List(v: Vec<i32>) -> Element {
    let _ = v;
    rsx! { <ul /> }
}

mires_react::extern_components! {
    module = "ext-infer";

    pub fn ExtList(
        title: String,
        items: Vec<i32>,
        cfg: Cfg,
        render: Rc<dyn Fn(i32) -> i32>,
        item: Target,
        on_close: Callback,
        on_user: OnUser,
    );
}

pub fn ok(x: &str) -> Element {
    let v1 = [1_i32, 2].into_iter().collect();
    let v2 = [3_i32, 4].into_iter().collect();
    let v3 = [5_i32, 6].into_iter().collect();
    rsx! {
        <div>
            <RequiredAll
                title={"x".into()}
                s={x.parse().unwrap()}
                v={[1_i32, 2].into_iter().collect()}
                c={Default::default()}
                r={Rc::new(|n| n + 1)}
                item={Item { id: 1 }.into()}
            />
            <List v={v1} />
            <DefaultedAll
                title={"x".into()}
                s={x.parse().unwrap()}
                v={[1_i32, 2].into_iter().collect()}
                c={Default::default()}
                r={Rc::new(|n| n + 1)}
                item={Item { id: 2 }.into()}
            />
            <OptionalAll
                title={Some("x".into())}
                s={Some(x.parse().unwrap())}
                v={Some([1_i32, 2].into_iter().collect())}
                c={Some(Default::default())}
                item={Some(Item { id: 3 }.into())}
            />
            <OptionalAll v={Some(v2)} />
            <ExtList
                title={"x".into()}
                items={v3}
                cfg={Default::default()}
                render={Rc::new(|n| n + 1)}
                item={Item { id: 4 }.into()}
                on_close={move || {}}
                on_user={move |n| { let _ = n.abs(); }}
            />
        </div>
    }
}
"#,
    );
    assert!(
        ok,
        "Blocker #1 expected-type inference crate must compile:\n{stderr}"
    );
}
