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
