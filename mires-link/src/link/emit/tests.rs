use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use mires_jsast::artifact::ValidatedManifest;
use mires_jsast::dts::{try_encode_class_export, try_encode_default_export, ClassExportOp};

use crate::diag::Sink;
use crate::item::{prologue, ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::semantic::{BodySemantic, CallSemantic, HostPayload};
use crate::jir::types::{TypeId, TypeKind};
use crate::jir::Body;
use crate::jslex::TokenKind;
use crate::opts::{OptimizerConfig, Opts, RuntimeDelivery};
use crate::runtime_emit::BoxSymMode;

use super::super::partition::CguPartitionMap;
use super::artifacts::{
    build_deployment_manifest, collect_dynamic_relative_imports, finalize_deployment_manifest,
    has_dynamic_import_candidate, root_identity,
};
use super::emitted::{EmittedItem, PrintedUnit, Unit, UnitDest};
use super::print::{
    compute_item_renames, compute_item_renames_with_single_use, print_units, print_units_with_opts,
    rename_unit_items,
};
use super::runtime::{
    collect_idents_borrowed, collect_program_idents, format_wasm_bindgen_error, has_bare_rt_ref,
    host_call_may_expose_box_sym, is_wasm_bindgen_symbol, items_have_bare_rt_ref,
    select_box_sym_mode, select_box_sym_mode_with_prescan, shim_import,
    source_may_use_signed_byte_views, InlineRuntime,
};
use super::stubs::{
    stub_missing_checked, stub_missing_checked_with_live, GETRANDOM_V02_CUSTOM,
    GETRANDOM_V03_CUSTOM,
};

fn make_exported_link_fn(name: String, js: String) -> LinkItem {
    LinkItem {
        name: JsName::new(name.clone()),
        kind: ItemKind::Fn,
        js,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::exported(JsName::new(name.clone())),
        debug_path: name,
        crate_name: "demo".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn make_exported_fn(name: String, js: String) -> EmittedItem {
    EmittedItem::from_link_item(make_exported_link_fn(name, js), &CguPartitionMap::default())
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mires-link-{tag}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn default_export_fn_emits_esm_minified_script_and_manifest_exports() {
    let dir = temp_dir("default-fn");
    let sym = try_encode_default_export("greet").unwrap();
    let default_fn = make_exported_fn(
        sym.clone(),
        format!("function {sym}(who) {{ return \"hi \" + who; }}\n"),
    );
    let helper_fn = make_exported_fn(
        "helper".to_owned(),
        "function helper() { return 7; }\n".to_owned(),
    );

    let esm_path = dir.join("entry.mjs");
    let esm_opts = Opts::default().with_runtime(RuntimeDelivery::None);
    let dcx = Sink::new();
    let unit = Unit {
        label: "entry".to_owned(),
        dest: UnitDest::File(esm_path.clone()),
        items: vec![&default_fn, &helper_fn],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let printed = print_units_with_opts(&dcx, &esm_opts, &BTreeMap::new(), &[unit], false);
    assert_eq!(dcx.errors(), 0);
    let esm_text = &printed[0].text;
    assert!(
        esm_text.contains("export { helper, __mires_default$greet as default };\n"),
        "{esm_text}"
    );
    assert_eq!(
        printed[0].artifacts["entry.mjs"].exports,
        BTreeSet::from(["default".to_owned(), "helper".to_owned()])
    );
    fs::write(&esm_path, esm_text).expect("write esm");

    // Minified ESM keeps valid `as default` syntax.
    let min_path = dir.join("entry.min.mjs");
    let min_opts = Opts::default()
        .with_runtime(RuntimeDelivery::None)
        .with_minify(crate::opts::MinifyMode::All);
    let dcx_m = Sink::new();
    let min_unit = Unit {
        label: "entry".to_owned(),
        dest: UnitDest::File(min_path.clone()),
        items: vec![&default_fn, &helper_fn],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let min_printed =
        print_units_with_opts(&dcx_m, &min_opts, &BTreeMap::new(), &[min_unit], false);
    assert_eq!(dcx_m.errors(), 0);
    let min_text = &min_printed[0].text;
    assert!(
        min_text.contains("export{helper,__mires_default$greet as default};\n"),
        "{min_text}"
    );
    fs::write(&min_path, min_text).expect("write min esm");

    let runner = dir.join("check.mjs");
    fs::write(
        &runner,
        "\
import assert from 'node:assert';
import greet, { helper } from './entry.mjs';
import greetMin, { helper as helperMin } from './entry.min.mjs';
assert.strictEqual(greet('world'), 'hi world');
assert.strictEqual(helper(), 7);
assert.strictEqual(greetMin('min'), 'hi min');
assert.strictEqual(helperMin(), 7);
",
    )
    .expect("write runner");
    let out = Command::new("node").arg(&runner).output().expect("node");
    assert!(
        out.status.success(),
        "node ESM default fn failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn default_export_class_emits_clean_class_esm_and_manifest_exports() {
    let dir = temp_dir("default-cls");
    let wire_cls = try_encode_default_export("App").unwrap();
    let drop_sym = try_encode_class_export(&wire_cls, ClassExportOp::Drop).unwrap();
    let ctor_sym = try_encode_class_export(&wire_cls, ClassExportOp::Ctor).unwrap();
    let get_sym = try_encode_class_export(&wire_cls, ClassExportOp::Method("value")).unwrap();
    let from_sym =
        try_encode_class_export(&wire_cls, ClassExportOp::StaticCtor("fromZero")).unwrap();

    let state = EmittedItem {
        name: JsName::new("__slots".to_owned()),
        kind: ItemKind::Static,
        js: "let __slots = [];\n".to_owned(),
        refs: BTreeSet::new(),
        linkage: Linkage::internal(),
        debug_path: "__slots".to_owned(),
        crate_name: "demo".to_owned(),
        map: ItemMap::default(),
        dts: None,
        root_item_id: None,
        fn_abi_params: None,
        has_jir_summary: false,
        cgu_bucket: None,
        lex_facts: None,
    };
    let cls_drop = make_exported_fn(
        drop_sym.clone(),
        format!("function {drop_sym}(p) {{ __slots[p] = null; }}\n"),
    );
    let cls_ctor = make_exported_fn(
        ctor_sym.clone(),
        format!("function {ctor_sym}(v) {{ __slots.push(v); return __slots.length - 1; }}\n"),
    );
    let cls_get = make_exported_fn(
        get_sym.clone(),
        format!("function {get_sym}(p) {{ return __slots[p]; }}\n"),
    );
    let cls_from = make_exported_fn(
        from_sym.clone(),
        format!("function {from_sym}() {{ __slots.push(0); return __slots.length - 1; }}\n"),
    );
    let helper_fn = make_exported_fn(
        "helper".to_owned(),
        "function helper() { return 42; }\n".to_owned(),
    );

    let items = vec![
        &state, &cls_drop, &cls_ctor, &cls_get, &cls_from, &helper_fn,
    ];
    let esm_path = dir.join("app.mjs");
    let esm_opts = Opts::default().with_runtime(RuntimeDelivery::None);
    let dcx = Sink::new();
    let printed = print_units_with_opts(
        &dcx,
        &esm_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "app".to_owned(),
            dest: UnitDest::File(esm_path.clone()),
            items: items.clone(),
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx.errors(), 0);
    let esm_text = &printed[0].text;
    assert!(esm_text.contains("class App {\n"), "{esm_text}");
    assert!(!esm_text.contains("class __mires_default$"), "{esm_text}");
    assert!(
        esm_text.contains("export { helper, App as default };\n"),
        "{esm_text}"
    );
    assert_eq!(
        printed[0].artifacts["app.mjs"].exports,
        BTreeSet::from(["default".to_owned(), "helper".to_owned()])
    );
    fs::write(&esm_path, esm_text).expect("write app.mjs");

    let runner = dir.join("check_cls.mjs");
    fs::write(
        &runner,
        "\
import assert from 'node:assert';
import App, { helper } from './app.mjs';
const a = new App(10);
assert.ok(a instanceof App);
assert.strictEqual(a.value(), 10);
a.free();
assert.throws(() => a.value(), /App was already freed/);
const z = App.fromZero();
assert.ok(z instanceof App);
assert.strictEqual(z.value(), 0);
z.free();
assert.strictEqual(helper(), 42);
",
    )
    .expect("write runner");
    let out = Command::new("node").arg(&runner).output().expect("node");
    assert!(
        out.status.success(),
        "node ESM default class failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_default_exports_emit_diagnostic_and_single_default_clause() {
    let fn_a_sym = try_encode_default_export("alpha").unwrap();
    let fn_b_sym = try_encode_default_export("beta").unwrap();
    let fn_a = make_exported_fn(fn_a_sym.clone(), format!("function {fn_a_sym}() {{}}\n"));
    let fn_b = make_exported_fn(fn_b_sym.clone(), format!("function {fn_b_sym}() {{}}\n"));

    let wire_a = try_encode_default_export("AppA").unwrap();
    let wire_b = try_encode_default_export("AppB").unwrap();
    let cls_a_drop = make_exported_fn(
        try_encode_class_export(&wire_a, ClassExportOp::Drop).unwrap(),
        "function __a_drop() {}\n".to_owned(),
    );
    let cls_a_ctor = make_exported_fn(
        try_encode_class_export(&wire_a, ClassExportOp::Ctor).unwrap(),
        "function __a_ctor() {}\n".to_owned(),
    );
    let cls_b_drop = make_exported_fn(
        try_encode_class_export(&wire_b, ClassExportOp::Drop).unwrap(),
        "function __b_drop() {}\n".to_owned(),
    );
    let cls_b_ctor = make_exported_fn(
        try_encode_class_export(&wire_b, ClassExportOp::Ctor).unwrap(),
        "function __b_ctor() {}\n".to_owned(),
    );

    let esm_opts = Opts::default().with_runtime(RuntimeDelivery::None);

    // 1. Two default functions -> 1 error, only 1 `as default`.
    let dcx1 = Sink::new();
    let out1 = print_units_with_opts(
        &dcx1,
        &esm_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "dup_fns".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&fn_a, &fn_b],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx1.errors(), 1);
    assert_eq!(out1[0].text.matches("as default").count(), 1);

    // 2. Two multi-method default classes -> 1 error (not duplicated per method), 1 `as default`.
    let dcx2 = Sink::new();
    let out2 = print_units_with_opts(
        &dcx2,
        &esm_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "dup_cls".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&cls_a_drop, &cls_a_ctor, &cls_b_drop, &cls_b_ctor],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx2.errors(), 1);
    assert_eq!(out2[0].text.matches("as default").count(), 1);

    // 3. Default class + default function -> 1 error, 1 `as default`.
    let dcx3 = Sink::new();
    let out3 = print_units_with_opts(
        &dcx3,
        &esm_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "dup_mixed".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&cls_a_drop, &cls_a_ctor, &fn_a],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx3.errors(), 1);
    assert_eq!(out3[0].text.matches("as default").count(), 1);
}

#[test]
fn collect_dynamic_relative_imports_and_binds_in_deployment_manifest() {
    let sample = r#"
            // import("./commented.mjs")
            /* import('./block_comment.js') */
            const literal = 'import("./in_string.mjs")';
            obj.import("./method_call.mjs");
            obj?.import('./opt_chain.mjs');
            function load(name) {
                import("node:fs");
                import("../parent.mjs");
                import("./" + name + ".mjs");
                import("./counter.mjs");
                return import('./widget.js').then(() => import("./nested/lazy.mjs", { with: {} }));
            }
        "#;
    let found = collect_dynamic_relative_imports(sample);
    assert_eq!(
        found,
        BTreeSet::from([
            "./counter.mjs".to_owned(),
            "./nested/lazy.mjs".to_owned(),
            "./widget.js".to_owned(),
        ])
    );

    let dir = temp_dir("dynamic-import-manifest");
    let entry_path = dir.join("entry.mjs");
    let counter_path = dir.join("counter.mjs");
    let load_fn = make_exported_fn(
        "load_counter".to_owned(),
        "function load_counter() { return import(\"./counter.mjs\"); }\n".to_owned(),
    );
    let counter_fn = make_exported_fn(
        "inc".to_owned(),
        "function inc(x) { return x + 1; }\n".to_owned(),
    );
    let opts = Opts::default().with_runtime(RuntimeDelivery::None);
    let dcx = Sink::new();
    let units = vec![
        Unit {
            label: "entry".to_owned(),
            dest: UnitDest::File(entry_path.clone()),
            items: vec![&load_fn],
            exports: BTreeSet::new(),
            test_main: None,
        },
        Unit {
            label: "counter".to_owned(),
            dest: UnitDest::File(counter_path),
            items: vec![&counter_fn],
            exports: BTreeSet::new(),
            test_main: None,
        },
    ];
    let mut printed = print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &units, false);
    assert_eq!(dcx.errors(), 0);
    assert_eq!(
        printed[0].artifacts["entry.mjs"]
            .imports
            .get("./counter.mjs"),
        Some(&None),
        "artifact_records must record static dynamic import before finalization"
    );

    let mut deployment = build_deployment_manifest(
        &opts,
        &units[0],
        &mut printed,
        "entry",
        Some(&entry_path),
        false,
        None,
    );
    for unit in &mut printed[1..] {
        deployment
            .artifacts
            .extend(std::mem::take(&mut unit.artifacts));
    }
    finalize_deployment_manifest(&dcx, &entry_path, deployment);
    assert_eq!(dcx.errors(), 0);
    let written = ValidatedManifest::read(&mires_jsast::artifact::manifest_path(&entry_path))
        .expect("read finalized manifest");
    assert_eq!(
        written.manifest().artifacts["entry.mjs"]
            .imports
            .get("./counter.mjs"),
        Some(&Some("counter.mjs".to_owned())),
        "finalize_deployment_manifest must bind dynamic chunk import to counter.mjs"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wasm_bindgen_symbol_classifier_and_diagnostic_message() {
    assert!(is_wasm_bindgen_symbol("__wbg_log_1234"));
    assert!(is_wasm_bindgen_symbol("__wbindgen_throw"));
    assert!(is_wasm_bindgen_symbol("wbg_init"));
    assert!(is_wasm_bindgen_symbol(
        "wasm_bindgen$describe$h0123456789abcdef"
    ));
    assert!(is_wasm_bindgen_symbol(
        "_RNvNvMsjF_CskgCZ3XSziiZ_6js_sysNtB8_4Date5new_028___wbg_new_0_36d738a0c8cfac43"
    ));
    assert!(!is_wasm_bindgen_symbol("alloc"));
    assert!(!is_wasm_bindgen_symbol("bstr_in"));
    assert!(!is_wasm_bindgen_symbol("my_helper"));

    let syms = BTreeSet::from(["__wbg_alert".to_owned(), "__wbindgen_throw".to_owned()]);
    let msg = format_wasm_bindgen_error(&syms);
    assert!(
        msg.contains("mires: detected wasm-bindgen symbol(s) (__wbg_alert, __wbindgen_throw)"),
        "{msg}"
    );
    assert!(msg.contains("default-features = false"), "{msg}");
    assert!(msg.contains("chrono"), "{msg}");
    assert!(msg.contains("features = [\"clock\", \"std\"]"), "{msg}");
    assert!(msg.contains("getrandom"), "{msg}");
    assert!(msg.contains("features = [\"custom\"]"), "{msg}");
    assert!(msg.contains("mires-web"), "{msg}");
    assert!(msg.contains("mires_web"), "{msg}");
    assert!(msg.contains("mires::js_bindings!"), "{msg}");
}

#[test]
fn getrandom_weak_fallbacks_resolve_respect_overrides_and_tree_shake() {
    let dir = temp_dir("getrandom-fallbacks");
    let inline_opts = Opts::default().with_runtime(RuntimeDelivery::Inline);

    // 1. Referenced `__getrandom_v03_custom` + `__getrandom_custom` with no user definition
    //    synthesize weak fallbacks and inline `__rt.js_getrandom_bytes`.
    let mut caller = make_exported_link_fn(
        "run_both".to_owned(),
        "\
function run_both() {
  const a = [0, 0, 0, 0];
  const r3 = __getrandom_v03_custom({ $b: a, $o: 0 }, 4);
  const b = new Uint8Array(4);
  const r2 = __getrandom_custom({ $b: b, $o: 0 }, 4);
  return { r3, r2, a, b: Array.from(b) };
}
"
        .to_owned(),
    );
    caller
        .refs
        .insert(JsName::new(GETRANDOM_V03_CUSTOM.to_owned()));
    caller
        .refs
        .insert(JsName::new(GETRANDOM_V02_CUSTOM.to_owned()));

    let out_path = dir.join("both.mjs");
    let dcx = Sink::new();
    let text = super::super::resolve(
        &dcx,
        &inline_opts,
        &BTreeMap::new(),
        vec![caller],
        "both",
        Some(&out_path),
        None,
    );
    assert_eq!(dcx.errors(), 0);
    assert!(text.contains("js_getrandom_bytes"), "{text}");
    fs::write(&out_path, &text).expect("write both.mjs");

    let runner = dir.join("check_both.mjs");
    fs::write(
        &runner,
        "\
import assert from 'node:assert/strict';
import { run_both } from './both.mjs';
const res = run_both();
assert.equal(res.r3.TAG, 'Ok');
assert.equal(res.r3._0, undefined);
assert.equal(res.r2, 0);
assert.ok(res.a.some((v) => v !== 0) || res.b.some((v) => v !== 0));
",
    )
    .expect("write runner");
    let out = Command::new("node").arg(&runner).output().expect("node");
    assert!(
        out.status.success(),
        "node fallback test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    // 2. User-defined `__getrandom_custom` wins cleanly over weak fallback with zero errors.
    let mut caller_v2 = make_exported_link_fn(
        "call_v2".to_owned(),
        "function call_v2() { const a = [0, 0]; const r = __getrandom_custom({ $b: a, $o: 0 }, 2); return [r, a[0], a[1]]; }\n".to_owned(),
    );
    caller_v2
        .refs
        .insert(JsName::new(GETRANDOM_V02_CUSTOM.to_owned()));
    let user_override = make_exported_link_fn(
        GETRANDOM_V02_CUSTOM.to_owned(),
        "function __getrandom_custom(dest, len) { for (let i = 0; i < len; i++) dest.$b[dest.$o + i] = 42; return 0; }\n".to_owned(),
    );
    let dcx_ovr = Sink::new();
    let text_ovr = super::super::resolve(
        &dcx_ovr,
        &inline_opts,
        &BTreeMap::new(),
        vec![caller_v2, user_override],
        "ovr",
        None,
        None,
    );
    assert_eq!(dcx_ovr.errors(), 0);
    assert!(text_ovr.contains("= 42"), "{text_ovr}");
    assert!(
        !text_ovr.contains("js_getrandom_bytes"),
        "user override must not pull in js_getrandom_bytes:\n{text_ovr}"
    );

    // 3. Unused programs get zero fallback code and zero `js_getrandom_bytes`.
    let plain = make_exported_link_fn(
        "noop".to_owned(),
        "function noop() { return 1; }\n".to_owned(),
    );
    let dcx_plain = Sink::new();
    let text_plain = super::super::resolve(
        &dcx_plain,
        &inline_opts,
        &BTreeMap::new(),
        vec![plain],
        "plain",
        None,
        None,
    );
    assert_eq!(dcx_plain.errors(), 0);
    assert!(!text_plain.contains("js_getrandom_bytes"), "{text_plain}");
    assert!(!text_plain.contains("__getrandom_"), "{text_plain}");

    // 4. External ESM mode keeps `import * as __rt` alive when only the weak fallback uses it.
    let mut caller_ext = make_exported_link_fn(
        "call_v3".to_owned(),
        "function call_v3() { return __getrandom_v03_custom({ $b: [0], $o: 0 }, 1); }\n".to_owned(),
    );
    caller_ext
        .refs
        .insert(JsName::new(GETRANDOM_V03_CUSTOM.to_owned()));
    let ext_opts = Opts::default().with_runtime(RuntimeDelivery::External {
        shim_module: "./shim.mjs".to_owned(),
    });
    let dcx_ext = Sink::new();
    let text_ext = super::super::resolve(
        &dcx_ext,
        &ext_opts,
        &BTreeMap::new(),
        vec![caller_ext],
        "ext",
        None,
        None,
    );
    assert_eq!(dcx_ext.errors(), 0);
    assert!(
        text_ext.contains("import * as __rt from \"./shim.mjs\""),
        "external ESM must preserve __rt import for weak fallback:\n{text_ext}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wasm_bindgen_inline_external_and_stubbed_symbols_emit_link_errors() {
    // 1. Inline runtime mode: `__rt.__wbindgen_throw` reports wasm-bindgen error, and a
    //    separate non-wbg external member still reports the existing inline runtime error.
    let wbg_only = make_exported_fn(
        "call_wbg".to_owned(),
        "function call_wbg() { return __rt.__wbindgen_throw(1, 2); }\n".to_owned(),
    );
    let inline_opts = Opts::default().with_runtime(RuntimeDelivery::Inline);
    let dcx_inline = Sink::new();
    let _ = print_units_with_opts(
        &dcx_inline,
        &inline_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "program".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&wbg_only],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx_inline.errors(), 1);

    let mixed = make_exported_fn(
        "call_mixed".to_owned(),
        "function call_mixed() { __rt.__wbg_alert(1); __rt.custom_host(); }\n".to_owned(),
    );
    let dcx_mixed = Sink::new();
    let _ = print_units_with_opts(
        &dcx_mixed,
        &inline_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "program".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&mixed],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(
        dcx_mixed.errors(),
        2,
        "mixed wbg + external runtime members must emit both diagnostics"
    );

    // 2. External runtime mode also rejects `__rt.__wbg_*` symbols at link time.
    let ext_opts = Opts::default().with_runtime(RuntimeDelivery::default());
    let dcx_ext = Sink::new();
    let _ = print_units_with_opts(
        &dcx_ext,
        &ext_opts,
        &BTreeMap::new(),
        &[Unit {
            label: "program".to_owned(),
            dest: UnitDest::Stdout,
            items: vec![&wbg_only],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx_ext.errors(), 1);

    // 3. Unresolved foreign / namer-shaped wasm-bindgen symbols in `stub_missing_checked`
    //    report an error instead of emitting silent runtime stubs, while non-wbg dead calls
    //    keep normal stubbing.
    let mut caller = make_exported_link_fn(
        "entry".to_owned(),
        "function entry() { return 0; }\n".to_owned(),
    );
    caller.refs.insert(JsName::new(
        "wasm_bindgen$describe$h0123456789abcdef".to_owned(),
    ));
    caller.refs.insert(JsName::new("__wbg_new_0".to_owned()));
    caller
        .refs
        .insert(JsName::new("core$dead_helper$h0123456789abcdef".to_owned()));
    let mut table = BTreeMap::new();
    table.insert(caller.name.clone(), caller);
    let reachable = vec![JsName::new("entry".to_owned())];
    let dcx_stub = Sink::new();
    let stubs = stub_missing_checked(&dcx_stub, &table, &reachable);
    assert_eq!(dcx_stub.errors(), 1);
    assert_eq!(stubs.len(), 1);
    assert_eq!(stubs[0].name.as_str(), "core$dead_helper$h0123456789abcdef");
}

#[test]
fn minified_inline_runtime_direct_calls_fallback_and_source_map_alignment() {
    let dir = temp_dir("inline-direct-emit");

    // 1. Direct lexical calls rewrite `__rt.<member>` in items (including template `${...}`)
    //    and `wide_byte_views`, omit `const __rt = { ... }`, keep strings/comments/regexes/
    //    property accesses untouched, align source map columns, and run in Node.
    let mut run_fn = make_exported_fn(
        "run".to_owned(),
        "function run(s) {\n\
         const lit = \"__rt.bstr_in\";\n\
         const re = /__rt.bstr_out/;\n\
         const key = { __rt: 1 };\n\
         const tpl = `__rt.bstr_in ${__rt.bstr_out(__rt.bstr_in(s))}`;\n\
         return lit.length + Number(re.test(\"__rt.bstr_out\")) + key.__rt + tpl.length;\n\
         }\n"
        .to_owned(),
    );
    // Line 4 col 28 is `__rt.bstr_out`, col 42 is `__rt.bstr_in`.
    run_fn.map = ItemMap {
        sources: vec!["src/lib.rs".to_owned()],
        names: vec!["bstr_out".to_owned(), "bstr_in".to_owned()],
        segments: vec![
            crate::item::MapSegment {
                line: 4,
                col: 28,
                source: 0,
                src_line: 10,
                src_col: 0,
                name: Some(0),
            },
            crate::item::MapSegment {
                line: 4,
                col: 42,
                source: 0,
                src_line: 10,
                src_col: 12,
                name: Some(1),
            },
        ],
    };
    let out_path = dir.join("direct.mjs");
    let opts = Opts::default()
        .with_runtime(RuntimeDelivery::Inline)
        .with_minify(crate::opts::MinifyMode::All)
        .with_source_map(true);
    let dcx = Sink::new();
    let printed = print_units_with_opts(
        &dcx,
        &opts,
        &BTreeMap::from([("src/lib.rs".to_owned(), "fn run() {}\n".to_owned())]),
        &[Unit {
            label: "direct".to_owned(),
            dest: UnitDest::File(out_path.clone()),
            items: vec![&run_fn],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        true,
    );
    assert_eq!(dcx.errors(), 0);
    let text = &printed[0].text;
    assert!(
        !text.contains("const __rt="),
        "expected direct inline prelude without `const __rt`:\n{text}"
    );
    assert!(text.contains("const lit = \"__rt.bstr_in\";"), "{text}");
    assert!(text.contains("const re = /__rt.bstr_out/;"), "{text}");
    assert!(text.contains("const key = { __rt: 1 };"), "{text}");
    assert!(text.contains("key.__rt"), "{text}");
    assert!(!text.contains("__rt._bv_enable"), "{text}");
    assert!(!text.contains("${__rt.bstr_out"), "{text}");
    fs::write(&out_path, text).expect("write direct.mjs");

    // Verify source map JSON parses and was generated cleanly.
    let map_text = fs::read_to_string(dir.join("direct.mjs.map")).expect("read map");
    let map_json: serde_json::Value = serde_json::from_str(&map_text).expect("valid map json");
    assert_eq!(map_json["version"], 3);

    // 2. Bare `__rt` in verbatim JS falls back cleanly to `const __rt = { ... };`.
    let bare_fn = make_exported_fn(
        "bare".to_owned(),
        "function bare(s) { const rt = __rt; const b = __rt.bstr_in(s); return rt.bstr_in(s) === b ? __rt.bstr_out(b) : ''; }\n"
            .to_owned(),
    );
    let bare_path = dir.join("bare.mjs");
    let dcx_b = Sink::new();
    let printed_b = print_units_with_opts(
        &dcx_b,
        &Opts::default()
            .with_runtime(RuntimeDelivery::Inline)
            .with_minify(crate::opts::MinifyMode::All),
        &BTreeMap::new(),
        &[Unit {
            label: "bare".to_owned(),
            dest: UnitDest::File(bare_path.clone()),
            items: vec![&bare_fn],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx_b.errors(), 0);
    let bare_text = &printed_b[0].text;
    assert!(
        bare_text.contains("const __rt={"),
        "bare `__rt` must fall back to namespace object:\n{bare_text}"
    );
    fs::write(&bare_path, bare_text).expect("write bare.mjs");

    let runner = dir.join("check.mjs");
    fs::write(
        &runner,
        "\
import assert from 'node:assert';
import { run } from './direct.mjs';
import { bare } from './bare.mjs';
assert.strictEqual(run('hi'), 12 + 1 + 1 + '__rt.bstr_in hi'.length);
assert.strictEqual(bare('ok'), 'ok');
",
    )
    .expect("write runner");
    let out = Command::new("node").arg(&runner).output().expect("node");
    assert!(
        out.status.success(),
        "node direct inline test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn release_speed_esm_rewrites_static_let_to_var_without_affecting_const_or_script() {
    let make_static = |name: &str, js: &str| EmittedItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Static,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "demo".to_owned(),
        map: ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec![name.to_owned()],
            segments: vec![crate::item::MapSegment {
                line: 0,
                col: 4,
                source: 0,
                src_line: 1,
                src_col: 0,
                name: Some(0),
            }],
        },
        dts: None,
        root_item_id: None,
        fn_abi_params: None,
        has_jir_summary: false,
        cgu_bucket: None,
        lex_facts: None,
    };
    let s_let = make_static("$r1", "let $r1;\n");
    let s_let_init = make_static("$__mires_i64_hi", "// hi\nlet $__mires_i64_hi = 0;\n");
    let s_const = make_static("$c1", "const $c1 = 42;\n");

    // ESM + ReleaseSpeed (optimized) rewrites `let ` -> `var ` for `ItemKind::Static`, keeps `const `.
    let esm_speed = Opts::default()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_optimizer(OptimizerConfig::on());
    let renamed_esm = rename_unit_items(
        &[&s_let, &s_let_init, &s_const],
        &esm_speed,
        &BTreeMap::new(),
        &BTreeSet::new(),
    );
    assert_eq!(renamed_esm[0].js, "var $r1;\n");
    assert_eq!(renamed_esm[0].map.segments[0].col, 4);
    assert_eq!(renamed_esm[1].js, "// hi\nvar $__mires_i64_hi = 0;\n");
    assert_eq!(renamed_esm[2].js, "const $c1 = 42;\n");

    // ESM + ReleaseSpeed with optimizer off keeps `let ` (matching `esm_var_statics`).
    let esm_speed_unopt = Opts::default()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_optimizer(OptimizerConfig::default());
    let renamed_unopt = rename_unit_items(
        &[&s_let],
        &esm_speed_unopt,
        &BTreeMap::new(),
        &BTreeSet::new(),
    );
    assert_eq!(renamed_unopt[0].js, "let $r1;\n");

    // ESM + ReleaseSize must NOT rewrite `let ` -> `var `.
    let esm_size = Opts::default()
        .with_profile(Some(crate::opts::Profile::ReleaseSize))
        .with_optimizer(OptimizerConfig::on());
    let renamed_size = rename_unit_items(
        &[&s_let, &s_let_init, &s_const],
        &esm_size,
        &BTreeMap::new(),
        &BTreeSet::new(),
    );
    assert_eq!(renamed_size[0].js, "let $r1;\n");
    assert!(has_bare_rt_ref(
        "function f(s) { return globalThis.__rt.bstr_in(s); }",
        &HashSet::from(["bstr_in"])
    ));
}

#[test]
fn select_box_sym_mode_enables_fast_direct_only_when_no_aggregate_escapes() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };
    use std::sync::Arc;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let struct_ty = TypeId(2);
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(u32_ty)
        },
    });
    let agg_name = interns.strings.intern("Agg".to_owned());
    interns.types.insert(TypeDescriptor {
        id: struct_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: agg_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(struct_ty)
        },
    });
    let interns = Arc::new(interns);
    let mk_jir_export = |name: &str, args: Vec<TypeId>, result: TypeId, semantic| {
        let mut item = make_exported_link_fn(
            name.to_owned(),
            format!("function {name}(x){{return __rt.box({{a:x}}).$b[0].a;}}\n"),
        );
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: Default::default(),
            blocks: Default::default(),
            semantic,
        });
        item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::ItemSummary::synthetic_available(JsName::new(name.to_owned()), None),
            body,
            crate::jir::OriginTable::empty(agg_name),
            Arc::clone(&interns),
        );
        item
    };

    let opt_inline = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_runtime(RuntimeDelivery::Inline);
    let unopt_inline = Opts::default()
        .with_optimizer(OptimizerConfig::default())
        .with_runtime(RuntimeDelivery::Inline);

    // 1. Scalar-only exported JIR function under optimized single-unit build -> FastDirect.
    let scalar_fn = mk_jir_export("bench_run", vec![u32_ty], u32_ty, BodySemantic::Ordinary);
    let scalar_mode = select_box_sym_mode(&opt_inline, 1, &[&scalar_fn], false, None);
    assert_eq!(scalar_mode, BoxSymMode::FastDirect);
    assert_eq!(
        select_box_sym_mode(&unopt_inline, 1, &[&scalar_fn], false, None),
        BoxSymMode::NonEnumerable
    );
    let scalar_emitted = EmittedItem::from_link_item(scalar_fn, &CguPartitionMap::default());
    let scalar_unit = Unit {
        label: "bench".to_owned(),
        dest: UnitDest::Stdout,
        items: vec![&scalar_emitted],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let dcx = Sink::new();
    let printed = print_units(
        &dcx,
        &opt_inline,
        &BTreeMap::new(),
        &[scalar_unit],
        false,
        crate::analysis::heap::World2Mode::Off,
        InlineRuntime::Local(scalar_mode),
    );
    assert!(
        printed[0].text.contains("const $rt__fast_sym = true;"),
        "FastDirect inline runtime must set `$rt__fast_sym = true`:\n{}",
        printed[0].text
    );
    let opt_min = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_runtime(RuntimeDelivery::Inline)
        .with_minify(crate::opts::MinifyMode::All);
    let scalar_unit_min = Unit {
        label: "bench".to_owned(),
        dest: UnitDest::Stdout,
        items: vec![&scalar_emitted],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let printed_min = print_units(
        &dcx,
        &opt_min,
        &BTreeMap::new(),
        &[scalar_unit_min],
        false,
        crate::analysis::heap::World2Mode::Off,
        InlineRuntime::Local(scalar_mode),
    );
    assert!(
        printed_min[0].text.contains("Symbol(\"mires.box\")")
            && !printed_min[0].text.contains("defineProperty"),
        "minified FastDirect inline prelude must dead-code-elide Object.defineProperty:\n{}",
        printed_min[0].text
    );

    // 2. Identity-exported aggregate struct -> conservatively NonEnumerable.
    let agg_fn = mk_jir_export("make_agg", vec![u32_ty], struct_ty, BodySemantic::JsExport);
    let agg_mode = select_box_sym_mode(&opt_inline, 1, &[&agg_fn], false, None);
    assert_eq!(agg_mode, BoxSymMode::NonEnumerable);
    let agg_emitted = EmittedItem::from_link_item(agg_fn, &CguPartitionMap::default());
    let agg_unit = Unit {
        label: "agg".to_owned(),
        dest: UnitDest::Stdout,
        items: vec![&agg_emitted],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let printed_agg = print_units(
        &dcx,
        &opt_inline,
        &BTreeMap::new(),
        &[agg_unit],
        false,
        crate::analysis::heap::World2Mode::Off,
        InlineRuntime::Local(agg_mode),
    );
    assert!(
        printed_agg[0].text.contains("const $rt__fast_sym = false;"),
        "NonEnumerable inline runtime must set `$rt__fast_sym = false`:\n{}",
        printed_agg[0].text
    );
    let agg_unit_min = Unit {
        label: "agg".to_owned(),
        dest: UnitDest::Stdout,
        items: vec![&agg_emitted],
        exports: BTreeSet::new(),
        test_main: None,
    };
    let printed_agg_min = print_units(
        &dcx,
        &opt_min,
        &BTreeMap::new(),
        &[agg_unit_min],
        false,
        crate::analysis::heap::World2Mode::Off,
        InlineRuntime::Local(agg_mode),
    );
    assert!(
        printed_agg_min[0].text.contains("Object.defineProperty"),
        "minified NonEnumerable inline prelude must retain Object.defineProperty:\n{}",
        printed_agg_min[0].text
    );

    // 3. Export without JIR metadata -> conservatively NonEnumerable.
    let plain_fn = make_exported_link_fn(
        "no_jir".to_owned(),
        "function no_jir(){return 1;}\n".to_owned(),
    );
    assert_eq!(
        select_box_sym_mode(&opt_inline, 1, &[&plain_fn], false, None),
        BoxSymMode::NonEnumerable
    );
}

#[test]
fn select_box_sym_mode_with_prescan_respects_prescan_and_boundary_safety() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };
    use std::sync::Arc;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let struct_ty = TypeId(2);
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(u32_ty)
        },
    });
    let agg_name = interns.strings.intern("Agg".to_owned());
    interns.types.insert(TypeDescriptor {
        id: struct_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: agg_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(struct_ty)
        },
    });
    let interns = Arc::new(interns);
    let mk_jir_export = |name: &str, args: Vec<TypeId>, result: TypeId, semantic| {
        let mut item = make_exported_link_fn(
            name.to_owned(),
            format!("function {name}(x){{return __rt.box({{a:x}}).$b[0].a;}}\n"),
        );
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: Default::default(),
            blocks: Default::default(),
            semantic,
        });
        item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::ItemSummary::synthetic_available(JsName::new(name.to_owned()), None),
            body,
            crate::jir::OriginTable::empty(agg_name),
            Arc::clone(&interns),
        );
        item
    };

    let opt_inline = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_runtime(RuntimeDelivery::Inline);
    let unopt_inline = Opts::default()
        .with_optimizer(OptimizerConfig::default())
        .with_runtime(RuntimeDelivery::Inline);

    let scalar_fn = mk_jir_export("bench_run", vec![u32_ty], u32_ty, BodySemantic::Ordinary);
    let agg_fn = mk_jir_export("make_agg", vec![u32_ty], struct_ty, BodySemantic::JsExport);
    let plain_fn = make_exported_link_fn(
        "no_jir".to_owned(),
        "function no_jir(){return 1;}\n".to_owned(),
    );
    let user_import = LinkItem {
        name: JsName::new("user_import".to_owned()),
        kind: ItemKind::Import,
        js: "import * as user_import from \"./host.js\";\n".to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "user_import".to_owned(),
        crate_name: "app".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: crate::item::LinkJir::Synthesized,
    };

    assert_eq!(
        select_box_sym_mode_with_prescan(
            &opt_inline,
            1,
            &[&scalar_fn],
            false,
            None,
            crate::link::BoxSymPrescan::BodiesSafe,
        ),
        BoxSymMode::FastDirect
    );
    assert_eq!(
        select_box_sym_mode_with_prescan(
            &opt_inline,
            1,
            &[&scalar_fn],
            false,
            None,
            crate::link::BoxSymPrescan::NeedsNonEnumerable,
        ),
        BoxSymMode::NonEnumerable
    );
    assert_eq!(
        select_box_sym_mode_with_prescan(
            &unopt_inline,
            1,
            &[&scalar_fn],
            false,
            None,
            crate::link::BoxSymPrescan::BodiesSafe,
        ),
        BoxSymMode::NonEnumerable
    );

    assert_eq!(
        select_box_sym_mode_with_prescan(
            &opt_inline,
            1,
            &[&plain_fn],
            false,
            None,
            crate::link::BoxSymPrescan::BodiesSafe,
        ),
        BoxSymMode::NonEnumerable
    );

    assert_eq!(
        select_box_sym_mode_with_prescan(
            &opt_inline,
            1,
            &[&agg_fn],
            false,
            None,
            crate::link::BoxSymPrescan::BodiesSafe,
        ),
        BoxSymMode::NonEnumerable
    );

    assert_eq!(
        select_box_sym_mode_with_prescan(
            &opt_inline,
            1,
            &[&scalar_fn, &user_import],
            false,
            None,
            crate::link::BoxSymPrescan::BodiesSafe,
        ),
        BoxSymMode::NonEnumerable
    );
}

#[test]
fn host_call_may_expose_box_sym_allows_primitive_host_block_and_rejects_agg() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{DefinitionId, ItemId};
    use mires_object::jir::types::{
        AdtKind, IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, StructMeta,
        TypeDescriptor,
    };
    // Primitive-only Host(Block) (e.g. entropy/logging) does NOT disable FastDirect, while a
    // Host(Block) taking an aggregate/pointer argument still fails closed to NonEnumerable.
    let mut host_interns = Interns::new();
    let h_u32 = TypeId(1);
    let h_struct = TypeId(2);
    let h_ref_struct = TypeId(3);
    let h_name = host_interns.strings.intern("Agg".to_owned());
    let h_arg = host_interns.strings.intern("a".to_owned());
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let mk_js = |peeled, is_indirect| JsFacts {
        is_indirect,
        ..JsFacts::plain(peeled)
    };
    host_interns.types.insert(TypeDescriptor {
        id: h_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: mk_js(h_u32, false),
    });
    host_interns.types.insert(TypeDescriptor {
        id: h_struct,
        name: Some(h_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: h_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: mk_js(h_struct, true),
    });
    host_interns.types.insert(TypeDescriptor {
        id: h_ref_struct,
        name: None,
        kind: TypeKind::Reference {
            pointee: h_struct,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: mk_js(h_ref_struct, false),
    });
    let mk_host_call = |arg_ty: TypeId| mires_object::jir::semantic::Call {
        callee: mires_object::jir::semantic::Callee::Direct(
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 9,
                    },
                    instantiation: 0,
                },
                link_name: h_arg,
            },
        ),
        arguments: vec![mires_object::jir::semantic::Operand {
            kind: mires_object::jir::semantic::OperandKind::Copy(
                mires_object::jir::semantic::Place {
                    local: mires_object::jir::semantic::LocalId(0),
                    projection: Vec::new(),
                    ty: arg_ty,
                },
            ),
            ty: arg_ty,
        }],
        destination: mires_object::jir::semantic::Place {
            local: mires_object::jir::semantic::LocalId(0),
            projection: Vec::new(),
            ty: h_u32,
        },
        target: None,
        unwind: mires_object::jir::semantic::Unwind::Continue,
        semantic: CallSemantic::Host(HostPayload::Block(mires_object::jir::interns::BytesId(0))),
        track_caller: mires_object::jir::origin::CallerLocation::None,
    };
    let h_u8 = TypeId(4);
    let h_mut_u8_ptr = TypeId(5);
    let h_getrandom = host_interns.intern_str("js_getrandom_bytes");
    let h_other_ext = host_interns.intern_str("user_ext_fn");
    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    host_interns.types.insert(TypeDescriptor {
        id: h_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts {
            byte_element: true,
            ..mk_js(h_u8, false)
        },
    });
    host_interns.types.insert(TypeDescriptor {
        id: h_mut_u8_ptr,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: h_u8,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: mk_js(h_mut_u8_ptr, false),
    });
    let mk_extern_call =
        |sym, arg0_ty: TypeId, arg1_ty: TypeId| mires_object::jir::semantic::Call {
            callee: mires_object::jir::semantic::Callee::Runtime {
                member: sym,
                sysroot: true,
            },
            arguments: vec![
                mires_object::jir::semantic::Operand {
                    kind: mires_object::jir::semantic::OperandKind::Copy(
                        mires_object::jir::semantic::Place {
                            local: mires_object::jir::semantic::LocalId(0),
                            projection: Vec::new(),
                            ty: arg0_ty,
                        },
                    ),
                    ty: arg0_ty,
                },
                mires_object::jir::semantic::Operand {
                    kind: mires_object::jir::semantic::OperandKind::Copy(
                        mires_object::jir::semantic::Place {
                            local: mires_object::jir::semantic::LocalId(1),
                            projection: Vec::new(),
                            ty: arg1_ty,
                        },
                    ),
                    ty: arg1_ty,
                },
            ],
            destination: mires_object::jir::semantic::Place {
                local: mires_object::jir::semantic::LocalId(0),
                projection: Vec::new(),
                ty: h_u32,
            },
            target: None,
            unwind: mires_object::jir::semantic::Unwind::Continue,
            semantic: CallSemantic::Host(HostPayload::Extern(mires_object::jir::interns::BytesId(
                0,
            ))),
            track_caller: mires_object::jir::origin::CallerLocation::None,
        };

    assert!(!host_call_may_expose_box_sym(
        Some(&host_interns),
        &mk_host_call(h_u32)
    ));
    assert!(host_call_may_expose_box_sym(
        Some(&host_interns),
        &mk_host_call(h_ref_struct)
    ));
    assert!(
        !host_call_may_expose_box_sym(
            Some(&host_interns),
            &mk_extern_call(h_getrandom, h_mut_u8_ptr, h_u32)
        ),
        "js_getrandom_bytes(*mut u8, usize) -> u32 must not disable FastDirect"
    );
    assert!(
        host_call_may_expose_box_sym(
            Some(&host_interns),
            &mk_extern_call(h_other_ext, h_mut_u8_ptr, h_u32)
        ),
        "arbitrary Host(Extern) taking *mut u8 must still fail closed to NonEnumerable"
    );
    assert!(
        host_call_may_expose_box_sym(
            Some(&host_interns),
            &mk_extern_call(h_getrandom, h_ref_struct, h_u32)
        ),
        "js_getrandom_bytes with non-byte-pointer arg must still fail closed"
    );
}

#[test]
fn fast_dynamic_import_precheck_matches_full_lexer_on_edge_cases() {
    fn ref_collect(text: &str) -> BTreeSet<String> {
        #[derive(Clone, Copy)]
        enum State<'a> {
            Idle,
            AfterImport,
            AfterOpenParen,
            AfterSpecifier(&'a str),
        }
        let mut out = BTreeSet::new();
        let mut state = State::Idle;
        let mut prev_is_dot = false;
        crate::jslex::for_each_non_trivia_token(text, |tok, slice| {
            state = match (state, tok.kind, slice) {
                (State::AfterImport, TokenKind::Punct, "(") => State::AfterOpenParen,
                (State::AfterOpenParen, TokenKind::String, lit) => State::AfterSpecifier(lit),
                (State::AfterSpecifier(lit), TokenKind::Punct, ")" | ",") => {
                    if let Some(unquoted) = lit
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .or_else(|| lit.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                    {
                        if unquoted.len() > 2
                            && unquoted.starts_with("./")
                            && !unquoted.contains('\\')
                        {
                            out.insert(unquoted.to_owned());
                        }
                    }
                    State::Idle
                }
                (_, TokenKind::Ident, "import") if !prev_is_dot => State::AfterImport,
                _ => State::Idle,
            };
            prev_is_dot = tok.kind == TokenKind::Punct && matches!(slice, "." | "?.");
        });
        out
    }

    // Fast-skip negatives: zero `jslex` needed.
    for negative in [
        "",
        "function important(x) { return x + 1; }\n",
        "import * as __rt from \"./shim.js\";\n",
        "import { a, b } from './shared.mjs';\n",
        "const p = import(\"node:fs\");\n",
        "const q = import('../parent.mjs');\n",
        "const r = import(dynamicPath);\n",
    ] {
        assert!(
            !has_dynamic_import_candidate(negative),
            "unexpected candidate hit for `{negative}`"
        );
        assert!(ref_collect(negative).is_empty());
        assert!(collect_dynamic_relative_imports(negative).is_empty());
    }

    let cases = [
        "// import(\"./commented.mjs\")\n",
        "/* import('./block.mjs') */\n",
        "const s = \"import(\\\"./in_double.mjs\\\")\";\n",
        "const t = 'import(\"./in_single.mjs\")';\n",
        "const tpl = `import(\"./in_tpl.mjs\") ${import(\"./inside_tpl.mjs\")}`;\n",
        "foo.import(\"./method.mjs\");\n",
        "foo?.import('./opt.mjs');\n",
        "import(\"./chunk.mjs\");\n",
        "import ( './a.mjs' );\n",
        "import /* c */ (\"./after_comment.mjs\");\n",
        "import( /* c */ './before_spec.mjs' );\n",
        "import\u{00a0}(\"./after_nbsp.mjs\");\n",
        "import(\u{2028}\"./after_ls.mjs\");\n",
        "import(\"./\");\n",
        "import(\"./esc\\\\a.mjs\");\n",
        "import(import(\"./nested.mjs\"));\n",
        "import(\"foo\" + import(\"./second.mjs\"));\n",
        "0nimport(\"./after_bigint.mjs\");\n",
    ];
    for case in cases {
        assert_eq!(
            collect_dynamic_relative_imports(case),
            ref_collect(case),
            "mismatch on `{case}`"
        );
    }
    let combined = cases.concat();
    assert_eq!(
        collect_dynamic_relative_imports(&combined),
        ref_collect(&combined)
    );
}

#[test]
fn fast_root_identity_matches_formatted_hex() {
    use mires_object::jir::semantic::{DefinitionId, ItemId};

    let plain = make_exported_fn(
        "my_export".to_owned(),
        "function my_export(){}\n".to_owned(),
    );
    assert_eq!(root_identity(&plain), "export:my_export");

    for (crate_id, local_hash, instantiation) in [
        (0u64, 0u64, 0u128),
        (u64::MAX, u64::MAX, u128::MAX),
        (
            0x0123_4567_89ab_cdef,
            0x0000_00ff_dead_beef,
            0x0011_2233_4455_6677_8899_aabb_ccdd_eeff,
        ),
    ] {
        let mut item = make_exported_link_fn("f".to_owned(), "function f(){}\n".to_owned());
        item.jir =
            crate::item::LinkJir::from_summary(crate::jir::ItemSummary::synthetic_available(
                JsName::new("f".to_owned()),
                Some(ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash,
                    },
                    instantiation,
                }),
            ));
        let emitted = EmittedItem::from_link_item(item, &CguPartitionMap::default());
        assert_eq!(
            root_identity(&emitted),
            format!("rust:{crate_id:016x}:{local_hash:016x}:{instantiation:032x}")
        );
    }
}

#[test]
fn parallel_sidecar_emission_and_source_map_write_error_rollback() {
    let dir = temp_dir("sidecar-emit");
    let out_path = dir.join("bundle.mjs");
    let mut run_fn = make_exported_fn(
        "run".to_owned(),
        "function run(x) {\n  return __rt.bstr_in(x);\n}\n".to_owned(),
    );
    run_fn.map = ItemMap {
        sources: vec!["src/main.rs".to_owned()],
        names: vec!["run".to_owned()],
        segments: vec![crate::item::MapSegment {
            line: 0,
            col: 0,
            source: 0,
            src_line: 1,
            src_col: 0,
            name: Some(0),
        }],
    };
    let sources = BTreeMap::from([("src/main.rs".to_owned(), "pub fn run() {}\n".to_owned())]);
    let opts = Opts::default()
        .with_runtime(RuntimeDelivery::External {
            shim_module: "./shim.mjs".to_owned(),
        })
        .with_source_map(true)
        .with_dts(true);

    let dcx = Sink::new();
    let printed = print_units_with_opts(
        &dcx,
        &opts,
        &sources,
        &[Unit {
            label: "bundle".to_owned(),
            dest: UnitDest::File(out_path),
            items: vec![&run_fn],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        true,
    );
    assert_eq!(dcx.errors(), 0);
    let unit = &printed[0];
    assert!(unit.text.ends_with("//# sourceMappingURL=bundle.mjs.map\n"));
    assert!(unit.text.contains("__rt._bv_enable;"));
    let map_disk = fs::read(dir.join("bundle.mjs.map")).expect("read .map");
    let dts_disk = fs::read(dir.join("bundle.d.mts")).expect("read .d.mts");
    assert_eq!(
        unit.artifacts["bundle.mjs"].sha256,
        mires_jsast::artifact::Sha256Hex::digest(unit.text.as_bytes())
    );
    assert_eq!(
        unit.artifacts["bundle.mjs.map"].sha256,
        mires_jsast::artifact::Sha256Hex::digest(&map_disk)
    );
    assert_eq!(
        unit.artifacts["bundle.d.mts"].sha256,
        mires_jsast::artifact::Sha256Hex::digest(&dts_disk)
    );
    let rt = unit.artifacts["bundle.mjs"]
        .runtime
        .as_ref()
        .expect("external runtime requirement");
    assert!(rt.direct.contains("bstr_in"));
    assert!(rt.direct.contains("_bv_enable"));

    // Missing parent directory triggers `.map` write failure rollback: no trailing comment,
    // no `source_map` artifact, and program SHA-256 matches the rolled-back text.
    let bad_path = dir.join("missing_parent").join("bundle.mjs");
    let dcx_err = Sink::new();
    let printed_err = print_units_with_opts(
        &dcx_err,
        &opts,
        &sources,
        &[Unit {
            label: "bundle".to_owned(),
            dest: UnitDest::File(bad_path),
            items: vec![&run_fn],
            exports: BTreeSet::new(),
            test_main: None,
        }],
        false,
    );
    assert_eq!(dcx_err.errors(), 2, "expected .map and .d.mts write errors");
    let err_unit = &printed_err[0];
    assert!(!err_unit.text.contains("sourceMappingURL"));
    assert!(err_unit.artifacts["bundle.mjs"].source_map.is_none());
    assert!(err_unit.artifacts["bundle.mjs"].declarations.is_none());
    assert_eq!(
        err_unit.artifacts["bundle.mjs"].sha256,
        mires_jsast::artifact::Sha256Hex::digest(err_unit.text.as_bytes())
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parallel_item_renames_and_rename_unit_items_are_bit_identical_to_sequential() {
    let mk_internal = |name: String, js: String, map: ItemMap| LinkItem {
        name: JsName::new(name.clone()),
        kind: ItemKind::Fn,
        js,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name,
        crate_name: "demo".to_owned(),
        synthesized: None,
        map,
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };

    // > 300 items exercises the parallel byte-balanced chunk paths in `compute_item_renames`,
    // `rename_unit_items`, `collect_program_idents`, `items_have_bare_rt_ref`, and
    // `stub_missing_checked_with_live`.
    let mut owned: Vec<LinkItem> = Vec::with_capacity(320);
    owned.push(mk_internal(
        "exp".to_owned(),
        "function exp(x){return x+1;}\n".to_owned(),
        ItemMap::default(),
    ));
    owned.push(mk_internal(
        "$a".to_owned(),
        "function $a(x){return x*2;}\n".to_owned(),
        ItemMap::default(),
    ));
    owned.push(make_exported_link_fn(
        "public_entry".to_owned(),
        "function public_entry(d){let $b=d.$a;return exp($b)+fn_000$h0123456789abcdef(d);}\n"
            .to_owned(),
    ));
    for idx in 0..310usize {
        let name = format!("fn_{idx:03}$h{idx:016x}");
        let callee = format!("fn_{:03}$h{:016x}", (idx + 1) % 310, (idx + 1) % 310);
        let js = if idx % 17 == 0 {
            format!(
                "function {name}(d){{\n  const msg=\"😀\";\n  return {callee}(d)+{{exp:d.exp}}.exp+__rt.bstr_in(msg);\n}}\n"
            )
        } else {
            format!("function {name}(x){{return {callee}(x)+$a(x)+1;}}\n")
        };
        let map = if idx % 17 == 0 {
            let line2 = js.lines().nth(2).unwrap();
            let col_callee = line2.find(&callee).unwrap() as u32;
            ItemMap {
                sources: vec!["src/mod.rs".to_owned()],
                names: vec![name.clone()],
                segments: vec![
                    crate::item::MapSegment {
                        line: 0,
                        col: 9,
                        source: 0,
                        src_line: 1,
                        src_col: 0,
                        name: Some(0),
                    },
                    crate::item::MapSegment {
                        line: 2,
                        col: col_callee,
                        source: 0,
                        src_line: 3,
                        src_col: 2,
                        name: None,
                    },
                ],
            }
        } else {
            ItemMap::default()
        };
        owned.push(mk_internal(name, js, map));
    }

    let refs: Vec<&LinkItem> = owned.iter().collect();
    let emitted_owned: Vec<EmittedItem> = owned
        .iter()
        .map(|item| EmittedItem::from_link_item_ref(item, &CguPartitionMap::default()))
        .collect();
    let emitted_refs: Vec<&EmittedItem> = emitted_owned.iter().collect();
    let prologues = vec![prologue("unit0"), prologue("unit1")];
    let mut corpus = String::new();
    for p in &prologues {
        corpus.push_str(p);
    }
    for item in &refs {
        corpus.push_str(&item.js);
    }

    let expected_renames = crate::minify::item_renames(&corpus, &refs);
    let parallel_renames = compute_item_renames(&prologues, &emitted_refs);
    assert_eq!(parallel_renames, expected_renames);
    assert!(!parallel_renames.contains_key("exp"));
    assert!(!parallel_renames.contains_key("$a"));
    assert!(parallel_renames.values().all(|v| v != "$a" && v != "$b"));

    let opts = Opts::default().with_minify(crate::opts::MinifyMode::All);
    let parallel_renamed =
        rename_unit_items(&emitted_refs, &opts, &parallel_renames, &BTreeSet::new());
    assert_eq!(parallel_renamed.len(), emitted_refs.len());
    for (orig, got) in emitted_refs.iter().zip(&parallel_renamed) {
        let (exp_js, exp_map) =
            crate::minify::apply_renames_mapped(&orig.js, &orig.map, &expected_renames);
        assert_eq!(got.js, exp_js);
        assert_eq!(got.map, exp_map);
    }

    // Verify `collect_program_idents` & `items_have_bare_rt_ref` parallel parity.
    let extra = ["const tail_sym = __rt.bstr_in(x);\n"];
    let got_idents = collect_program_idents(&emitted_refs, &extra);
    let mut seq_idents: HashSet<&str> = HashSet::new();
    for item in &emitted_refs {
        collect_idents_borrowed(&item.js, &mut seq_idents);
    }
    for s in extra {
        collect_idents_borrowed(s, &mut seq_idents);
    }
    let expected_idents: BTreeSet<String> = seq_idents.into_iter().map(str::to_owned).collect();
    assert_eq!(got_idents, expected_idents);
    assert!(!items_have_bare_rt_ref(
        &emitted_refs,
        &HashSet::from(["bstr_in"])
    ));
    assert!(items_have_bare_rt_ref(
        &emitted_refs,
        &HashSet::from(["other"])
    ));

    // Verify parallel `stub_missing_checked_with_live` matches `stub_missing_checked`.
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut reachable: Vec<JsName> = Vec::with_capacity(owned.len());
    for (idx, mut it) in owned.into_iter().enumerate() {
        it.refs.insert(JsName::new("__rt".to_owned()));
        it.refs.insert(JsName::new("Object".to_owned()));
        if idx % 50 == 0 {
            it.refs
                .insert(JsName::new(format!("missing_{idx:03}$h0123456789abcdef")));
        }
        reachable.push(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let dcx_a = Sink::new();
    let dcx_b = Sink::new();
    let live_set: HashSet<&str> = reachable.iter().map(JsName::as_str).collect();
    let sorted_live: Vec<&LinkItem> = table
        .iter()
        .filter(|(k, _)| live_set.contains(k.as_str()))
        .map(|(_, v)| v)
        .collect();
    let stubs_a = stub_missing_checked(&dcx_a, &table, &reachable);
    let stubs_b = stub_missing_checked_with_live(&dcx_b, &table, &sorted_live, &live_set);
    assert_eq!(dcx_a.errors(), 0);
    assert_eq!(dcx_b.errors(), 0);
    assert_eq!(stubs_a.len(), stubs_b.len());
    for (a, b) in stubs_a.iter().zip(&stubs_b) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.js, b.js);
    }
}

#[test]
fn signed_byte_view_lexical_scan_elides_unsigned_and_fails_closed_on_signed_or_escapes() {
    // Unsigned-only calls must allow `elide_signed_byte_views = true`.
    for safe in [
        "function f(p, n) { return __rt.byte_slice_ref(__rt.slice_from_parts(p, n, 1)); }",
        "function f(p, n) { return __rt.byte_slice_ref(p, false); }",
        "function f(p, n) { return __rt.slice_from_parts(p, n); }",
        "function f(p) { return __rt.thin(p, 8); }",
        "function f(p) { return __rt.thin(p, 1, false); }",
        "function f(p) { return __rt.scale_scalar(p, 4, \"u32\"); }",
        "function f(p) { return __rt.scale_scalar(p, 4, \"u32\", false); }",
        "__rt._bv_enable;\n",
    ] {
        assert!(
            !source_may_use_signed_byte_views(safe),
            "unsigned-only JS should allow signed-byte elision: {safe}"
        );
    }

    // Signed calls, dynamic flags, nested signed calls, spreads, and bare/escaped refs MUST
    // fail closed (`true`).
    for unsafe_js in [
        "function f(p) { return __rt.byte_slice_ref(p, true); }",
        "function f(p, flag) { return __rt.byte_slice_ref(p, flag); }",
        "function f(p, n) { return __rt.slice_from_parts(p, n, -1); }",
        "function f(p, n) { return __rt.byte_slice_ref(__rt.slice_from_parts(p, n, -1)); }",
        "function f(p, n, s) { return __rt.slice_from_parts(p, n, s); }",
        "function f(p) { return __rt.thin(p, 1, true); }",
        "function f(p) { return __rt.scale_scalar(p, 4, \"u32\", true); }",
        "const g = __rt.byte_slice_ref;",
        "function f(a) { return __rt.slice_from_parts(...a); }",
        "const r = __rt; r.byte_slice_ref(p, true);",
        "__rt[\"byte_slice_ref\"](p, true);",
    ] {
        assert!(
            source_may_use_signed_byte_views(unsafe_js),
            "signed/dynamic/escaped JS MUST fail closed: {unsafe_js}"
        );
    }
}

#[test]
fn devtools_formatters_only_emitted_in_dev_profile_and_omitted_in_release() {
    use crate::opts::Profile;

    let rt_user = make_exported_fn(
        "greet".to_owned(),
        "function greet(s) { return __rt.bstr_in(s); }\n".to_owned(),
    );
    let pure_fn = make_exported_fn(
        "make_some".to_owned(),
        "function make_some(x) { return { TAG: \"Some\", _0: x }; }\n".to_owned(),
    );

    let emit_with = |opts: &Opts, items: Vec<&EmittedItem>| -> PrintedUnit {
        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            opts,
            &BTreeMap::new(),
            &[Unit {
                label: "unit".to_owned(),
                dest: UnitDest::Stdout,
                items,
                exports: BTreeSet::new(),
                test_main: None,
            }],
            false,
        );
        assert_eq!(dcx.errors(), 0);
        printed.into_iter().next().expect("single unit")
    };

    // 1. `Profile::Dev` + `RuntimeDelivery::Inline` emits DevTools formatters both when
    //    runtime helpers are used AND when the program makes zero `__rt.*` calls.
    let dev_inline = Opts::for_profile(Profile::Dev).with_runtime(RuntimeDelivery::Inline);
    let dev_with_rt = emit_with(&dev_inline, vec![&rt_user]);
    assert!(
        dev_with_rt.text.contains("devtoolsFormatters")
            && dev_with_rt.text.contains("_install_devtools_formatters"),
        "dev inline build with __rt calls must include devtools formatters"
    );
    let dev_no_rt = emit_with(&dev_inline, vec![&pure_fn]);
    assert!(
        dev_no_rt.text.contains("devtoolsFormatters")
            && dev_no_rt.text.contains("_install_devtools_formatters"),
        "dev inline build without __rt calls must still include devtools formatters"
    );

    // 2. `Profile::Dev` + `RuntimeDelivery::External` pulls `_install_devtools_formatters`
    //    when the unit imports `__rt`.
    let dev_ext = Opts::for_profile(Profile::Dev).with_runtime(RuntimeDelivery::External {
        shim_module: "./shim.js".to_owned(),
    });
    let rt_import = EmittedItem::from_link_item(
        shim_import(&dev_ext, "./shim.js"),
        &CguPartitionMap::default(),
    );
    let dev_ext_unit = emit_with(&dev_ext, vec![&rt_import, &rt_user]);
    assert!(
        dev_ext_unit
            .text
            .contains("__rt._install_devtools_formatters;"),
        "dev external build importing __rt must pull _install_devtools_formatters"
    );

    // 3. `ReleaseSpeed`, `ReleaseSize`, `ReleaseFast`, `Dev` + `js-opt=on`, and `Opts::default()`
    //    (`profile: None`) MUST emit 0 bytes of DevTools formatters!
    let dev_opt_on = Opts::for_profile(Profile::Dev)
        .with_runtime(RuntimeDelivery::Inline)
        .with_optimizer(OptimizerConfig::on());

    let default_inline = Opts::default().with_runtime(RuntimeDelivery::Inline);

    for (label, opts) in [
        ("release-speed", Opts::for_profile(Profile::ReleaseSpeed)),
        ("release-size", Opts::for_profile(Profile::ReleaseSize)),
        ("release-fast", Opts::for_profile(Profile::ReleaseFast)),
        ("dev+opt=on", dev_opt_on),
        ("default", default_inline),
    ] {
        let opts = opts.with_runtime(RuntimeDelivery::Inline);
        for items in [vec![&rt_user], vec![&pure_fn]] {
            let unit = emit_with(&opts, items);
            assert!(
                !unit.text.contains("devtoolsFormatters")
                    && !unit.text.contains("_install_devtools_formatters")
                    && !unit.text.contains("mires.devtools-formatter"),
                "{label} must emit 0 bytes of devtools formatters:\n{}",
                unit.text
            );
        }
    }
}

#[test]
fn preserved_lex_facts_match_recomputed_across_renames_and_static_let_to_var() {
    use crate::link::partition::cache::ItemLexFacts;

    let make_item = |name: &str, kind: ItemKind, js: &str, exported: bool| {
        let js_name = JsName::new(name.to_owned());
        let linkage = if exported {
            Linkage::exported(js_name.clone())
        } else {
            Linkage::Internal
        };
        let lex_facts = Some(ItemLexFacts::compute(name, js, &BTreeSet::new()));
        EmittedItem {
            name: js_name,
            kind,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            linkage,
            debug_path: format!("{name}.rs"),
            crate_name: "app".to_owned(),
            map: ItemMap::default(),
            dts: None,
            root_item_id: None,
            fn_abi_params: None,
            has_jir_summary: true,
            cgu_bucket: None,
            lex_facts,
        }
    };

    let items = [
        make_item(
            "static_cell$h1",
            ItemKind::Static,
            "let static_cell$h1 = { $b: [0], $o: 0, $w: 1 };\n",
            false,
        ),
        make_item(
            "helper_signed$h2",
            ItemKind::Fn,
            "function helper_signed$h2(p) { return __rt.byte_slice_ref(p, true); }\n",
            false,
        ),
        make_item(
            "helper_dyn$h3",
            ItemKind::Fn,
            "async function helper_dyn$h3() { return import(\"./lazy.mjs\"); }\n",
            false,
        ),
        make_item(
            "helper_bare_rt$h4",
            ItemKind::Fn,
            "function helper_bare_rt$h4() { const r = __rt; return r.box(static_cell$h1); }\n",
            false,
        ),
        make_item(
            "entry",
            ItemKind::Fn,
            "function entry() { return [helper_signed$h2(static_cell$h1), helper_dyn$h3(), helper_bare_rt$h4(), __rt.box(1)]; }\n",
            true,
        ),
    ];
    let item_refs: Vec<&EmittedItem> = items.iter().collect();
    let prologues = vec!["// unit\n".to_owned()];

    let (renames, _single_use, harvested) =
        compute_item_renames_with_single_use(&prologues, &item_refs, true);
    assert!(
        renames.contains_key("static_cell$h1") && renames.contains_key("helper_signed$h2"),
        "internal items should be renamed: {renames:?}"
    );
    let opts = Opts::default()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_optimizer(OptimizerConfig::on())
        .with_minify(crate::opts::MinifyMode::All);
    let renamed = rename_unit_items(&item_refs, &opts, &renames, &BTreeSet::new());

    assert!(
        renamed[0].js.starts_with("var "),
        "ReleaseSpeed ESM static should be rewritten from let to var: {}",
        renamed[0].js
    );

    for item in &renamed {
        let preserved = item
            .lex_facts
            .as_ref()
            .expect("rename_unit_items + static let->var must preserve ItemLexFacts");
        let recomputed = ItemLexFacts::compute(item.name.as_str(), &item.js, &BTreeSet::new());
        assert_eq!(
            preserved, &recomputed,
            "preserved ItemLexFacts drifted from freshly recomputed facts for `{}`:\njs: {}",
            item.name, item.js
        );
    }

    // Harvested post-rename identifiers (plus `"var"` for ESM static let->var) must cover every
    // identifier collected by `collect_program_idents` over the renamed items.
    let mut harvested = harvested.expect("harvest_item_idents=true must populate identifier set");
    harvested.insert("var".to_owned());
    let renamed_refs: Vec<&EmittedItem> = renamed.iter().collect();
    let collected = super::runtime::collect_program_idents(&renamed_refs, &[]);
    for ident in &collected {
        assert!(
            harvested.contains(ident),
            "harvested identifier set missed `{ident}` present in renamed items"
        );
    }

    // Guard invariant: if `__rt` is ever in `renames`, `rename_unit_items` must fail closed and
    // invalidate `lex_facts` rather than preserving stale `__rt.*` metadata.
    let mut bad_renames = BTreeMap::new();
    bad_renames.insert("__rt".to_owned(), "$rt".to_owned());
    let invalidated = rename_unit_items(&item_refs, &opts, &bad_renames, &BTreeSet::new());
    assert!(
        invalidated.iter().all(|item| item.lex_facts.is_none()),
        "renaming `__rt` must invalidate preserved ItemLexFacts"
    );
}
