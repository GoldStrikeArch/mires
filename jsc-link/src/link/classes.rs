//! ES6 wrapper `class` synthesis for `#[js_export] impl ClassName` method groups.

use std::collections::BTreeMap;
use std::fmt::Write;

use rcgjs_object::dts::{parse_class_export, parse_default_export, ClassExportOp};

use crate::opts::{Modules, Opts};

use super::emit::{export_name_of, Unit};

#[derive(Default)]
struct ClassSynth<'a> {
    drop_fn: Option<&'a str>,
    ctor_fn: Option<&'a str>,
    getters: Vec<(&'a str, &'a str)>,
    setters: Vec<(&'a str, &'a str)>,
    methods: Vec<(&'a str, &'a str)>,
    consuming_methods: Vec<(&'a str, &'a str)>,
    static_ctors: Vec<(&'a str, &'a str)>,
    static_methods: Vec<(&'a str, &'a str)>,
}

/// Structured emitter that renders an ES2018-compatible ES6 wrapper `class` in either compact
/// (minified) or readable formatting from a single template.
struct ClassEmitter {
    out: String,
    compact: bool,
}

impl ClassEmitter {
    fn new(compact: bool) -> Self {
        Self {
            out: String::new(),
            compact,
        }
    }

    /// Optional single space omitted in compact mode.
    fn sp(&self) -> &'static str {
        if self.compact {
            ""
        } else {
            " "
        }
    }

    /// Writes one method inside the current class body.
    fn member(&mut self, header: &str, body: &str) {
        let s = self.sp();
        let (indent, nl) = if self.compact { ("", "") } else { ("  ", "\n") };
        let _ = write!(self.out, "{indent}{header}{s}{{{s}{body}{s}}}{nl}");
    }

    fn emit_class(&mut self, class_name: &str, cls: ClassSynth<'_>, export_global: bool) {
        let s = self.sp();
        if self.compact {
            let _ = write!(self.out, "class {class_name}{{");
        } else {
            let _ = write!(self.out, "\nclass {class_name} {{\n");
        }

        self.member(
            "static _fromPtr(p)",
            &format!(
                "const o{s}={s}Object.create({class_name}.prototype);{s}o._ptr{s}={s}p;{s}return o;"
            ),
        );

        match cls.ctor_fn {
            Some(ctor) => {
                self.member(
                    "constructor(...a)",
                    &format!("this._ptr{s}={s}{ctor}(...a);"),
                );
            }
            None => {
                self.member(
                    "constructor()",
                    &format!("throw new Error(\"{class_name} cannot be constructed directly\");"),
                );
            }
        }

        let brand_guard = format!(
            "if{s}(!(this instanceof {class_name})){s}throw new TypeError(\"Illegal invocation\");"
        );
        let freed_guard = format!(
            "if{s}(this._ptr{s}==={s}null){s}throw new Error(\"{class_name} was already freed\");"
        );
        for (prop, target) in cls.getters {
            self.member(
                &format!("get {prop}()"),
                &format!("{brand_guard}{s}{freed_guard}{s}return {target}(this._ptr);"),
            );
        }
        for (prop, target) in cls.setters {
            self.member(
                &format!("set {prop}(v)"),
                &format!("{brand_guard}{s}{freed_guard}{s}{target}(this._ptr,{s}v);"),
            );
        }
        for (method, target) in cls.methods {
            self.member(
                &format!("{method}(...a)"),
                &format!("{brand_guard}{s}{freed_guard}{s}return {target}(this._ptr,{s}...a);"),
            );
        }
        for (method, target) in cls.consuming_methods {
            self.member(
                &format!("{method}(...a)"),
                &format!(
                    "{brand_guard}{s}{freed_guard}{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}return {target}(p,{s}...a);"
                ),
            );
        }
        for (method, target) in cls.static_ctors {
            self.member(
                &format!("static {method}(...a)"),
                &format!("return {class_name}._fromPtr({target}(...a));"),
            );
        }
        for (method, target) in cls.static_methods {
            self.member(
                &format!("static {method}(...a)"),
                &format!("return {target}(...a);"),
            );
        }
        if let Some(drop_fn) = cls.drop_fn {
            self.member(
                "free()",
                &format!(
                    "{brand_guard}{s}if{s}(this._ptr{s}!=={s}null){s}{{{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}{drop_fn}(p);{s}}}"
                ),
            );
        }

        self.out.push_str("}\n");

        if cls.drop_fn.is_some() {
            let _ = writeln!(
                self.out,
                "if{s}(typeof Symbol{s}!=={s}\"undefined\"{s}&&{s}Symbol.dispose){s}{class_name}.prototype[Symbol.dispose]{s}={s}{class_name}.prototype.free;"
            );
        }
        if export_global {
            let _ = writeln!(
                self.out,
                "if{s}(typeof globalThis{s}!=={s}\"undefined\"){s}globalThis.{class_name}{s}={s}{class_name};"
            );
        }
    }
}

/// Synthesizes ES2018-compatible ES6 wrapper `class` declarations for every `#[js_export] impl`
/// group (`__mires_cls$<ClassName>$<op>`) in `unit`.
pub(super) fn synthesize_classes(
    opts: &Opts,
    unit: &Unit<'_>,
    renames: &BTreeMap<String, String>,
) -> String {
    let mut classes: BTreeMap<&str, ClassSynth<'_>> = BTreeMap::new();
    for item in &unit.items {
        if !item.linkage.exported {
            continue;
        }
        let Some((raw_class_name, op)) = parse_class_export(export_name_of(item)) else {
            continue;
        };
        let class_name = parse_default_export(raw_class_name).unwrap_or(raw_class_name);
        let fn_ident = renames
            .get(item.name.as_str())
            .map_or(item.name.as_str(), String::as_str);
        let entry = classes.entry(class_name).or_default();
        match op {
            ClassExportOp::Drop => entry.drop_fn = Some(fn_ident),
            ClassExportOp::Ctor => entry.ctor_fn = Some(fn_ident),
            ClassExportOp::Getter(prop) => entry.getters.push((prop, fn_ident)),
            ClassExportOp::Setter(prop) => entry.setters.push((prop, fn_ident)),
            ClassExportOp::Method(method) => entry.methods.push((method, fn_ident)),
            ClassExportOp::ConsumingMethod(method) => {
                entry.consuming_methods.push((method, fn_ident));
            }
            ClassExportOp::StaticCtor(method) => entry.static_ctors.push((method, fn_ident)),
            ClassExportOp::StaticMethod(method) => entry.static_methods.push((method, fn_ident)),
        }
    }
    if classes.is_empty() {
        return String::new();
    }

    let mut emitter = ClassEmitter::new(opts.minify.is_enabled());
    let export_global = opts.modules != Modules::Esm;
    for (class_name, cls) in classes {
        emitter.emit_class(class_name, cls, export_global);
    }
    emitter.out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use rcgjs_object::dts::{encode_class_export, encode_default_export, ClassExportOp};

    use crate::diag::Sink;
    use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
    use crate::link::emit::{print_units_with_opts, Unit};
    use crate::opts::{MinifyMode, RuntimeMode};

    use super::*;

    fn make_exported_fn(name: String, js: String) -> LinkItem {
        LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js,
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.clone()),
            debug_path: name,
            crate_name: "demo".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jsc-link-classes-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn guard_test_items() -> Vec<LinkItem> {
        let drop_sym = encode_class_export("Counter", ClassExportOp::Drop);
        let ctor_sym = encode_class_export("Counter", ClassExportOp::Ctor);
        let get_sym = encode_class_export("Counter", ClassExportOp::Getter("count"));
        let set_sym = encode_class_export("Counter", ClassExportOp::Setter("count"));
        let add_sym = encode_class_export("Counter", ClassExportOp::Method("add"));
        let take_sym = encode_class_export("Counter", ClassExportOp::ConsumingMethod("intoValue"));
        let from_sym = encode_class_export("Counter", ClassExportOp::StaticCtor("fromZero"));
        let static_only_sym = encode_class_export("MathBox", ClassExportOp::StaticMethod("pi"));

        let wire_app = encode_default_export("App");
        let app_drop_sym = encode_class_export(&wire_app, ClassExportOp::Drop);
        let app_ctor_sym = encode_class_export(&wire_app, ClassExportOp::Ctor);
        let app_id_sym = encode_class_export(&wire_app, ClassExportOp::Method("id"));

        let state = LinkItem {
            name: JsName::new("__state".to_owned()),
            kind: ItemKind::Static,
            js: "let __state = { next: 1, map: new Map(), drops: [] };\n".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "__state".to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        vec![
            state,
            make_exported_fn(
                drop_sym.clone(),
                format!(
                    "function {drop_sym}(p) {{ __state.drops.push(p); __state.map.delete(p); }}\n"
                ),
            ),
            make_exported_fn(
                ctor_sym.clone(),
                format!(
                    "function {ctor_sym}(v) {{ const id = __state.next++; __state.map.set(id, v); return id; }}\n"
                ),
            ),
            make_exported_fn(
                get_sym.clone(),
                format!("function {get_sym}(p) {{ return __state.map.get(p); }}\n"),
            ),
            make_exported_fn(
                set_sym.clone(),
                format!("function {set_sym}(p, v) {{ __state.map.set(p, v); }}\n"),
            ),
            make_exported_fn(
                add_sym.clone(),
                format!(
                    "function {add_sym}(p, d) {{ const n = __state.map.get(p) + d; __state.map.set(p, n); return n; }}\n"
                ),
            ),
            make_exported_fn(
                take_sym.clone(),
                format!(
                    "function {take_sym}(p) {{ const v = __state.map.get(p); __state.map.delete(p); return v; }}\n"
                ),
            ),
            make_exported_fn(
                from_sym.clone(),
                format!(
                    "function {from_sym}() {{ const id = __state.next++; __state.map.set(id, 0); return id; }}\n"
                ),
            ),
            make_exported_fn(
                "get_drops".to_owned(),
                "function get_drops() { return __state.drops.slice(); }\n".to_owned(),
            ),
            make_exported_fn(
                static_only_sym.clone(),
                format!("function {static_only_sym}() {{ return 3; }}\n"),
            ),
            make_exported_fn(
                app_drop_sym.clone(),
                format!("function {app_drop_sym}(p) {{ __state.drops.push(p); }}\n"),
            ),
            make_exported_fn(
                app_ctor_sym.clone(),
                format!("function {app_ctor_sym}(id) {{ return id; }}\n"),
            ),
            make_exported_fn(
                app_id_sym.clone(),
                format!("function {app_id_sym}(p) {{ return p; }}\n"),
            ),
        ]
    }

    #[test]
    fn synthesizes_getters_setters_and_instanceof_guards_without_cls_reg() {
        let dir = temp_dir("hostbox-guards");
        let owned = guard_test_items();
        let items: Vec<&LinkItem> = owned.iter().collect();

        // 1. Inline runtime mode (readable): zero cls_reg/cls_unreg, instanceof guard on every
        //    instance member (`get`, `set`, method, consuming method, `free`).
        let inline_path = dir.join("inline.mjs");
        let inline_opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::Inline,
            ..Opts::default()
        };
        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            &inline_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "inline".to_owned(),
                path: Some(inline_path.clone()),
                items: items.clone(),
                exports: BTreeSet::new(),
                entry: None,
            }],
            false,
        );
        assert_eq!(dcx.errors(), 0);
        let inline_text = &printed[0].text;
        assert!(!inline_text.contains("cls_reg"), "{inline_text}");
        assert!(!inline_text.contains("cls_unreg"), "{inline_text}");
        assert!(!inline_text.contains("_drop_fr"), "{inline_text}");
        let readable_guard =
            r#"if (!(this instanceof Counter)) throw new TypeError("Illegal invocation");"#;
        assert_eq!(
            inline_text.matches(readable_guard).count(),
            5,
            "expected instanceof guard on getter, setter, method, consuming method, and free():\n{inline_text}"
        );
        assert!(
            inline_text.contains(
                r#"if (!(this instanceof App)) throw new TypeError("Illegal invocation");"#
            ),
            "default-exported class must guard against local class ident App:\n{inline_text}"
        );
        assert!(inline_text.contains("get count()"), "{inline_text}");
        assert!(inline_text.contains("set count(v)"), "{inline_text}");
        fs::write(&inline_path, inline_text).expect("write inline.mjs");

        // 2. Inline runtime mode (minified): compact instanceof guards and zero cls_reg/cls_unreg.
        let min_path = dir.join("inline.min.mjs");
        let min_opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::Inline,
            minify: MinifyMode::All,
            ..Opts::default()
        };
        let dcx_m = Sink::new();
        let printed_m = print_units_with_opts(
            &dcx_m,
            &min_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "inline_min".to_owned(),
                path: Some(min_path.clone()),
                items: items.clone(),
                exports: BTreeSet::new(),
                entry: None,
            }],
            false,
        );
        assert_eq!(dcx_m.errors(), 0);
        let min_text = &printed_m[0].text;
        assert!(!min_text.contains("cls_reg"), "{min_text}");
        assert!(!min_text.contains("cls_unreg"), "{min_text}");
        assert!(!min_text.contains("_drop_fr"), "{min_text}");
        let compact_guard =
            r#"if(!(this instanceof Counter))throw new TypeError("Illegal invocation");"#;
        assert_eq!(
            min_text.matches(compact_guard).count(),
            5,
            "expected compact instanceof guard on all 5 Counter instance members:\n{min_text}"
        );
        assert!(
            min_text.contains(
                r#"if(!(this instanceof App))throw new TypeError("Illegal invocation");"#
            ),
            "{min_text}"
        );
        assert!(min_text.contains("get count(){"), "{min_text}");
        assert!(min_text.contains("set count(v){"), "{min_text}");
        fs::write(&min_path, min_text).expect("write inline.min.mjs");

        // 3. External runtime mode: synthesized classes do not force cls_reg/cls_unreg runtime deps.
        let ext_path = dir.join("ext.mjs");
        let ext_opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::External,
            ..Opts::default()
        };
        let dcx_e = Sink::new();
        let printed_e = print_units_with_opts(
            &dcx_e,
            &ext_opts,
            &BTreeMap::new(),
            &[Unit {
                label: "ext".to_owned(),
                path: Some(ext_path),
                items,
                exports: BTreeSet::new(),
                entry: None,
            }],
            false,
        );
        assert_eq!(dcx_e.errors(), 0);
        assert!(
            printed_e[0].artifacts["ext.mjs"].runtime.is_none(),
            "synthesized classes must not require cls_reg/cls_unreg runtime helpers: {:?}",
            printed_e[0].artifacts["ext.mjs"].runtime
        );

        // Execute both inline (readable + minified) bundles in Node verifying lifecycle,
        // getters/setters, freed guards, and instanceof brand checks on forged/detached `this`.
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';

for (const modPath of ['./inline.mjs', './inline.min.mjs']) {
  const { default: App, Counter, MathBox, get_drops } = await import(modPath);

  assert.strictEqual(MathBox.pi(), 3);

  const c = new Counter(10);
  assert.strictEqual(c.count, 10);
  c.count = 42;
  assert.strictEqual(c.count, 42);
  assert.strictEqual(c.add(8), 50);
  c.free();
  c.free();
  assert.throws(() => c.count, /Counter was already freed/);
  assert.throws(() => { c.count = 1; }, /Counter was already freed/);
  assert.throws(() => c.add(1), /Counter was already freed/);
  assert.ok(get_drops().length >= 1);

  // Consuming method marks freed before transferring ownership.
  const c2 = Counter.fromZero();
  assert.strictEqual(c2.count, 0);
  c2.count = 7;
  assert.strictEqual(c2.intoValue(), 7);
  assert.throws(() => c2.count, /Counter was already freed/);

  // Detached, plain-object, null, and cross-class invocations must throw TypeError('Illegal invocation').
  const app = new App(99);
  assert.strictEqual(app.id(), 99);
  const countDesc = Object.getOwnPropertyDescriptor(Counter.prototype, 'count');
  for (const badThis of [undefined, null, {}, { _ptr: 1 }, app]) {
    assert.throws(() => countDesc.get.call(badThis), { name: 'TypeError', message: 'Illegal invocation' });
    assert.throws(() => countDesc.set.call(badThis, 5), { name: 'TypeError', message: 'Illegal invocation' });
    assert.throws(() => Counter.prototype.add.call(badThis, 1), { name: 'TypeError', message: 'Illegal invocation' });
    assert.throws(() => Counter.prototype.intoValue.call(badThis), { name: 'TypeError', message: 'Illegal invocation' });
    assert.throws(() => Counter.prototype.free.call(badThis), { name: 'TypeError', message: 'Illegal invocation' });
  }
  const detachedAppId = app.id;
  assert.throws(() => detachedAppId(), { name: 'TypeError', message: 'Illegal invocation' });
  assert.throws(() => App.prototype.free.call(c), { name: 'TypeError', message: 'Illegal invocation' });
  app.free();
}
",
        )
        .expect("write runner");

        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node classes test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
