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

        let from_ptr_body = match cls.drop_fn {
            Some(drop_fn) => format!(
                "const o{s}={s}Object.create({class_name}.prototype);{s}o._ptr{s}={s}p;{s}\
                 if{s}(typeof __rt{s}!=={s}\"undefined\"){s}__rt.cls_reg(o,{s}{drop_fn},{s}p);{s}return o;"
            ),
            None => format!(
                "const o{s}={s}Object.create({class_name}.prototype);{s}o._ptr{s}={s}p;{s}return o;"
            ),
        };
        self.member("static _fromPtr(p)", &from_ptr_body);

        match cls.ctor_fn {
            Some(ctor) => {
                let ctor_body = match cls.drop_fn {
                    Some(drop_fn) => format!(
                        "this._ptr{s}={s}{ctor}(...a);{s}\
                         if{s}(typeof __rt{s}!=={s}\"undefined\"){s}__rt.cls_reg(this,{s}{drop_fn},{s}this._ptr);"
                    ),
                    None => format!("this._ptr{s}={s}{ctor}(...a);"),
                };
                self.member("constructor(...a)", &ctor_body);
            }
            None => {
                self.member(
                    "constructor()",
                    &format!("throw new Error(\"{class_name} cannot be constructed directly\");"),
                );
            }
        }

        let freed_guard = format!(
            "if{s}(this._ptr{s}==={s}null){s}throw new Error(\"{class_name} was already freed\");"
        );
        let unreg = if cls.drop_fn.is_some() {
            format!("if{s}(typeof __rt{s}!=={s}\"undefined\"){s}__rt.cls_unreg(this);{s}")
        } else {
            String::new()
        };
        for (prop, target) in cls.getters {
            self.member(
                &format!("get {prop}()"),
                &format!("{freed_guard}{s}return {target}(this._ptr);"),
            );
        }
        for (prop, target) in cls.setters {
            self.member(
                &format!("set {prop}(v)"),
                &format!("{freed_guard}{s}{target}(this._ptr,{s}v);"),
            );
        }
        for (method, target) in cls.methods {
            self.member(
                &format!("{method}(...a)"),
                &format!("{freed_guard}{s}return {target}(this._ptr,{s}...a);"),
            );
        }
        for (method, target) in cls.consuming_methods {
            self.member(
                &format!("{method}(...a)"),
                &format!(
                    "{freed_guard}{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}{unreg}return {target}(p,{s}...a);"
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
                    "if{s}(this._ptr{s}!=={s}null){s}{{{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}{unreg}{drop_fn}(p);{s}}}"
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

    use rcgjs_object::dts::{encode_class_export, ClassExportOp};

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

    #[test]
    fn synthesizes_getters_setters_and_finalization_registry_inline_and_external() {
        let dir = temp_dir("gc-accessors");
        let drop_sym = encode_class_export("Counter", ClassExportOp::Drop);
        let ctor_sym = encode_class_export("Counter", ClassExportOp::Ctor);
        let get_sym = encode_class_export("Counter", ClassExportOp::Getter("count"));
        let set_sym = encode_class_export("Counter", ClassExportOp::Setter("count"));
        let take_sym = encode_class_export("Counter", ClassExportOp::ConsumingMethod("intoValue"));
        let from_sym = encode_class_export("Counter", ClassExportOp::StaticCtor("fromZero"));
        let static_only_sym = encode_class_export("MathBox", ClassExportOp::StaticMethod("pi"));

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
        let cls_drop = make_exported_fn(
            drop_sym.clone(),
            format!("function {drop_sym}(p) {{ __state.drops.push(p); __state.map.delete(p); }}\n"),
        );
        let cls_ctor = make_exported_fn(
            ctor_sym.clone(),
            format!(
                "function {ctor_sym}(v) {{ const id = __state.next++; __state.map.set(id, v); return id; }}\n"
            ),
        );
        let cls_get = make_exported_fn(
            get_sym.clone(),
            format!("function {get_sym}(p) {{ return __state.map.get(p); }}\n"),
        );
        let cls_set = make_exported_fn(
            set_sym.clone(),
            format!("function {set_sym}(p, v) {{ __state.map.set(p, v); }}\n"),
        );
        let cls_take = make_exported_fn(
            take_sym.clone(),
            format!(
                "function {take_sym}(p) {{ const v = __state.map.get(p); __state.map.delete(p); return v; }}\n"
            ),
        );
        let cls_from = make_exported_fn(
            from_sym.clone(),
            format!(
                "function {from_sym}() {{ const id = __state.next++; __state.map.set(id, 0); return id; }}\n"
            ),
        );
        let drops_fn = make_exported_fn(
            "get_drops".to_owned(),
            "function get_drops() { return __state.drops.slice(); }\n".to_owned(),
        );
        let static_only = make_exported_fn(
            static_only_sym.clone(),
            format!("function {static_only_sym}() {{ return 3; }}\n"),
        );

        let items = vec![
            &state,
            &cls_drop,
            &cls_ctor,
            &cls_get,
            &cls_set,
            &cls_take,
            &cls_from,
            &drops_fn,
            &static_only,
        ];

        // 1. Inline runtime mode (readable): auto-discovers cls_reg/cls_unreg + _drop_fr.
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
        assert!(inline_text.contains("cls_reg"), "{inline_text}");
        assert!(inline_text.contains("cls_unreg"), "{inline_text}");
        assert!(inline_text.contains("_drop_fr"), "{inline_text}");
        assert!(inline_text.contains("get count()"), "{inline_text}");
        assert!(inline_text.contains("set count(v)"), "{inline_text}");
        // Drop-less class (`MathBox`) does not emit `cls_reg` or `cls_unreg` inside its body.
        let math_start = inline_text
            .find("class MathBox {")
            .expect("MathBox synthesized");
        let math_end = inline_text[math_start..]
            .find("\n}\n")
            .map(|off| math_start + off)
            .expect("MathBox closing brace");
        let math_body = &inline_text[math_start..math_end];
        assert!(!math_body.contains("cls_reg"), "{math_body}");
        assert!(!math_body.contains("cls_unreg"), "{math_body}");
        fs::write(&inline_path, inline_text).expect("write inline.mjs");

        // 2. Inline runtime mode (minified): compact syntax keeps `get count()` / `set count(v)`.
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
        assert!(min_text.contains("get count(){"), "{min_text}");
        assert!(min_text.contains("set count(v){"), "{min_text}");
        assert!(min_text.contains("__rt.cls_reg("), "{min_text}");
        assert!(min_text.contains("__rt.cls_unreg(this)"), "{min_text}");
        fs::write(&min_path, min_text).expect("write inline.min.mjs");

        // 3. External runtime mode: artifact runtime requirement records cls_reg, cls_unreg, _drop_fr.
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
        let rt_req = printed_e[0].artifacts["ext.mjs"]
            .runtime
            .as_ref()
            .expect("external runtime requirement recorded");
        assert!(rt_req.direct.contains("cls_reg"), "{:?}", rt_req.direct);
        assert!(rt_req.direct.contains("cls_unreg"), "{:?}", rt_req.direct);
        assert!(rt_req.closure.contains("_drop_fr"), "{:?}", rt_req.closure);

        // Execute both inline (readable + minified) bundles in Node with a deterministic
        // FinalizationRegistry spy verifying registration, unregistration, GC cleanup, and
        // getter/setter + freed-guard behavior.
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';

const events = [];
const live = new Map();
let savedCleanup = null;
globalThis.FinalizationRegistry = class SpyFR {
  constructor(cleanup) { savedCleanup = cleanup; }
  register(target, held, token) {
    events.push(['reg', held.p]);
    live.set(token, held);
  }
  unregister(token) {
    const held = live.get(token);
    events.push(['unreg', held ? held.p : null]);
    live.delete(token);
  }
};

for (const modPath of ['./inline.mjs', './inline.min.mjs']) {
  events.length = 0;
  live.clear();
  const { Counter, MathBox, get_drops } = await import(modPath);

  assert.strictEqual(MathBox.pi(), 3);

  const c = new Counter(10);
  assert.strictEqual(c.count, 10);
  c.count = 42;
  assert.strictEqual(c.count, 42);
  assert.strictEqual(live.size, 1);
  c.free();
  assert.strictEqual(live.size, 0);
  assert.throws(() => c.count, /Counter was already freed/);
  assert.throws(() => { c.count = 1; }, /Counter was already freed/);

  // Consuming method unregisters before transferring ownership (no double drop).
  const c2 = Counter.fromZero();
  assert.strictEqual(c2.count, 0);
  c2.count = 7;
  assert.strictEqual(live.size, 1);
  assert.strictEqual(c2.intoValue(), 7);
  assert.strictEqual(live.size, 0);
  assert.throws(() => c2.count, /Counter was already freed/);

  // Simulated GC finalization invokes drop_fn(ptr) for an unfreed instance.
  const c3 = new Counter(99);
  assert.strictEqual(live.size, 1);
  const [token, held] = [...live.entries()][0];
  live.delete(token);
  savedCleanup(held);
  assert.ok(get_drops().includes(held.p), 'GC callback must invoke drop_fn with handle');
  assert.deepStrictEqual(events.map((e) => e[0]), ['reg', 'unreg', 'reg', 'unreg', 'reg']);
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
