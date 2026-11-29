//! ES6 wrapper `class` synthesis for `#[js_export] impl ClassName` method groups.

use std::collections::BTreeMap;
use std::fmt::Write;

use rcgjs_object::dts::{parse_class_export, ClassExportOp};

use crate::opts::{Modules, Opts};

use super::emit::{export_name_of, Unit};

#[derive(Default)]
struct ClassSynth<'a> {
    drop_fn: Option<&'a str>,
    ctor_fn: Option<&'a str>,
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

        let freed_guard = format!(
            "if{s}(this._ptr{s}==={s}null){s}throw new Error(\"{class_name} was already freed\");"
        );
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
                    "{freed_guard}{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}return {target}(p,{s}...a);"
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
                    "if{s}(this._ptr{s}!=={s}null){s}{{{s}const p{s}={s}this._ptr;{s}this._ptr{s}={s}null;{s}{drop_fn}(p);{s}}}"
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
        let Some((class_name, op)) = parse_class_export(export_name_of(item)) else {
            continue;
        };
        let fn_ident = renames
            .get(item.name.as_str())
            .map_or(item.name.as_str(), String::as_str);
        let entry = classes.entry(class_name).or_default();
        match op {
            ClassExportOp::Drop => entry.drop_fn = Some(fn_ident),
            ClassExportOp::Ctor => entry.ctor_fn = Some(fn_ident),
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
