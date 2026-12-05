//! ES6 wrapper `class` synthesis for `#[js_export] impl ClassName` method groups.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;

use mires_jsast::dts::{parse_class_export, parse_default_export, ClassExportOp};

use crate::item::LinkItem;
use crate::jsast::{self, BinOp, Expr, Stmt, Style, UnOp};
use crate::jslex::{self, TokenKind};
use crate::opts::{Modules, Opts};

use super::emit::{export_name_of, Unit};

#[derive(Default)]
struct ClassSynth<'a> {
    drop_fn: Option<&'a str>,
    ctor_fn: Option<(&'a str, Option<usize>)>,
    getters: Vec<(&'a str, &'a str)>,
    setters: Vec<(&'a str, &'a str)>,
    methods: Vec<(&'a str, &'a str, Option<usize>)>,
    consuming_methods: Vec<(&'a str, &'a str, Option<usize>)>,
    static_ctors: Vec<(&'a str, &'a str, Option<usize>)>,
    static_methods: Vec<(&'a str, &'a str, Option<usize>)>,
}

/// Returns the exact parameter count of `item` when fixed, reading JIR `summary.abi` directly
/// when present and falling back to top-level `jslex` scanning only for items without JIR metadata
/// (e.g. synthesized export facades or synthetic test fixtures).
fn extract_fn_param_count(item: &LinkItem) -> Option<usize> {
    if let Some(abi) = item.jir.summary.as_ref().and_then(|s| s.abi) {
        return Some(usize::from(abi.parameters));
    }
    extract_fn_param_count_from_js(&item.js, item.name.as_str())
}

/// Extracts the exact parameter count of `function <target_name>(...)` at top level in `source`,
/// returning `None` if no matching function declaration is found or if it has a top-level `...`
/// rest parameter.
fn extract_fn_param_count_from_js(source: &str, target_name: &str) -> Option<usize> {
    let mut tokens = Vec::with_capacity(source.len() / 8);
    jslex::for_each_non_trivia_token(source, |tok, _| tokens.push(tok));

    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        match tok.kind {
            TokenKind::TemplateHead => brace_depth += 1,
            TokenKind::TemplateTail => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Punct => match tok.text(source) {
                "{" => brace_depth += 1,
                "}" => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            },
            TokenKind::Ident if brace_depth == 0 && tok.text(source) == "function" => {
                if let (Some(name_tok), Some(open_tok)) = (tokens.get(i + 1), tokens.get(i + 2)) {
                    if name_tok.kind == TokenKind::Ident
                        && name_tok.text(source) == target_name
                        && open_tok.kind == TokenKind::Punct
                        && open_tok.text(source) == "("
                    {
                        return count_fixed_params(source, &tokens[i + 3..]);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn count_fixed_params(source: &str, tokens: &[jslex::Token]) -> Option<usize> {
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut count = 0usize;
    let mut has_param = false;

    for &tok in tokens {
        let at_top = paren == 0 && bracket == 0 && brace == 0;
        match tok.kind {
            TokenKind::TemplateHead => {
                brace += 1;
                has_param = true;
            }
            TokenKind::TemplateTail => {
                brace = brace.checked_sub(1)?;
                has_param = true;
            }
            TokenKind::Punct => match tok.text(source) {
                ")" if at_top => {
                    if has_param {
                        count += 1;
                    }
                    return Some(count);
                }
                "..." if at_top => return None,
                "," if at_top => {
                    if !has_param {
                        return None;
                    }
                    count += 1;
                    has_param = false;
                }
                "(" => {
                    paren += 1;
                    has_param = true;
                }
                ")" => {
                    paren = paren.checked_sub(1)?;
                    has_param = true;
                }
                "[" => {
                    bracket += 1;
                    has_param = true;
                }
                "]" => {
                    bracket = bracket.checked_sub(1)?;
                    has_param = true;
                }
                "{" => {
                    brace += 1;
                    has_param = true;
                }
                "}" => {
                    brace = brace.checked_sub(1)?;
                    has_param = true;
                }
                _ => has_param = true,
            },
            _ => has_param = true,
        }
    }
    None
}

fn format_params(arity: Option<usize>, compact: bool) -> String {
    let Some(count) = arity else {
        return "...a".to_owned();
    };
    let sep = if compact { "," } else { ", " };
    let mut out = String::new();
    for idx in 0..count {
        if idx > 0 {
            out.push_str(sep);
        }
        let _ = write!(out, "a{idx}");
    }
    out
}

fn call_args(prefix: Option<Expr>, arity: Option<usize>) -> Vec<Expr> {
    let mut args = Vec::with_capacity(prefix.is_some() as usize + arity.unwrap_or(1));
    if let Some(first) = prefix {
        args.push(first);
    }
    match arity {
        Some(n) => args.extend((0..n).map(|idx| jsast::id(format!("a{idx}")))),
        None => args.push(jsast::spread(jsast::id("a"))),
    }
    args
}

fn this_ptr() -> Expr {
    jsast::member(jsast::id("this"), "_ptr")
}

fn pick_ctor_token(
    unit: &Unit<'_>,
    renames: &BTreeMap<String, String>,
    classes: &BTreeMap<&str, ClassSynth<'_>>,
) -> String {
    let mut used: HashSet<&str> = HashSet::new();
    for item in &unit.items {
        used.insert(item.name.as_str());
        jslex::for_each_non_trivia_token(&item.js, |tok, text| {
            if tok.kind == TokenKind::Ident {
                used.insert(text);
            }
        });
    }
    for renamed in renames.values() {
        used.insert(renamed.as_str());
    }
    for &class_name in classes.keys() {
        used.insert(class_name);
    }
    if !used.contains("__mires_ct") {
        return "__mires_ct".to_owned();
    }
    let mut suffix = 0usize;
    loop {
        let candidate = format!("__mires_ct_{suffix}");
        if !used.contains(candidate.as_str()) {
            return candidate;
        }
        suffix += 1;
    }
}

/// Structured emitter that renders an ES2018-compatible ES6 wrapper `class` in either compact
/// (minified) or readable formatting from `jsast` expressions and statements.
struct ClassEmitter<'a> {
    out: String,
    compact: bool,
    style: Style,
    ct_token: &'a str,
}

impl<'a> ClassEmitter<'a> {
    fn new(compact: bool, ct_token: &'a str) -> Self {
        let style = if compact {
            Style::Compact
        } else {
            Style::Readable
        };
        let mut out = String::new();
        if !compact {
            out.push('\n');
        }
        let token_decl = jsast::const_(ct_token, jsast::call(jsast::id("Symbol"), Vec::new()));
        let _ = writeln!(
            out,
            "{}",
            jsast::stmt_to_string_styled(&token_decl, style).trim_end_matches('\n')
        );
        Self {
            out,
            compact,
            style,
            ct_token,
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

    fn fmt_expr(&self, expr: &Expr) -> String {
        jsast::expr_to_string_styled(expr, self.style)
    }

    fn fmt_stmt(&self, stmt: &Stmt) -> String {
        jsast::stmt_to_string_styled(stmt, self.style)
            .trim_end_matches('\n')
            .to_owned()
    }

    fn throw_new(&self, ctor: &str, msg: impl Into<String>) -> String {
        self.fmt_stmt(&jsast::throw(jsast::new(
            jsast::id(ctor),
            vec![jsast::string(msg)],
        )))
    }

    fn single_if(&self, cond: &str, then_stmt: &str) -> String {
        let s = self.sp();
        format!("if{s}({cond}){s}{then_stmt}")
    }

    fn block_if(&self, cond: &str, body: &[&str]) -> String {
        let s = self.sp();
        format!("if{s}({cond}){s}{{{s}{}{s}}}", body.join(s))
    }

    /// Writes one method inside the current class body.
    fn member(&mut self, header: &str, stmts: &[&str]) {
        let s = self.sp();
        let (indent, nl) = if self.compact { ("", "") } else { ("  ", "\n") };
        let _ = write!(
            self.out,
            "{indent}{header}{s}{{{s}{}{s}}}{nl}",
            stmts.join(s)
        );
    }

    fn emit_class(&mut self, class_name: &str, cls: ClassSynth<'_>, export_global: bool) {
        let s = self.sp();
        let ct = self.ct_token;
        if self.compact {
            let _ = write!(self.out, "class {class_name}{{");
        } else {
            let _ = write!(self.out, "\nclass {class_name} {{\n");
        }

        let from_ptr_ret = self.fmt_stmt(&jsast::ret(jsast::new(
            jsast::id(class_name),
            vec![jsast::id(ct), jsast::id("p")],
        )));
        self.member("static _fromPtr(p)", &[&from_ptr_ret]);

        match cls.ctor_fn {
            Some((ctor, arity)) => {
                let (params, tok_arg, ptr_arg) = match arity {
                    Some(n) => (
                        format_params(Some(n.max(2)), self.compact),
                        jsast::id("a0"),
                        jsast::id("a1"),
                    ),
                    None => (
                        "...a".to_owned(),
                        jsast::index(jsast::id("a"), jsast::num(0)),
                        jsast::index(jsast::id("a"), jsast::num(1)),
                    ),
                };
                let is_token =
                    self.fmt_expr(&jsast::binary(BinOp::StrictEq, tok_arg, jsast::id(ct)));
                let set_from_token = self.fmt_stmt(&jsast::assign_stmt(this_ptr(), ptr_arg));
                let ret_void = self.fmt_stmt(&jsast::ret_void());
                let call_ctor = self.fmt_stmt(&jsast::assign_stmt(
                    this_ptr(),
                    jsast::call(jsast::id(ctor), call_args(None, arity)),
                ));
                let token_branch = self.block_if(&is_token, &[&set_from_token, &ret_void]);
                self.member(
                    &format!("constructor({params})"),
                    &[&token_branch, &call_ctor],
                );
            }
            None => {
                let not_token = self.fmt_expr(&jsast::binary(
                    BinOp::StrictNe,
                    jsast::id("t"),
                    jsast::id(ct),
                ));
                let throw_direct = self.throw_new(
                    "Error",
                    format!("{class_name} cannot be constructed directly"),
                );
                let set_ptr = self.fmt_stmt(&jsast::assign_stmt(this_ptr(), jsast::id("p")));
                let guard = self.single_if(&not_token, &throw_direct);
                self.member(&format!("constructor(t,{s}p)"), &[&guard, &set_ptr]);
            }
        }

        let brand_guard = self.single_if(
            &format!("!(this instanceof {class_name})"),
            &self.throw_new("TypeError", "Illegal invocation"),
        );
        let ptr_is_null = self.fmt_expr(&jsast::binary(BinOp::StrictEq, this_ptr(), jsast::null()));
        let freed_guard = self.single_if(
            &ptr_is_null,
            &self.throw_new("Error", format!("{class_name} was already freed")),
        );
        let take_ptr = self.fmt_stmt(&jsast::const_("p", this_ptr()));
        let clear_ptr = self.fmt_stmt(&jsast::assign_stmt(this_ptr(), jsast::null()));

        for (prop, target) in cls.getters {
            let ret = self.fmt_stmt(&jsast::ret(jsast::call(
                jsast::id(target),
                vec![this_ptr()],
            )));
            self.member(
                &format!("get {prop}()"),
                &[&brand_guard, &freed_guard, &ret],
            );
        }
        for (prop, target) in cls.setters {
            let call = self.fmt_stmt(&jsast::expr_stmt(jsast::call(
                jsast::id(target),
                vec![this_ptr(), jsast::id("v")],
            )));
            self.member(
                &format!("set {prop}(v)"),
                &[&brand_guard, &freed_guard, &call],
            );
        }
        for (method, target, arity) in cls.methods {
            let params = format_params(arity, self.compact);
            let ret = self.fmt_stmt(&jsast::ret(jsast::call(
                jsast::id(target),
                call_args(Some(this_ptr()), arity),
            )));
            self.member(
                &format!("{method}({params})"),
                &[&brand_guard, &freed_guard, &ret],
            );
        }
        for (method, target, arity) in cls.consuming_methods {
            let params = format_params(arity, self.compact);
            let ret = self.fmt_stmt(&jsast::ret(jsast::call(
                jsast::id(target),
                call_args(Some(jsast::id("p")), arity),
            )));
            self.member(
                &format!("{method}({params})"),
                &[&brand_guard, &freed_guard, &take_ptr, &clear_ptr, &ret],
            );
        }
        for (method, target, arity) in cls.static_ctors {
            let params = format_params(arity, self.compact);
            let inner = jsast::call(jsast::id(target), call_args(None, arity));
            let ret = self.fmt_stmt(&jsast::ret(jsast::method_call(
                jsast::id(class_name),
                "_fromPtr",
                vec![inner],
            )));
            self.member(&format!("static {method}({params})"), &[&ret]);
        }
        for (method, target, arity) in cls.static_methods {
            let params = format_params(arity, self.compact);
            let ret = self.fmt_stmt(&jsast::ret(jsast::call(
                jsast::id(target),
                call_args(None, arity),
            )));
            self.member(&format!("static {method}({params})"), &[&ret]);
        }
        if let Some(drop_fn) = cls.drop_fn {
            let ptr_not_null =
                self.fmt_expr(&jsast::binary(BinOp::StrictNe, this_ptr(), jsast::null()));
            let call_drop = self.fmt_stmt(&jsast::expr_stmt(jsast::call(
                jsast::id(drop_fn),
                vec![jsast::id("p")],
            )));
            let drop_if = self.block_if(&ptr_not_null, &[&take_ptr, &clear_ptr, &call_drop]);
            self.member("free()", &[&brand_guard, &drop_if]);
        }

        self.out.push_str("}\n");

        if cls.drop_fn.is_some() {
            let cond = self.fmt_expr(&jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, jsast::id("Symbol")),
                    jsast::string("undefined"),
                ),
                jsast::member(jsast::id("Symbol"), "dispose"),
            ));
            let proto = jsast::member(jsast::id(class_name), "prototype");
            let assign = self.fmt_stmt(&jsast::assign_stmt(
                jsast::index(proto.clone(), jsast::member(jsast::id("Symbol"), "dispose")),
                jsast::member(proto, "free"),
            ));
            let _ = writeln!(self.out, "{}", self.single_if(&cond, &assign));
        }
        if export_global {
            let cond = self.fmt_expr(&jsast::binary(
                BinOp::StrictNe,
                jsast::unary(UnOp::TypeOf, jsast::id("globalThis")),
                jsast::string("undefined"),
            ));
            let assign = self.fmt_stmt(&jsast::assign_stmt(
                jsast::member(jsast::id("globalThis"), class_name),
                jsast::id(class_name),
            ));
            let _ = writeln!(self.out, "{}", self.single_if(&cond, &assign));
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
            ClassExportOp::Ctor => {
                entry.ctor_fn = Some((fn_ident, extract_fn_param_count(item)));
            }
            ClassExportOp::Getter(prop) => entry.getters.push((prop, fn_ident)),
            ClassExportOp::Setter(prop) => entry.setters.push((prop, fn_ident)),
            ClassExportOp::Method(method) => {
                let arity = extract_fn_param_count(item).and_then(|n| n.checked_sub(1));
                entry.methods.push((method, fn_ident, arity));
            }
            ClassExportOp::ConsumingMethod(method) => {
                let arity = extract_fn_param_count(item).and_then(|n| n.checked_sub(1));
                entry.consuming_methods.push((method, fn_ident, arity));
            }
            ClassExportOp::StaticCtor(method) => {
                entry
                    .static_ctors
                    .push((method, fn_ident, extract_fn_param_count(item)));
            }
            ClassExportOp::StaticMethod(method) => {
                entry
                    .static_methods
                    .push((method, fn_ident, extract_fn_param_count(item)));
            }
        }
    }
    if classes.is_empty() {
        return String::new();
    }

    let ct_token = pick_ctor_token(unit, renames, &classes);
    let mut emitter = ClassEmitter::new(opts.minify.is_enabled(), &ct_token);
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

    use mires_jsast::dts::{encode_class_export, encode_default_export, ClassExportOp};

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
        assert!(
            inline_text.contains("const __mires_ct = Symbol();\n"),
            "expected unit-private constructor token:\n{inline_text}"
        );
        assert!(
            !inline_text.contains("Object.create("),
            "_fromPtr must construct through class constructor, not Object.create:\n{inline_text}"
        );
        assert!(
            !inline_text.contains("...a"),
            "all fixed-arity methods/ctors must avoid rest/spread:\n{inline_text}"
        );
        assert!(inline_text.contains("add(a0) {"), "{inline_text}");
        assert!(inline_text.contains("intoValue() {"), "{inline_text}");
        assert!(inline_text.contains("static fromZero() {"), "{inline_text}");
        assert!(inline_text.contains("static pi() {"), "{inline_text}");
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
        assert!(
            min_text.contains("const __mires_ct=Symbol();\n"),
            "{min_text}"
        );
        assert!(!min_text.contains("Object.create("), "{min_text}");
        assert!(!min_text.contains("...a"), "{min_text}");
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
  assert.throws(() => new MathBox(), /MathBox cannot be constructed directly/);
  const mb = MathBox._fromPtr(77);
  assert.ok(mb instanceof MathBox);
  assert.deepStrictEqual(Object.getOwnPropertyNames(mb), ['_ptr']);

  const c = new Counter(10);
  assert.deepStrictEqual(Object.getOwnPropertyNames(c), ['_ptr']);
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
  assert.ok(c2 instanceof Counter);
  assert.deepStrictEqual(Object.getOwnPropertyNames(c2), ['_ptr']);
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

    #[test]
    fn extract_fn_param_count_handles_fixed_default_destructuring_and_rest_params() {
        let mk = |name: &str, js: &str| make_exported_fn(name.to_owned(), js.to_owned());
        assert_eq!(extract_fn_param_count(&mk("f", "function f() {}")), Some(0));
        assert_eq!(
            extract_fn_param_count(&mk("f", "// comment\nfunction f(a) { return a; }")),
            Some(1)
        );
        assert_eq!(
            extract_fn_param_count(&mk(
                "f",
                "function f(a, b = foo(1, 2), { c, d } = { c: 1, d: 2 }, [e, ...r],) {}"
            )),
            Some(4)
        );
        assert_eq!(
            extract_fn_param_count(&mk("f", "function f(...args) {}")),
            None
        );
        assert_eq!(
            extract_fn_param_count(&mk("f", "function f(a, ...rest) {}")),
            None
        );
        assert_eq!(
            extract_fn_param_count(&mk("f", "const f = (a, b) => a + b;")),
            None
        );

        // When JIR summary carries an `AbiSignature`, `extract_fn_param_count` uses it directly
        // without re-lexing `item.js`.
        let mut with_jir = mk("f", "/* non-function placeholder */");
        with_jir.jir = crate::item::LinkJir::from_summary(crate::jir::summary::ItemSummary {
            key: crate::jir::summary::SemanticKey {
                link_name: "f".to_owned(),
                item: None,
            },
            body_hash: None,
            semantic_hash: None,
            availability: crate::jir::summary::Availability::Available,
            deps: Vec::new(),
            abi: Some(crate::jir::semantic::AbiSignature {
                parameters: 3,
                ..Default::default()
            }),
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::exported("f".to_owned()),
            order: None,
            dts: false,
            fallback: Default::default(),
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: Default::default(),
        });
        assert_eq!(extract_fn_param_count(&with_jir), Some(3));
    }

    #[test]
    fn fixed_arity_ctors_rest_fallback_and_ct_token_collision_avoidance_run_in_node() {
        let dir = temp_dir("fixed-arity-ct-token");

        let zero_ctor = encode_class_export("Zero", ClassExportOp::Ctor);
        let zero_get = encode_class_export("Zero", ClassExportOp::Method("val"));
        let tri_ctor = encode_class_export("Triple", ClassExportOp::Ctor);
        let tri_sum = encode_class_export("Triple", ClassExportOp::Method("sumWith"));
        let tri_make = encode_class_export("Triple", ClassExportOp::StaticCtor("fromPair"));
        let var_ctor = encode_class_export("Variadic", ClassExportOp::Ctor);
        let var_call = encode_class_export("Variadic", ClassExportOp::Method("join"));

        // Deliberately define `__mires_ct` in the unit so the synthesized token must pick `__mires_ct_0`.
        let collision_item = make_exported_fn(
            "__mires_ct".to_owned(),
            "function __mires_ct() { return 'user'; }\n".to_owned(),
        );
        let owned = [
            collision_item,
            make_exported_fn(
                zero_ctor.clone(),
                format!("function {zero_ctor}() {{ return 42; }}\n"),
            ),
            make_exported_fn(
                zero_get.clone(),
                format!("function {zero_get}(p) {{ return p; }}\n"),
            ),
            make_exported_fn(
                tri_ctor.clone(),
                format!("function {tri_ctor}(a, b, c) {{ return a + b * 10 + c * 100; }}\n"),
            ),
            make_exported_fn(
                tri_sum.clone(),
                format!("function {tri_sum}(p, x, y) {{ return p + x + y; }}\n"),
            ),
            make_exported_fn(
                tri_make.clone(),
                format!("function {tri_make}(x, y) {{ return x + y; }}\n"),
            ),
            make_exported_fn(
                var_ctor.clone(),
                format!("function {var_ctor}(...xs) {{ return xs.length; }}\n"),
            ),
            make_exported_fn(
                var_call.clone(),
                format!("function {var_call}(p, ...xs) {{ return p + xs.reduce((a, b) => a + b, 0); }}\n"),
            ),
        ];
        let items: Vec<&LinkItem> = owned.iter().collect();

        let mod_path = dir.join("classes.mjs");
        let opts = Opts {
            modules: Modules::Esm,
            runtime: RuntimeMode::None,
            ..Opts::default()
        };
        let dcx = Sink::new();
        let printed = print_units_with_opts(
            &dcx,
            &opts,
            &BTreeMap::new(),
            &[Unit {
                label: "classes".to_owned(),
                path: Some(mod_path.clone()),
                items,
                exports: BTreeSet::new(),
                entry: None,
            }],
            false,
        );
        assert_eq!(dcx.errors(), 0);
        let text = &printed[0].text;
        assert!(
            text.contains("const __mires_ct_0 = Symbol();\n"),
            "expected collision-free token `__mires_ct_0`:\n{text}"
        );
        assert!(
            text.contains("constructor(a0, a1) { if (a0 === __mires_ct_0)"),
            "expected 0-arg ctor with token check:\n{text}"
        );
        assert!(
            text.contains("constructor(a0, a1, a2) { if (a0 === __mires_ct_0)"),
            "expected 3-arg ctor with exact fixed params:\n{text}"
        );
        assert!(text.contains("sumWith(a0, a1) {"), "{text}");
        assert!(text.contains("static fromPair(a0, a1) {"), "{text}");
        assert!(
            text.contains("constructor(...a) { if (a[0] === __mires_ct_0)"),
            "expected variadic fallback ctor:\n{text}"
        );
        assert!(text.contains("join(...a) {"), "{text}");

        fs::write(&mod_path, text).expect("write classes.mjs");
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "\
import assert from 'node:assert';
import { Zero, Triple, Variadic, __mires_ct } from './classes.mjs';

assert.strictEqual(__mires_ct(), 'user');

const z1 = new Zero();
const z2 = Zero._fromPtr(99);
assert.strictEqual(z1.val(), 42);
assert.strictEqual(z2.val(), 99);
assert.ok(z2 instanceof Zero);
assert.deepStrictEqual(Object.getOwnPropertyNames(z1), ['_ptr']);
assert.deepStrictEqual(Object.getOwnPropertyNames(z2), ['_ptr']);

const t1 = new Triple(1, 2, 3);
const t2 = Triple.fromPair(10, 20);
assert.strictEqual(t1.sumWith(4, 5), 330);
assert.strictEqual(t2.sumWith(1, 2), 33);
assert.ok(t2 instanceof Triple);

const v1 = new Variadic(1, 2, 3, 4);
const v2 = Variadic._fromPtr(10);
assert.strictEqual(v1.join(5, 6), 15);
assert.strictEqual(v2.join(1, 2, 3), 16);
",
        )
        .expect("write runner");
        let out = Command::new("node").arg(&runner).output().expect("node");
        assert!(
            out.status.success(),
            "node fixed-arity/ct-token test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
