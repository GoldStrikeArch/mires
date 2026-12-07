//! Minification: shorter names, in two passes that run in two different places.
//!
//! `-Cllvm-args=js-minify=on` turns on three things at once. Two of them live here:
//!
//! * [`shorten_locals_decl`] renames a function's **locals** — parameters, `let`s, the `$`-temporaries,
//!   the structurizer's labels — to `a`, `b`, `c`, ... It runs at codegen time, on the JavaScript
//!   AST, once per item.
//! * [`item_renames`] renames the program's **items** — every top level function, static and vtable
//!   whose name is not fixed — to `$a`, `$b`, `$c`, ... It runs at link time, on the finished
//!   program text, once.
//!
//! The third is the compact printer, which is `jsast::Style::Compact` and belongs to the printer.
//!
//! # Why the two passes cannot be one
//!
//! Renaming an item requires seeing every reference to it, which only the link step can: an item is
//! codegenned by whichever crate instantiated it and may be called from any other. But by the time
//! the link step runs, an item is *text* — `link.rs` splices printed declarations, it does not hold
//! ASTs, and there is no JavaScript parser in this backend to give it any. So the item pass is
//! textual, and the local pass, which needs scopes and therefore the AST, has to happen earlier,
//! where the whole program is not visible.
//!
//! That split is fine because the two namespaces are made disjoint by construction: **a generated
//! item name always starts with `$` and a codegen-minified local name never does.** Link-time
//! lowerers can also add `$`-prefixed compiler locals after the local pass; the item allocator
//! reserves every such identifier already present in the final corpus. A local can therefore never
//! shadow an item, whatever order the two passes run in and whichever crate each name came from.
//! It is also why the item pass may be textual without being a guess — see below.
//!
//! # Why a textual item rename is sound
//!
//! The pass never asks what an identifier *is*. It substitutes an identifier only when the exact
//! string is a name in the link step's own item table, which is the same table `link.rs` intersects
//! `refs` against. Three rules keep that from firing anywhere it should not:
//!
//! * string literals are skipped, so an enum variant's name, a def path or a zombie message that
//!   happens to spell an item name is left alone. A variant tag is the case that matters: it is
//!   compared with `===` against the same string the constructor built, and both sides have to keep
//!   whatever the Rust source called the variant;
//! * `//` comments are skipped, for the same reason;
//! * an identifier directly after a `.` is a property, and properties are a different namespace —
//!   the same structural argument `jsast::visit_idents` already relies on.
//!
//! The scanner is [`rcgjs_object::jslex::Lexer`], which handles the full ES2018+ lexical grammar —
//! single- and double-quoted strings, template literals (descending into `${...}` expressions),
//! line and block comments, regular expression literals, and numeric/BigInt literals — so verbatim
//! JavaScript in `js!{}` blocks is lexed with the same accuracy as printer output.
//!
//! # The allocator
//!
//! js_of_ocaml's `js_assign.ml` documents the strategy and the measurements behind it: assign
//! `a`, `b`, ... to parameters positionally first (so that call sites and signatures across the
//! program share a spelling, which is what a compressor rewards), then take the remaining names in
//! order of *occurrence count*, giving each the shortest name still free. Greedy, no interference
//! graph, and measured there within 0.06% of the ILP optimum. The alphabet is jsoo's too: 54
//! characters may start an identifier and 64 may continue one, encoded little-endian so that the
//! common short names stay short — minus `$` in the leading position, which is what reserves that
//! namespace for the item pass.
//!
//! # What is deliberately not renamed
//!
//! * **Item names, at codegen time.** They carry the `$h` hash infix and are the link step's
//!   business; the local pass sees them as free identifiers and merely refuses to reuse them.
//! * **Fixed names** (`#[no_mangle]`, `#[export_name]`, an imported binding), at either pass.
//!   `counter_clicked` is called from `demo/index.html` and `rust_entry` from `scripts/entry.js`;
//!   renaming those would be renaming the program's public interface.
//! * **`__rt`, the imported bindings and the JavaScript globals.** They are free identifiers in
//!   every function that uses one, so the local pass already refuses to reuse their spellings;
//!   `GLOBALS` and `IMPORT_PREFIX` additionally refuse them in functions that do *not*, which is
//!   belt and braces at the price of a lookup.
//! * **`refs`.** A `JsItem`'s reference set is left exactly as codegen computed it. It is an
//!   over-approximation intersected with the item table, and local renaming cannot change which
//!   *item* names an item mentions; recomputing it would only swap one set of junk entries (`acc`,
//!   `_3`) for another (`a`, `b`), and the junk is what the intersection exists to discard.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rcgjs_object::item::{ItemMap, LinkItem};
use rcgjs_object::jslex;
use rcgjs_object::opts::{EcmaTarget, MinifyMode};

use crate::jsast::{self, AssignTarget, CompoundOp, Expr, Stmt};

/// Globals the emitted JavaScript reads. A generated name is never one of these.
///
/// The same list as `names.rs::RESERVED`, for the same reason and one step further along: a local
/// named `Math` would shadow the real one. In practice the allocator cannot reach a name this long
/// (three characters need more than 3445 distinct locals in one function), so this is insurance,
/// not a working rule.
///
/// `__rt` is the runtime shim under either module mode: a global the host defines in a script, the
/// imported namespace in an ES module. Shadowing it would break the same calls either way.
const GLOBALS: &[&str] = &[
    "__rt",
    "Array",
    "ArrayBuffer",
    "BigInt",
    "Boolean",
    "CompressionStream",
    "DataView",
    "DecompressionStream",
    "Error",
    "Infinity",
    "Math",
    "NaN",
    "Number",
    "Object",
    "String",
    "Symbol",
    "Uint8Array",
    "arguments",
    "console",
    "eval",
    "globalThis",
    "undefined",
];

// -------------------------------------------------------------------------------------------
// The alphabet
// -------------------------------------------------------------------------------------------

/// The prefix a binding imported from the DOM runtime carries: `_$insert`, `_$template`.
///
/// No generated name ever starts with it, so however many locals a function has, none of them can
/// shadow an imported binding. A prefix rather than a list of names, because which bindings exist
/// is the DOM runtime's ABI and not this backend's business.
const IMPORT_PREFIX: &str = "_$";

/// The prefix `jsc-link`'s minified inline runtime prelude claims for its module-scope helpers
/// (`$_a`, `$_b`, ...). Reserving it keeps large programs (>4,000 minified items) from colliding
/// with inline runtime declarations prepended after item minification.
const RUNTIME_INLINE_PREFIX: &str = "$_";

/// Characters that may start a generated *local* name. js_of_ocaml's 54, minus `$`.
const LOCAL_FIRST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
/// Characters that may continue any generated name. js_of_ocaml's 64.
const REST: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$";

/// Encodes the `n`th name over `(first, rest)` into `buf`, little-endian: the last character
/// varies fastest, so a low `n` is a short name. Handing the low numbers to the frequent names is
/// the whole of the strategy.
///
/// A direct port of js_of_ocaml's `Var_printer.Alphabet.to_string`.
fn nth_name_into<'a>(first: &str, rest: &str, n: usize, buf: &'a mut [u8; 16]) -> &'a str {
    let (first, rest) = (first.as_bytes(), rest.as_bytes());
    // How many characters `n` needs: one, plus one per whole `rest.len()` beyond the first block.
    let mut size = 1;
    let mut x = n;
    while x >= first.len() {
        x = (x - first.len()) / rest.len();
        size += 1;
    }

    let mut x = n;
    for i in (1..size).rev() {
        x -= first.len();
        buf[i] = rest[x % rest.len()];
        x /= rest.len();
    }
    buf[0] = first[x];
    std::str::from_utf8(&buf[..size]).expect("the alphabets are ASCII")
}

#[cfg(test)]
fn nth_name(first: &str, rest: &str, n: usize) -> String {
    let mut buf = [0u8; 16];
    nth_name_into(first, rest, n, &mut buf).to_owned()
}

/// Hands out the shortest name not yet used and not in an exclusion set.
struct Names<'a> {
    first: &'static str,
    rest: &'static str,
    /// Prepended to every name, which is how the item pass claims the `$` namespace.
    prefix: &'static str,
    next: usize,
    excluded: &'a BTreeSet<String>,
}

impl<'a> Names<'a> {
    /// Names for locals and labels: `a`, `b`, ..., never starting with `$`.
    #[cfg(test)]
    fn locals(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: LOCAL_FIRST,
            rest: REST,
            prefix: "",
            next: 0,
            excluded,
        }
    }

    /// Names for items: `$a`, `$b`, ..., which no local can ever be.
    fn items(excluded: &'a BTreeSet<String>) -> Names<'a> {
        Names {
            first: REST,
            rest: REST,
            prefix: "$",
            next: 0,
            excluded,
        }
    }

    fn take(&mut self) -> String {
        let mut buf = [0u8; 16];
        loop {
            let suffix = nth_name_into(self.first, self.rest, self.next, &mut buf);
            self.next += 1;
            let name = format!("{}{suffix}", self.prefix);
            if jsast::is_reserved(&name)
                || name.starts_with(IMPORT_PREFIX)
                || name.starts_with(RUNTIME_INLINE_PREFIX)
                || self.excluded.contains(&name)
            {
                continue;
            }
            return name;
        }
    }
}

/// Hands out the next available local/label name into `buf` without allocating a `String`.
fn next_local_name<'a>(
    next: &mut usize,
    excluded: &HashSet<&str>,
    buf: &'a mut [u8; 16],
) -> &'a str {
    loop {
        let n = *next;
        *next += 1;
        let len = {
            let candidate = nth_name_into(LOCAL_FIRST, REST, n, buf);
            if jsast::is_reserved(candidate)
                || candidate.starts_with(IMPORT_PREFIX)
                || candidate.starts_with(RUNTIME_INLINE_PREFIX)
                || excluded.contains(candidate)
            {
                continue;
            }
            candidate.len()
        };
        return std::str::from_utf8(&buf[..len]).expect("the alphabets are ASCII");
    }
}

// -------------------------------------------------------------------------------------------
// Pass 1: locals, at codegen time
// -------------------------------------------------------------------------------------------

/// Renames the locals of one declaration and updates its source-map name table accordingly.
/// A no-op unless `minify` is enabled.
pub fn shorten_locals_decl(decl: &mut Stmt, names: &mut [(String, String)], minify: MinifyMode) {
    if !minify.is_enabled() {
        return;
    }
    let renames = shorten_locals_in(decl);
    rename_source_names(names, &renames);
}

fn rename_source_names(names: &mut [(String, String)], renames: &BTreeMap<String, String>) {
    for (emitted, _) in names {
        if let Some(short) = renames.get(emitted) {
            *emitted = short.clone();
        }
    }
}

/// Renames the locals of one declaration whatever the build's options say.
///
/// [`shorten_locals_decl`] is a no-op without `js-minify`, so a caller that wants to know what ONE item
/// would cost minified cannot use it: it would measure the lowering's own local names. This is the
/// same renaming with the option check left out, for a measurement made on a clone. It is never
/// what a build prints — a program whose locals were shortened here and nowhere else would be
/// half-minified.
pub fn shorten_locals_for_measurement(decl: &mut Stmt) {
    let _ = shorten_locals_in(decl);
}

/// Computes the exact signed compact-byte length delta that [`shorten_locals_for_measurement`]
/// would apply to `decl`, without cloning or mutating `decl`.
///
/// Returns `None` if `target == EcmaTarget::Es2018` and `decl` contains an `&&=`/`||=` compound
/// assignment (which the ES2018 printer duplicates when lowering `a ||= b` to `a || (a = b)`),
/// signalling the caller to fall back to the exact clone-and-rename path.
pub fn shorten_locals_len_delta(decl: &Stmt, target: EcmaTarget) -> Option<isize> {
    let Some((own, collect)) = Collect::from_decl(decl) else {
        return Some(0);
    };
    if collect.has_raw {
        return Some(0);
    }
    if target == EcmaTarget::Es2018 && collect.has_es2018_logical_assign {
        return None;
    }

    let mut delta: isize = 0;
    collect.for_each_var_assignment(own, |name, count, short| {
        delta += (short.len() as isize - name.len() as isize) * count as isize;
    });
    collect.for_each_label_assignment(|name, count, short| {
        delta += (short.len() as isize - name.len() as isize) * count as isize;
    });
    Some(delta)
}

/// Renames the locals of one declaration.
///
/// The declaration's own name is the item's, which only the link step may touch, so it goes into
/// the exclusion set rather than into the pool. Everything a function body declares — parameters,
/// `let`s, `const`s, the parameters of the arrows in it — is one flat pool, which is both simpler
/// than js_of_ocaml's per-scope bitsets and correct: renaming by name is a bijection over the
/// function's identifiers, so whatever shadowing the input had, the output has exactly the same.
fn shorten_locals_in(decl: &mut Stmt) -> BTreeMap<String, String> {
    let (vars, labels) = {
        let Some((own, collect)) = Collect::from_decl(decl) else {
            return BTreeMap::new();
        };
        // Verbatim JavaScript is opaque: it could mention any of these names and the walk would
        // never know. A `js!{}` block is one, so an item holding a block keeps its long local
        // names rather than being miscompiled.
        if collect.has_raw {
            return BTreeMap::new();
        }
        let mut vars = BTreeMap::new();
        collect.for_each_var_assignment(own, |name, _, short| {
            vars.insert(name.to_owned(), short.to_owned());
        });
        // Labels are a namespace of their own in JavaScript: `a: for (;;) break a;` is legal
        // beside a variable `a`, so the labels start the alphabet again.
        let mut labels = BTreeMap::new();
        collect.for_each_label_assignment(|name, _, short| {
            labels.insert(name.to_owned(), short.to_owned());
        });
        (vars, labels)
    };

    let mut apply = Apply {
        vars: &vars,
        labels: &labels,
    };
    match decl {
        Stmt::FunctionDecl { params, body, .. } => {
            for param in params.iter_mut() {
                Apply::rename(&vars, param);
            }
            jsast::VisitMut::visit_stmts_mut(&mut apply, body);
        }
        Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => {
            jsast::VisitMut::visit_expr_mut(&mut apply, init);
        }
        _ => {}
    }
    vars
}

/// Every name a declaration binds, every name it mentions, and how often — borrowed directly from
/// the AST with zero string allocations.
#[derive(Default)]
struct Collect<'a> {
    declared: HashSet<&'a str>,
    /// Parameters in the order they are declared, function's own first. Deduplicated: two arrows
    /// may spell their parameter the same way.
    params: Vec<&'a str>,
    /// Occurrences of every identifier, bound or free. A name not in `declared` is free.
    tally: HashMap<&'a str, usize>,
    labels: HashSet<&'a str>,
    label_tally: HashMap<&'a str, usize>,
    has_raw: bool,
    has_es2018_logical_assign: bool,
    catch_bindings: HashSet<&'a str>,
}

impl<'a> Collect<'a> {
    fn from_decl(decl: &'a Stmt) -> Option<(Option<&'a str>, Self)> {
        let mut collect = Self::default();
        let own = match decl {
            Stmt::FunctionDecl { name, params, body } => {
                for param in params {
                    collect.add_param(param.as_str());
                }
                for stmt in body {
                    collect.visit_stmt(stmt);
                }
                Some(name.as_str())
            }
            // A module level binding: a `static`, a vtable. Its name is the item's; its initializer
            // may still hold arrows with parameters of their own.
            Stmt::Let(name, Some(init)) | Stmt::Const(name, init) => {
                collect.visit_expr(init);
                Some(name.as_str())
            }
            _ => return None,
        };
        Some((own, collect))
    }

    fn add_param(&mut self, name: &'a str) {
        if self.declared.insert(name) {
            self.params.push(name);
        }
        *self.tally.entry(name).or_default() += 1;
    }

    fn declared(&mut self, name: &'a str) {
        self.declared.insert(name);
        *self.tally.entry(name).or_default() += 1;
    }

    fn used(&mut self, name: &'a str) {
        *self.tally.entry(name).or_default() += 1;
    }

    fn label_declared(&mut self, name: &'a str) {
        self.labels.insert(name);
        *self.label_tally.entry(name).or_default() += 1;
    }

    fn label_used(&mut self, name: &'a str) {
        *self.label_tally.entry(name).or_default() += 1;
    }

    fn catch_binding(&mut self, name: &'a str) {
        // The flat renamer cannot distinguish a catch binding from a free identifier outside
        // that catch. Reserve its spelling throughout the function, including nested catches.
        self.catch_bindings.insert(name);
        self.used(name);
    }

    fn excluded(&self, own: Option<&'a str>) -> HashSet<&'a str> {
        let mut excluded = HashSet::with_capacity(
            GLOBALS.len() + self.catch_bindings.len() + self.tally.len() + 1,
        );
        excluded.extend(GLOBALS.iter().copied());
        excluded.extend(own);
        excluded.extend(self.catch_bindings.iter().copied());
        for &name in self.tally.keys() {
            if !self.declared.contains(name) {
                excluded.insert(name);
            }
        }
        excluded
    }

    /// Assigns short names to variables: parameters positionally, then the rest by falling
    /// occurrence count.
    ///
    /// The tie-break on the name is not cosmetic. It makes the output a function of the input
    /// alone — two runs of the same compilation must agree — and js_of_ocaml measured 1.8% off its
    /// compressed size by ordering ties this way rather than leaving them to the hash table.
    fn for_each_var_assignment(
        &self,
        own: Option<&'a str>,
        mut f: impl FnMut(&'a str, usize, &str),
    ) {
        let excluded = self.excluded(own);
        let mut next = 0usize;
        let mut buf = [0u8; 16];
        let mut assigned_params: HashSet<&'a str> = HashSet::with_capacity(self.params.len());
        for &param in &self.params {
            if assigned_params.insert(param) {
                let short = next_local_name(&mut next, &excluded, &mut buf);
                if !self.catch_bindings.contains(param) {
                    let count = self.tally.get(param).copied().unwrap_or(0);
                    f(param, count, short);
                }
            }
        }
        let mut rest: Vec<(&'a str, usize)> = self
            .tally
            .iter()
            .filter(|(&name, _)| self.declared.contains(name) && !assigned_params.contains(name))
            .map(|(&name, &count)| (name, count))
            .collect();
        rest.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (name, count) in rest {
            let short = next_local_name(&mut next, &excluded, &mut buf);
            if !self.catch_bindings.contains(name) {
                f(name, count, short);
            }
        }
    }

    fn for_each_label_assignment(&self, mut f: impl FnMut(&'a str, usize, &str)) {
        if self.labels.is_empty() {
            return;
        }
        let empty = HashSet::new();
        let mut next = 0usize;
        let mut buf = [0u8; 16];
        let mut rest: Vec<(&'a str, usize)> = self
            .label_tally
            .iter()
            .filter(|(&name, _)| self.labels.contains(name))
            .map(|(&name, &count)| (name, count))
            .collect();
        rest.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (name, count) in rest {
            let short = next_local_name(&mut next, &empty, &mut buf);
            f(name, count, short);
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Let(name, init) => {
                self.declared(name.as_str());
                if let Some(init) = init {
                    self.visit_expr(init);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    self.declared(name.as_str());
                    if let Some(init) = init {
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Const(name, init) => {
                self.declared(name.as_str());
                self.visit_expr(init);
            }
            Stmt::Labeled(label, inner) => {
                self.label_declared(label.as_str());
                self.visit_stmt(inner);
            }
            Stmt::LoopForever(body) => {
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Continue(label) | Stmt::Break(label) => {
                if let Some(label) = label {
                    self.label_used(label.as_str());
                }
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.declared(name.as_str());
                for param in params {
                    self.add_param(param.as_str());
                }
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                for s in body {
                    self.visit_stmt(s);
                }
                self.catch_binding(binding.as_str());
                for s in handler {
                    self.visit_stmt(s);
                }
            }
            Stmt::Raw(_) => self.has_raw = true,
            Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => {}
            Stmt::Return(expr) => {
                if let Some(e) = expr {
                    self.visit_expr(e);
                }
            }
            Stmt::Throw(expr) | Stmt::ExprStmt(expr) => self.visit_expr(expr),
            Stmt::If(cond, then_b, else_b) => {
                self.visit_expr(cond);
                for s in then_b {
                    self.visit_stmt(s);
                }
                if let Some(eb) = else_b {
                    for s in eb {
                        self.visit_stmt(s);
                    }
                }
            }
            Stmt::While(cond, body) => {
                self.visit_expr(cond);
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Block(body) => {
                for s in body {
                    self.visit_stmt(s);
                }
            }
            Stmt::Switch(disc, cases) => {
                self.visit_expr(disc);
                for case in cases {
                    for test in case.tests() {
                        self.visit_expr(test);
                    }
                    for s in case.body() {
                        self.visit_stmt(s);
                    }
                }
            }
        }
    }

    fn visit_assign_target(&mut self, target: &'a AssignTarget) {
        match target {
            AssignTarget::Ident(name) => self.used(name.as_str()),
            AssignTarget::Member(obj, _) => self.visit_expr(obj),
            AssignTarget::Index(obj, idx) => {
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Ident(name) => self.used(name.as_str()),
            Expr::Arrow(params, body) => {
                for param in params {
                    self.add_param(param.as_str());
                }
                match body {
                    jsast::ArrowBody::Expr(e) => self.visit_expr(e),
                    jsast::ArrowBody::Block(stmts) => {
                        for s in stmts {
                            self.visit_stmt(s);
                        }
                    }
                }
            }
            Expr::Raw(_) => self.has_raw = true,
            Expr::CompoundAssign(op, target, value) => {
                if matches!(op, CompoundOp::And | CompoundOp::Or) {
                    self.has_es2018_logical_assign = true;
                }
                self.visit_assign_target(target);
                self.visit_expr(value);
            }
            Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::BigInt(_)
            | Expr::Undefined
            | Expr::Null => {}
            Expr::Unary(_, inner) | Expr::Member(inner, _) => {
                self.visit_expr(inner);
            }
            Expr::Binary(_, l, r) | Expr::Index(l, r) => {
                self.visit_expr(l);
                self.visit_expr(r);
            }
            Expr::Assign(target, r) => {
                self.visit_assign_target(target);
                self.visit_expr(r);
            }
            Expr::Cond(c, t, f) => {
                self.visit_expr(c);
                self.visit_expr(t);
                self.visit_expr(f);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a.expr());
                }
            }
            Expr::Array(items) => {
                for item in items {
                    self.visit_expr(item.expr());
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.visit_expr(item);
                }
            }
            Expr::Object(entries) => {
                for (_, val) in entries {
                    self.visit_expr(val);
                }
            }
        }
    }
}

/// Rank of an ASCII identifier byte in [`REST`]'s canonical allocator order (`a..z`, `A..Z`,
/// `0..9`, `_`, `$`), with a deterministic fallback for any other byte.
fn ident_char_rank(b: u8) -> u16 {
    match b {
        b'a'..=b'z' => u16::from(b - b'a'),
        b'A'..=b'Z' => 26 + u16::from(b - b'A'),
        b'0'..=b'9' => 52 + u16::from(b - b'0'),
        b'_' => 62,
        b'$' => 63,
        _ => 64 + u16::from(b),
    }
}

/// Orders identifiers in the exact canonical order handed out by [`nth_name_into`]
/// (`a, b, ..., z, A, ..., Z, _, aa, ab, ...`) so uninitialized `let` runs share identical
/// prefixes across functions for downstream compression.
fn cmp_canonical_ident(a: &str, b: &str) -> std::cmp::Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        a.bytes()
            .map(ident_char_rank)
            .cmp(b.bytes().map(ident_char_rank))
    })
}

/// Sorts every maximal contiguous run of uninitialized bindings (`init.is_none()`) inside a
/// `Stmt::Lets` binding list in canonical short-name order, leaving every initialized binding
/// and its relative evaluation order unchanged.
fn sort_uninit_lets(decls: &mut [(String, Option<Expr>)]) {
    let mut i = 0;
    while i < decls.len() {
        if decls[i].1.is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < decls.len() && decls[i].1.is_none() {
            i += 1;
        }
        if i - start > 1 {
            decls[start..i].sort_by(|a, b| cmp_canonical_ident(&a.0, &b.0));
        }
    }
}

/// Sorts every maximal contiguous run of uninitialized `Stmt::Let(_, None)` statements in a
/// statement slice in canonical short-name order, leaving all other statements untouched.
fn sort_adjacent_uninit_let_stmts(stmts: &mut [Stmt]) {
    let mut i = 0;
    while i < stmts.len() {
        if !matches!(stmts[i], Stmt::Let(_, None)) {
            i += 1;
            continue;
        }
        let start = i;
        while i < stmts.len() && matches!(stmts[i], Stmt::Let(_, None)) {
            i += 1;
        }
        if i - start > 1 {
            stmts[start..i].sort_by(|a, b| match (a, b) {
                (Stmt::Let(na, None), Stmt::Let(nb, None)) => cmp_canonical_ident(na, nb),
                _ => std::cmp::Ordering::Equal,
            });
        }
    }
}

struct Apply<'a> {
    vars: &'a BTreeMap<String, String>,
    labels: &'a BTreeMap<String, String>,
}

impl Apply<'_> {
    fn rename(map: &BTreeMap<String, String>, name: &mut String) {
        if let Some(short) = map.get(name.as_str()) {
            name.clone_from(short);
        }
    }
}

impl jsast::VisitMut for Apply<'_> {
    fn visit_stmts_mut(&mut self, stmts: &mut [Stmt]) {
        for stmt in stmts.iter_mut() {
            self.visit_stmt_mut(stmt);
        }
        sort_adjacent_uninit_let_stmts(stmts);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(name, init) => {
                Self::rename(self.vars, name);
                if let Some(init) = init {
                    self.visit_expr_mut(init);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls.iter_mut() {
                    Self::rename(self.vars, name);
                    if let Some(init) = init {
                        self.visit_expr_mut(init);
                    }
                }
                sort_uninit_lets(decls);
            }
            Stmt::Const(name, init) => {
                Self::rename(self.vars, name);
                self.visit_expr_mut(init);
            }
            Stmt::Labeled(label, inner) => {
                Self::rename(self.labels, label);
                self.visit_stmt_mut(inner);
            }
            Stmt::Continue(label) | Stmt::Break(label) => {
                if let Some(label) = label {
                    Self::rename(self.labels, label);
                }
            }
            // Never emitted inside a body today; treated as a nested binding rather than assumed away.
            Stmt::FunctionDecl { name, params, body } => {
                Self::rename(self.vars, name);
                for param in params {
                    Self::rename(self.vars, param);
                }
                self.visit_stmts_mut(body);
            }
            // An import declares names the whole program shares, and `link.rs` keeps them exactly
            // as they are spelled: renaming one here would rewrite the binding inside the `import`
            // and leave every use of it looking for something the module does not export.
            Stmt::Import { .. } => {}
            // `TryCatch` keeps its `binding` unchanged while walking `body` and `handler`.
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Ident(name) => Self::rename(self.vars, name),
            Expr::Arrow(params, _) => {
                for param in params {
                    Self::rename(self.vars, param);
                }
                jsast::walk_expr_mut(self, expr);
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Ident(name) => Self::rename(self.vars, name),
            _ => jsast::walk_assign_target_mut(self, target),
        }
    }
}

// -------------------------------------------------------------------------------------------
// Pass 2: item names, at link time
// -------------------------------------------------------------------------------------------

/// The short name every item whose name is not fixed is renamed to: `$a`, `$b`, ...
///
/// `items` is the printed set, which is where both the names to rename and the names that must
/// survive come from, and `corpus` is the text those items were printed as. The two are separate
/// arguments because a split program is several files printed out of one item set, and one map over
/// the concatenation is what gives a name that crosses a file boundary the same spelling on both
/// sides. [`apply_renames`] does the rewriting.
pub fn item_renames(corpus: &str, items: &[&LinkItem]) -> BTreeMap<String, String> {
    let mut renamable: BTreeSet<String> = BTreeSet::new();
    let mut kept: BTreeSet<String> = BTreeSet::new();
    for item in items {
        let name = item.name.as_str().to_owned();
        // A fixed name is one something outside the program spells out: `rust_entry`,
        // `counter_clicked`, an imported binding. It is fixed whichever crate the item came from,
        // because a dependency's `#[no_mangle]` item is called by that name from outside too.
        if item.linkage.fixed_name().is_some() {
            kept.insert(name);
        } else {
            renamable.insert(name);
        }
    }
    if renamable.is_empty() {
        return BTreeMap::new();
    }

    // An item whose name is also a **property** name anywhere in the program keeps its own name.
    //
    // The two live in different JavaScript namespaces, but this pass rewrites text, and the
    // scanner below can tell a property read (`d.exp`) from a name in code position while an
    // object literal's *key* (`{ exp: e }`) reads exactly like one. Renaming the item would
    // rewrite the key with it and leave the reads looking for a field that is no longer there.
    //
    // It is a real collision rather than a hypothetical one: `compiler_builtins` exports `exp`,
    // and `core`'s float formatter passes a `flt2dec::Decoded` whose field is also `exp`, so any
    // program that formats an `f64` has both. Keeping one long name costs a few bytes; the
    // alternative is a silently wrong program.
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

    // Link-time lowerers run after [`shorten_locals`] and use `$`-prefixed compiler locals. Keep
    // those exact names out of the item allocator's `$` namespace so a shortened callee cannot be
    // shadowed by one of them. Names of actual items remain available for renaming.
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

/// Rewrites every identifier [`item_renames`] gave a short name.
///
/// An empty map leaves the text alone, byte for byte, which is what a program with nothing to
/// rename gets.
pub fn apply_renames(program: &str, renames: &BTreeMap<String, String>) -> String {
    rewrite(program, renames).0
}

/// Computes `apply_renames(program, renames).len()` in one streaming pass without allocating a
/// rewritten string or computing UTF-16 source-map column deltas.
pub fn renamed_len(program: &str, renames: &BTreeMap<String, String>) -> usize {
    if renames.is_empty() {
        return program.len();
    }
    let mut delta: isize = 0;
    for_each_ident(program, |_, ident| {
        if let Some(short) = renames.get(ident) {
            delta += short.len() as isize - ident.len() as isize;
        }
    });
    usize::try_from(program.len() as isize + delta)
        .expect("renamed program byte length stays nonnegative")
}

/// Rewrites item identifiers and rebases the item's generated source-map columns with them.
///
/// Item minification runs after an object has already recorded its mappings. Every replacement is
/// an ASCII identifier and cannot add or remove a line, so rebasing is local to the replacement's
/// generated line. Name-table entries already carry Rust names and do not change.
pub fn apply_renames_mapped(
    program: &str,
    map: &ItemMap,
    renames: &BTreeMap<String, String>,
) -> (String, ItemMap) {
    let (program, replacements) = rewrite(program, renames);
    if replacements.is_empty() || map.segments.is_empty() {
        return (program, map.clone());
    }
    let mut map = map.clone();
    for segment in &mut map.segments {
        segment.col = renamed_column(segment.line, segment.col, &replacements);
    }
    (program, map)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Replacement {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
}

fn rewrite(program: &str, renames: &BTreeMap<String, String>) -> (String, Vec<Replacement>) {
    if renames.is_empty() {
        return (program.to_owned(), Vec::new());
    }
    let mut out = String::with_capacity(program.len());
    let mut output_cursor = 0;
    let mut scan_cursor = 0;
    let mut line = 0;
    let mut col = 0;
    let mut replacements = Vec::new();
    for_each_ident(program, |at, ident| {
        advance_position(&program[scan_cursor..at], &mut line, &mut col);
        let start = col;
        advance_position(ident, &mut line, &mut col);
        scan_cursor = at + ident.len();
        if let Some(short) = renames.get(ident) {
            out.push_str(&program[output_cursor..at]);
            out.push_str(short);
            output_cursor = at + ident.len();
            replacements.push(Replacement {
                line,
                start,
                end: col,
                replacement_len: short.encode_utf16().count() as u32,
            });
        }
    });
    out.push_str(&program[output_cursor..]);
    (out, replacements)
}

fn advance_position(text: &str, line: &mut u32, col: &mut u32) {
    for character in text.chars() {
        if character == '\n' {
            *line += 1;
            *col = 0;
        } else {
            *col += character.len_utf16() as u32;
        }
    }
}

fn renamed_column(line: u32, original: u32, replacements: &[Replacement]) -> u32 {
    let mut delta = 0i64;
    for replacement in replacements
        .iter()
        .filter(|replacement| replacement.line == line)
    {
        let start = i64::from(replacement.start);
        let end = i64::from(replacement.end);
        let replacement_len = i64::from(replacement.replacement_len);
        let original = i64::from(original);
        if original < start {
            break;
        }
        if original >= end {
            delta += replacement_len - (end - start);
            continue;
        }
        let within = (original - start).min(replacement_len);
        return u32::try_from(start + delta + within)
            .expect("a generated column stays nonnegative");
    }
    u32::try_from(i64::from(original) + delta).expect("a generated column stays nonnegative")
}

/// Calls `f` with the byte offset and text of every identifier in *code* position.
///
/// Built on [`jslex::Lexer`], skipping string literals, static template text, comments, regex
/// literals, numeric/BigInt literals, property accesses (`.prop` / `?.prop`), and object keys.
pub fn for_each_ident<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str)) {
    for_each_ident_kind(text, |at, ident, kind| {
        if kind == IdentKind::Code {
            f(at, ident);
        }
    });
}

/// Where an identifier the scanner found sits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IdentKind {
    /// A name that denotes a binding: an item, a local, a parameter.
    Code,
    /// A member name, which is its object's namespace and not the program's: the `x` of `p.x`, and
    /// the key of an object literal entry.
    Property,
}

/// Calls `f` with the byte offset, the text and the [kind](IdentKind) of every identifier.
///
/// An object literal's key is reported as a property, which is what it is. It is recognised by the
/// shape the printer emits — a name directly after `{` or `,` and directly before `:` — and a
/// *label* (`outer: for (;;)`) can wear that shape too when it opens a block. Confusing the two
/// only ever costs a name its rename, never its meaning, so the ambiguity is resolved towards
/// calling it a property.
fn for_each_ident_kind<'a>(text: &'a str, mut f: impl FnMut(usize, &'a str, IdentKind)) {
    let mut prev: Option<jslex::Token> = None;
    let mut tokens = jslex::Lexer::new(text)
        .filter(|tok| !tok.is_trivia())
        .peekable();
    while let Some(tok) = tokens.next() {
        if tok.kind == jslex::TokenKind::Ident {
            let prev_is_punct = prev.is_some_and(|p| p.kind == jslex::TokenKind::Punct);
            let prev_text = prev.map(|p| p.text(text));
            let next = tokens.peek().copied();
            let is_read = prev_is_punct && matches!(prev_text, Some("." | "?."));
            let is_key = prev_is_punct
                && matches!(prev_text, Some("{" | ","))
                && next.is_some_and(|n| {
                    n.kind == jslex::TokenKind::Punct
                        && n.text(text) == ":"
                        && text.as_bytes().get(n.end) != Some(&b':')
                });
            let kind = if is_read || is_key {
                IdentKind::Property
            } else {
                IdentKind::Code
            };
            f(tok.start, tok.text(text), kind);
        }
        prev = Some(tok);
    }
}

#[cfg(test)]
mod tests {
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
            name: rcgjs_object::item::JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            order: None,
            map: rcgjs_object::item::ItemMap::default(),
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
            name: rcgjs_object::item::JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            order: None,
            map: rcgjs_object::item::ItemMap::default(),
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
            name: rcgjs_object::item::JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            order: None,
            map: rcgjs_object::item::ItemMap::default(),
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
            name: rcgjs_object::item::JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            order: None,
            map: rcgjs_object::item::ItemMap::default(),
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
                rcgjs_object::item::MapSegment {
                    line: 0,
                    col: second_start,
                    source: 0,
                    src_line: 1,
                    src_col: 0,
                    name: Some(0),
                },
                rcgjs_object::item::MapSegment {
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
    fn a_raw_statement_stops_the_renaming_of_its_item() {
        let mut decl =
            jsast::function("f$h0", vec!["x".into()], vec![jsast::raw_stmt("return x;")]);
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
        let raw = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Es2018,
            rcgjs_object::opts::StrRepr::Bytes,
        )
        .len() as isize;
        let delta =
            shorten_locals_len_delta(&decl, EcmaTarget::Es2018).expect("no ES2018 logical assign");
        let mut cloned = decl;
        shorten_locals_for_measurement(&mut cloned);
        let exact = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&cloned),
            jsast::Style::Compact,
            EcmaTarget::Es2018,
            rcgjs_object::opts::StrRepr::Bytes,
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
        let raw = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
            rcgjs_object::opts::StrRepr::Bytes,
        )
        .len() as isize;
        let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");
        let mut cloned = decl;
        shorten_locals_for_measurement(&mut cloned);
        let exact = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&cloned),
            jsast::Style::Compact,
            EcmaTarget::Latest,
            rcgjs_object::opts::StrRepr::Bytes,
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
                                jsast::binary(
                                    jsast::BinOp::Add,
                                    jsast::id("mid"),
                                    jsast::id("mid"),
                                ),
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
        let raw_len = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
            rcgjs_object::opts::StrRepr::Bytes,
        )
        .len() as isize;
        let delta = shorten_locals_len_delta(&decl, EcmaTarget::Latest).expect("delta");

        shorten_locals_in(&mut decl);
        let compact = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            jsast::Style::Compact,
            EcmaTarget::Latest,
            rcgjs_object::opts::StrRepr::Bytes,
        );
        // Contiguous uninitialized runs before and after the initializers are sorted (`b,f,h` and
        // `c,d`), while `side1(a)` strictly precedes `side2(...)` in evaluation order, and adjacent
        // uninitialized `Stmt::Let` statements are sorted (`i;let j` -> `let i;let j`).
        assert!(
            compact.contains("let b,e,h,f=side1(a),g=side2(f),c,d;let i;let j;"),
            "unexpected canonical let ordering:\n{compact}"
        );
        assert_eq!(raw_len + delta, compact.len() as isize);
    }
}
