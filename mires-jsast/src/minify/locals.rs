//! Pass 1: codegen-time AST renaming of local variables, parameters, and loop labels.

#[cfg(test)]
use std::collections::BTreeMap;

use mires_object::opts::{EcmaTarget, MinifyMode};

use crate::jsast::{self, AssignTarget, CompoundOp, Expr, Stmt};
use crate::str_table::{ArenaStrMap, StrTable};

use super::alphabet::{LocalNameGen, ShortName};

/// Renames the locals of one declaration and updates its source-map name table accordingly.
/// A no-op unless `minify` is enabled.
pub fn shorten_locals_decl(decl: &mut Stmt, names: &mut [(String, String)], minify: MinifyMode) {
    if !minify.is_enabled() {
        return;
    }
    shorten_locals_core(decl, Some(names));
}

#[cfg(test)]
pub(super) fn rename_source_names(
    names: &mut [(String, String)],
    renames: &BTreeMap<String, String>,
) {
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
    shorten_locals_core(decl, None);
}

/// Computes the exact signed compact-byte length delta that [`shorten_locals_for_measurement`]
/// would apply to `decl`, without cloning or mutating `decl`.
///
/// Returns `None` if `!target.supports_logical_assignment()` (`Es2018` or `Es2020`) and `decl`
/// contains an `&&=`/`||=` compound assignment (which the printer duplicates when lowering
/// `a ||= b` to `a || (a = b)`), signalling the caller to fall back to the exact clone-and-rename
/// path.
pub fn shorten_locals_len_delta(decl: &Stmt, target: EcmaTarget) -> Option<isize> {
    let Some((own, collect)) = Collect::from_decl(decl) else {
        return Some(0);
    };
    if collect.has_raw {
        return Some(0);
    }
    if !target.supports_logical_assignment() && collect.has_es2018_logical_assign {
        return None;
    }
    if collect.declared_var_count == 0 && collect.declared_label_count == 0 {
        return Some(0);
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

/// Renames the locals of one declaration in place and optionally updates its source-map names.
///
/// The declaration's own name is the item's, which only the link step may touch, so it goes into
/// the exclusion set rather than into the pool. Everything a function body declares — parameters,
/// `let`s, `const`s, the parameters of the arrows in it — is one flat pool, which is both simpler
/// than js_of_ocaml's per-scope bitsets and correct: renaming by name is a bijection over the
/// function's identifiers, so whatever shadowing the input had, the output has exactly the same.
fn shorten_locals_core(decl: &mut Stmt, source_names: Option<&mut [(String, String)]>) {
    let (vars, labels, has_uninit_let) = {
        let Some((own, collect)) = Collect::from_decl(decl) else {
            return;
        };
        // Verbatim JavaScript is opaque: it could mention any of these names and the walk would
        // never know. A `js!{}` block is one, so an item holding a block keeps its long local
        // names rather than being miscompiled.
        if collect.has_raw {
            return;
        }
        if collect.declared_var_count == 0 && collect.declared_label_count == 0 {
            return;
        }
        let mut vars = RenameMap::with_capacity(collect.declared_var_count);
        collect.for_each_var_assignment(own, |name, _, short| {
            if name != short.as_str() {
                vars.insert_unique(name, short);
            }
        });
        // Labels are a namespace of their own in JavaScript: `a: for (;;) break a;` is legal
        // beside a variable `a`, so the labels start the alphabet again.
        let mut labels = RenameMap::with_capacity(collect.declared_label_count);
        collect.for_each_label_assignment(|name, _, short| {
            if name != short.as_str() {
                labels.insert_unique(name, short);
            }
        });
        (vars, labels, collect.has_uninit_let)
    };

    if !vars.is_empty() || !labels.is_empty() || has_uninit_let {
        let mut apply = Apply {
            vars: &vars,
            labels: &labels,
            has_uninit_let,
        };
        match decl {
            Stmt::FunctionDecl { params, body, .. } => {
                if !vars.is_empty() {
                    for param in params.iter_mut() {
                        Apply::rename(&vars, param);
                    }
                }
                jsast::VisitMut::visit_stmts_mut(&mut apply, body);
            }
            Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => {
                jsast::VisitMut::visit_expr_mut(&mut apply, init);
            }
            _ => {}
        }
    }

    if let Some(names) = source_names {
        if !vars.is_empty() && !names.is_empty() {
            for (emitted, _) in names {
                if let Some(short) = vars.get(emitted.as_str()) {
                    emitted.clear();
                    emitted.push_str(short.as_str());
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn shorten_locals_in(decl: &mut Stmt) -> BTreeMap<String, String> {
    let renames = {
        let Some((own, collect)) = Collect::from_decl(decl) else {
            return BTreeMap::new();
        };
        if collect.has_raw {
            return BTreeMap::new();
        }
        let mut vars = BTreeMap::new();
        collect.for_each_var_assignment(own, |name, _, short| {
            vars.insert(name.to_owned(), short.as_str().to_owned());
        });
        vars
    };
    shorten_locals_core(decl, None);
    renames
}

pub(super) const FLAG_DECLARED: u8 = 1 << 0;
const FLAG_PARAM: u8 = 1 << 1;
pub(super) const FLAG_CATCH: u8 = 1 << 2;

#[derive(Default)]
pub(super) struct IdentStats {
    pub(super) count: usize,
    pub(super) flags: u8,
}

type IdentTable<'a> = StrTable<'a, IdentStats>;
type RenameMap = ArenaStrMap<ShortName>;

/// Every name a declaration binds, every name it mentions, and how often — borrowed directly from
/// the AST with zero string allocations.
#[derive(Default)]
pub(super) struct Collect<'a> {
    pub(super) idents: IdentTable<'a>,
    /// Indices into `idents.entries()` for parameters in declaration order, function's own first.
    /// Deduplicated: two arrows may spell their parameter the same way.
    params: Vec<u32>,
    labels: IdentTable<'a>,
    declared_var_count: usize,
    declared_label_count: usize,
    has_uninit_let: bool,
    has_raw: bool,
    has_es2018_logical_assign: bool,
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
                    if collect.has_raw {
                        break;
                    }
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

    #[inline]
    fn add_param(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert_with(name, IdentStats::default);
        let stats = &mut self.idents.entry_mut(idx).value;
        if (stats.flags & FLAG_DECLARED) == 0 {
            stats.flags |= FLAG_DECLARED | FLAG_PARAM;
            self.declared_var_count += 1;
            self.params.push(idx as u32);
        }
        stats.count += 1;
    }

    #[inline]
    fn declared(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert_with(name, IdentStats::default);
        let stats = &mut self.idents.entry_mut(idx).value;
        if (stats.flags & FLAG_DECLARED) == 0 {
            stats.flags |= FLAG_DECLARED;
            self.declared_var_count += 1;
        }
        stats.count += 1;
    }

    #[inline]
    pub(super) fn used(&mut self, name: &'a str) {
        let idx = self.idents.get_or_insert_with(name, IdentStats::default);
        self.idents.entry_mut(idx).value.count += 1;
    }

    #[inline]
    fn label_declared(&mut self, name: &'a str) {
        let idx = self.labels.get_or_insert_with(name, IdentStats::default);
        let stats = &mut self.labels.entry_mut(idx).value;
        if (stats.flags & FLAG_DECLARED) == 0 {
            stats.flags |= FLAG_DECLARED;
            self.declared_label_count += 1;
        }
        stats.count += 1;
    }

    #[inline]
    fn label_used(&mut self, name: &'a str) {
        let idx = self.labels.get_or_insert_with(name, IdentStats::default);
        self.labels.entry_mut(idx).value.count += 1;
    }

    #[inline]
    fn catch_binding(&mut self, name: &'a str) {
        // The flat renamer cannot distinguish a catch binding from a free identifier outside
        // that catch. Reserve its spelling throughout the function, including nested catches.
        let idx = self.idents.get_or_insert_with(name, IdentStats::default);
        let stats = &mut self.idents.entry_mut(idx).value;
        stats.flags |= FLAG_CATCH;
        stats.count += 1;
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
        mut f: impl FnMut(&'a str, usize, ShortName),
    ) {
        if self.declared_var_count == 0 {
            return;
        }
        let mut gen = LocalNameGen::from_collect(self, own);
        let entries = self.idents.entries();
        for &idx in &self.params {
            let entry = &entries[idx as usize];
            let short = gen.next_name(Some(self), own);
            if (entry.value.flags & FLAG_CATCH) == 0 {
                f(entry.key, entry.value.count, short);
            }
        }
        let rest_count = self.declared_var_count - self.params.len();
        if rest_count == 0 {
            return;
        }
        let mut rest: Vec<(&'a str, usize, bool)> = Vec::with_capacity(rest_count);
        for entry in entries {
            if (entry.value.flags & (FLAG_DECLARED | FLAG_PARAM)) == FLAG_DECLARED {
                rest.push((
                    entry.key,
                    entry.value.count,
                    (entry.value.flags & FLAG_CATCH) != 0,
                ));
            }
        }
        if rest.len() > 1 {
            rest.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }
        for (name, count, is_catch) in rest {
            let short = gen.next_name(Some(self), own);
            if !is_catch {
                f(name, count, short);
            }
        }
    }

    fn for_each_label_assignment(&self, mut f: impl FnMut(&'a str, usize, ShortName)) {
        if self.declared_label_count == 0 {
            return;
        }
        let mut gen = LocalNameGen::unrestricted();
        let mut rest: Vec<(&'a str, usize)> = Vec::with_capacity(self.declared_label_count);
        for entry in self.labels.entries() {
            if (entry.value.flags & FLAG_DECLARED) != 0 {
                rest.push((entry.key, entry.value.count));
            }
        }
        if rest.len() > 1 {
            rest.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }
        for (name, count) in rest {
            let short = gen.next_name(None, None);
            f(name, count, short);
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        if self.has_raw {
            return;
        }
        match stmt {
            Stmt::Let(name, init) => {
                self.declared(name.as_str());
                if let Some(init) = init {
                    self.visit_expr(init);
                } else {
                    self.has_uninit_let = true;
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    self.declared(name.as_str());
                    if let Some(init) = init {
                        self.visit_expr(init);
                    } else {
                        self.has_uninit_let = true;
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
            AssignTarget::Member { object, .. } => self.visit_expr(object),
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

/// Rank of an ASCII identifier byte in [`super::alphabet::REST`]'s canonical allocator order
/// (`a..z`, `A..Z`, `0..9`, `_`, `$`), with a deterministic fallback for any other byte.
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

/// Orders identifiers in the exact canonical order handed out by
/// [`super::alphabet::nth_name_into`] (`a, b, ..., z, A, ..., Z, _, aa, ab, ...`) so
/// uninitialized `let` runs share identical prefixes across functions for downstream compression.
pub(super) fn cmp_canonical_ident(a: &str, b: &str) -> std::cmp::Ordering {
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
    vars: &'a RenameMap,
    labels: &'a RenameMap,
    has_uninit_let: bool,
}

impl Apply<'_> {
    #[inline]
    fn rename(map: &RenameMap, name: &mut String) {
        if let Some(short) = map.get(name.as_str()) {
            name.clear();
            name.push_str(short.as_str());
        }
    }
}

impl jsast::VisitMut for Apply<'_> {
    fn visit_stmts_mut(&mut self, stmts: &mut [Stmt]) {
        for stmt in stmts.iter_mut() {
            self.visit_stmt_mut(stmt);
        }
        if self.has_uninit_let {
            sort_adjacent_uninit_let_stmts(stmts);
        }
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
                if self.has_uninit_let {
                    sort_uninit_lets(decls);
                }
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
