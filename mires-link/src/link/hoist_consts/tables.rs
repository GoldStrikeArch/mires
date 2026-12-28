//! Read-only scalar lookup table, nested scalar array, and constant slice hoisting,
//! TypedArray wrapping, compact constant-table encoding (`hex_u8`, `hex_u8_tuples`,
//! `hex_u64`, `av46_pairs`), and immutable small slice-backing pooling when `opts.is_optimized()`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use mires_runtime::rt_helper::ShimHelper;

use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::Body;
use crate::jsast::{
    self, walk_expr, walk_stmt, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use crate::opts::{EcmaTarget, Opts};

use super::exclusions::ProgramExclusions;
use super::{
    build_synthesized_link_item_for, par_chunks, par_for_each_indexed_mut, BindingScanHints,
    HoistProgramState, HoistRow, HoistSkippedSummary, LocalBindingState,
};

/// Immutable module-level `ItemKind::Const` environment for a single function body, tracking
/// names shadowed by local bindings inside the function so shadowed locals are never treated as
/// module-level constants.
#[derive(Clone, Copy)]
pub(super) struct ConstEnv<'a> {
    pub(super) const_items: &'a BTreeSet<String>,
    pub(super) shadowed: &'a BTreeSet<String>,
}

impl ConstEnv<'_> {
    pub(super) fn is_const(&self, name: &str) -> bool {
        self.const_items.contains(name) && !self.shadowed.contains(name)
    }
}

/// Element-shape classification of a candidate hoisted read-only constant initializer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConstElemKind {
    /// Initializer is not a pure constant scalar or aggregate literal.
    NotConst,
    /// All elements are flat pure scalars (no nested objects/arrays).
    FlatScalar,
    /// Elements are pure constant aggregates (nested tuples/arrays/objects up to depth 3).
    NestedAggregate,
}

impl ConstElemKind {
    const fn is_const(self) -> bool {
        !matches!(self, Self::NotConst)
    }

    const fn has_nested_aggregates(self) -> bool {
        matches!(self, Self::NestedAggregate)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ReadOnlyKind {
    ScalarTable { min_len: usize },
    NestedArray,
    ConstSlice,
}

impl ReadOnlyKind {
    /// Classifies `rhs` as a valid constant initializer for this kind.
    fn match_init(self, rhs: &Expr, allow_bigint: bool, const_env: &ConstEnv<'_>) -> ConstElemKind {
        match self {
            Self::ScalarTable { min_len } => {
                if is_scalar_array_lit(rhs, min_len, allow_bigint) {
                    ConstElemKind::FlatScalar
                } else {
                    ConstElemKind::NotConst
                }
            }
            Self::NestedArray => {
                if is_nested_const_array_lit(rhs, 8, allow_bigint, const_env) {
                    ConstElemKind::NestedAggregate
                } else {
                    ConstElemKind::NotConst
                }
            }
            Self::ConstSlice => is_pure_const_slice_lit(rhs, allow_bigint, const_env),
        }
    }
}

pub(super) fn is_pure_scalar_lit(expr: &Expr, allow_bigint: bool) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Undefined | Expr::Null => true,
        Expr::BigInt(_) => allow_bigint,
        Expr::Unary(op, inner) => {
            matches!(op, UnOp::Neg | UnOp::Pos | UnOp::Not | UnOp::BitNot)
                && is_pure_scalar_lit(inner, allow_bigint)
        }
        _ => false,
    }
}

pub(super) fn is_scalar_array_lit(expr: &Expr, min_len: usize, allow_bigint: bool) -> bool {
    let Expr::Array(elems) = expr else {
        return false;
    };
    elems.len() >= min_len
        && elems.iter().all(|elem| {
            elem.as_value()
                .is_some_and(|e| is_pure_scalar_lit(e, allow_bigint))
        })
}

fn is_pure_const_elem(
    expr: &Expr,
    allow_bigint: bool,
    const_env: &ConstEnv<'_>,
    depth: u8,
) -> bool {
    if is_pure_scalar_lit(expr, allow_bigint) {
        return true;
    }
    if let Expr::Ident(name) = expr {
        return const_env.is_const(name);
    }
    if depth >= 3 {
        return false;
    }
    match expr {
        Expr::Array(elems) => {
            !elems.is_empty()
                && elems.len() <= 16
                && elems.iter().all(|elem| {
                    elem.as_value()
                        .is_some_and(|e| is_pure_const_elem(e, allow_bigint, const_env, depth + 1))
                })
        }
        Expr::Object(entries) => {
            !entries.is_empty()
                && entries.len() <= 16
                && entries
                    .iter()
                    .all(|(_, v)| is_pure_const_elem(v, allow_bigint, const_env, depth + 1))
        }
        _ => false,
    }
}

fn is_pure_const_aggregate(expr: &Expr, allow_bigint: bool, const_env: &ConstEnv<'_>) -> bool {
    matches!(expr, Expr::Array(_) | Expr::Object(_))
        && is_pure_const_elem(expr, allow_bigint, const_env, 0)
}

fn is_nested_const_array_lit(
    expr: &Expr,
    min_len: usize,
    allow_bigint: bool,
    const_env: &ConstEnv<'_>,
) -> bool {
    let Expr::Array(elems) = expr else {
        return false;
    };
    elems.len() >= min_len
        && elems.iter().all(|elem| {
            elem.as_value()
                .is_some_and(|e| is_pure_const_aggregate(e, allow_bigint, const_env))
        })
}

/// Matches a constant slice literal `{ buf: [...], off: 0, len: N }` (`N >= 4`) whose backing
/// array holds either pure scalars or pure constant tuples/objects up to depth 3 (e.g. Keccak's
/// `IOTA` or tables referencing immutable `ItemKind::Const` items).
fn is_pure_const_slice_lit(
    expr: &Expr,
    allow_bigint: bool,
    const_env: &ConstEnv<'_>,
) -> ConstElemKind {
    let Expr::Object(entries) = expr else {
        return ConstElemKind::NotConst;
    };
    if entries.len() != 3 {
        return ConstElemKind::NotConst;
    }
    let ((k0, buf), (k1, off), (k2, len)) = (&entries[0], &entries[1], &entries[2]);
    if k0 != mires_jsast::ptr::BUF || k1 != mires_jsast::ptr::OFF || k2 != mires_jsast::ptr::LEN {
        return ConstElemKind::NotConst;
    }
    if !matches!(off, Expr::Num(_)) || !matches!(len, Expr::Num(_)) {
        return ConstElemKind::NotConst;
    }
    let Expr::Array(elems) = buf else {
        return ConstElemKind::NotConst;
    };
    if elems.len() < 4 {
        return ConstElemKind::NotConst;
    }
    if elems.iter().all(|elem| {
        elem.as_value()
            .is_some_and(|e| is_pure_scalar_lit(e, allow_bigint))
    }) {
        ConstElemKind::FlatScalar
    } else if elems.iter().all(|elem| {
        elem.as_value()
            .is_some_and(|e| is_pure_const_aggregate(e, allow_bigint, const_env))
    }) {
        ConstElemKind::NestedAggregate
    } else {
        ConstElemKind::NotConst
    }
}

fn visit_bound_idents<F: FnMut(&str)>(stmts: &[Stmt], visit_arrows: bool, on_name: &mut F) {
    struct V<'a, F> {
        visit_arrows: bool,
        on_name: &'a mut F,
    }
    impl<F: FnMut(&str)> Visit for V<'_, F> {
        fn visit_stmt(&mut self, s: &Stmt) {
            match s {
                Stmt::Let(n, _) | Stmt::Const(n, _) => (self.on_name)(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        (self.on_name)(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => (self.on_name)(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    (self.on_name)(name);
                    for p in params {
                        (self.on_name)(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, s);
        }

        fn visit_expr(&mut self, e: &Expr) {
            if !self.visit_arrows {
                return;
            }
            if let Expr::Arrow(params, _) = e {
                for p in params {
                    (self.on_name)(p);
                }
            }
            walk_expr(self, e);
        }
    }
    V {
        visit_arrows,
        on_name,
    }
    .visit_stmts(stmts);
}

/// Whether any declaration inside `stmts` binds an identifier listed in `targets`.
pub(super) fn stmts_bind_any(stmts: &[Stmt], targets: &[&str]) -> bool {
    let mut found = false;
    visit_bound_idents(stmts, false, &mut |name| {
        if !found && targets.contains(&name) {
            found = true;
        }
    });
    found
}

/// Whether `stmt` (or any nested statement inside it) binds an identifier listed in `targets`.
pub(super) fn decl_binds_any(stmt: &Stmt, targets: &[&str]) -> bool {
    stmts_bind_any(std::slice::from_ref(stmt), targets)
}

/// Collects every identifier lexically bound anywhere inside a function (`fn_name`, parameters,
/// `let`/`const` declarations, `catch` bindings, nested function names/params, and arrow params)
/// so module-level `ItemKind::Const` items shadowed by local bindings are never treated as
/// constant globals.
pub(super) fn collect_bound_idents(
    fn_name: &str,
    params: &[String],
    body: &[Stmt],
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    out.insert(fn_name.to_owned());
    for p in params {
        out.insert(p.clone());
    }
    visit_bound_idents(body, true, &mut |name| {
        out.insert(name.to_owned());
    });
    out
}

/// Collects the subset of `targets` that are lexically bound anywhere inside `stmt` (including
/// function/arrow parameters, `let`/`const`, `catch` bindings, and nested functions).
///
/// Allocates nothing when no bound identifier hits `targets`.
pub(super) fn collect_bound_idents_in_set(
    stmt: &Stmt,
    targets: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if targets.is_empty() {
        return out;
    }
    visit_bound_idents(std::slice::from_ref(stmt), true, &mut |name| {
        if targets.contains(name) {
            out.insert(name.to_owned());
        }
    });
    out
}

fn is_potential_table_rhs(rhs: &Expr) -> bool {
    match rhs {
        Expr::Array(elems) => elems.len() >= 2,
        Expr::Object(entries) => {
            entries.len() == 3
                && entries[0].0 == mires_jsast::ptr::BUF
                && entries[1].0 == mires_jsast::ptr::OFF
                && entries[2].0 == mires_jsast::ptr::LEN
        }
        _ => false,
    }
}

/// Single-pass pre-filter collecting every identifier assigned or initialized to a candidate
/// table/slice literal (`[a, b, ...]` or `{ $b, $o, $l }`) anywhere in `body`.
///
/// Exact superset of all locals that [`find_read_only_local_init`] can possibly accept, reducing
/// per-function local-table discovery from `O(3 * locals * stmts)` to `O(stmts)` on functions
/// without table initializers.
pub(super) fn collect_potential_table_locals(body: &[Stmt]) -> BTreeSet<String> {
    struct V {
        out: BTreeSet<String>,
    }
    impl Visit for V {
        fn visit_stmt(&mut self, s: &Stmt) {
            match s {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                    if is_potential_table_rhs(rhs) {
                        self.out.insert(n.clone());
                    }
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(AssignTarget::Ident(n), rhs) = item {
                            if is_potential_table_rhs(rhs) {
                                self.out.insert(n.clone());
                            }
                        }
                    }
                }
                Stmt::Let(n, Some(rhs)) => {
                    if is_potential_table_rhs(rhs) {
                        self.out.insert(n.clone());
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            if is_potential_table_rhs(rhs) {
                                self.out.insert(n.clone());
                            }
                        }
                    }
                }
                _ => walk_stmt(self, s),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut v = V {
        out: BTreeSet::new(),
    };
    v.visit_stmts(body);
    v.out
}

/// Collects `let` bindings declared in `stmts` (recursing through nested control-flow statements
/// such as loops and conditionals, without entering nested functions or arrows).
pub(super) fn collect_declared_locals(
    stmts: &[Stmt],
    params: &BTreeSet<String>,
    out: &mut Vec<String>,
) {
    struct V<'a> {
        params: &'a BTreeSet<String>,
        out: &'a mut Vec<String>,
    }
    impl Visit for V<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) => {
                    if !self.params.contains(n) {
                        self.out.push(n.clone());
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        if !self.params.contains(n) {
                            self.out.push(n.clone());
                        }
                    }
                }
                Stmt::FunctionDecl { .. } => {}
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    V { params, out }.visit_stmts(stmts);
}

fn is_rt_helper_callee(
    expr: &Expr,
    shadowed: &BTreeSet<String>,
    method: &str,
    alias: &str,
) -> bool {
    match expr {
        Expr::Member(ns, m) => {
            matches!(ns.as_ref(), Expr::Ident(id) if id == "__rt" && !shadowed.contains(id))
                && m == method
        }
        Expr::Ident(id) => id == alias && !shadowed.contains(id),
        _ => false,
    }
}

fn is_derived_slice_expr(
    expr: &Expr,
    local: &str,
    kind: ReadOnlyKind,
    slice_aliases: &BTreeSet<String>,
) -> bool {
    match expr {
        Expr::Ident(name) => slice_aliases.contains(name),
        Expr::Object(entries) if entries.len() == 2 || entries.len() == 3 => {
            let mut buf_count = 0usize;
            for (k, v) in entries {
                if k == mires_jsast::ptr::BUF {
                    buf_count += 1;
                    let ok = matches!(
                        v,
                        Expr::Member(base, prop)
                            if prop == mires_jsast::ptr::BUF
                                && matches!(base.as_ref(), Expr::Ident(n) if slice_aliases.contains(n))
                    ) || (matches!(kind, ReadOnlyKind::NestedArray)
                        && matches!(v, Expr::Ident(n) if n == local));
                    if !ok {
                        return false;
                    }
                } else if !matches!(k.as_str(), mires_jsast::ptr::OFF | mires_jsast::ptr::LEN) {
                    return false;
                }
            }
            buf_count == 1
        }
        _ => false,
    }
}

/// If `expr` is a direct element read of the underlying buffer (`local[idx]` for
/// `ScalarTable`/`NestedArray`, or `<slice_alias>.buf[idx]` for `ConstSlice`/`NestedArray`),
/// returns `idx`.
fn elem_read_index<'a>(
    kind: ReadOnlyKind,
    expr: &'a Expr,
    local: &str,
    slice_aliases: &BTreeSet<String>,
) -> Option<&'a Expr> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    let matches_slice_buf = matches!(
        obj.as_ref(),
        Expr::Member(base, prop)
            if prop == mires_jsast::ptr::BUF
                && matches!(base.as_ref(), Expr::Ident(n) if slice_aliases.contains(n))
    );
    let matches_base = match kind {
        ReadOnlyKind::ScalarTable { .. } => matches!(obj.as_ref(), Expr::Ident(o) if o == local),
        ReadOnlyKind::NestedArray => {
            matches!(obj.as_ref(), Expr::Ident(o) if o == local) || matches_slice_buf
        }
        ReadOnlyKind::ConstSlice => matches_slice_buf,
    };
    matches_base.then_some(idx.as_ref())
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ProjStep {
    Index(Option<usize>),
    NonIntIndex,
    Prop(String),
}

fn index_step(idx: &Expr) -> ProjStep {
    if let Some(v) = exact_int_lit(idx) {
        if let Ok(u) = usize::try_from(v) {
            return ProjStep::Index(Some(u));
        }
    }
    if matches!(idx, Expr::Str(_)) {
        return ProjStep::NonIntIndex;
    }
    ProjStep::Index(None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PathKind {
    /// Every reachable value is an immutable leaf (pure scalar literal, module `ItemKind::Const`
    /// ident, array `.length`, or out-of-bounds `undefined`).
    Leaf,
    /// Reached an immutable leaf BEFORE consuming all projection steps (e.g. `t[i][1].length`
    /// or `m.$b[j]` where `m.$b` is a module `const`). Valid in non-LHS position by descending
    /// into the prefix; rejected on LHS.
    PastLeaf,
    /// At least one reachable value is a freshly-allocated `Expr::Array` or `Expr::Object`
    /// literal inside the hoisted table (and none is `Invalid` or `PastLeaf`).
    Container,
    /// Accesses a non-own/unsupported property (e.g. `.push` on array, missing object key,
    /// string index on array, dynamic index on object).
    Invalid,
}

impl PathKind {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Invalid, _)
            | (_, Self::Invalid)
            | (Self::Container, Self::PastLeaf)
            | (Self::PastLeaf, Self::Container) => Self::Invalid,
            (Self::Container, _) | (_, Self::Container) => Self::Container,
            (Self::PastLeaf, _) | (_, Self::PastLeaf) => Self::PastLeaf,
            (Self::Leaf, Self::Leaf) => Self::Leaf,
        }
    }
}

fn table_elements(kind: ReadOnlyKind, init_expr: &Expr) -> Option<&[ArgOrElem]> {
    match kind {
        ReadOnlyKind::ScalarTable { .. } | ReadOnlyKind::NestedArray => match init_expr {
            Expr::Array(elems) => Some(elems.as_slice()),
            _ => None,
        },
        ReadOnlyKind::ConstSlice => match init_expr {
            Expr::Object(entries) => entries.iter().find_map(|(k, v)| {
                if k == mires_jsast::ptr::BUF {
                    match v {
                        Expr::Array(elems) => Some(elems.as_slice()),
                        _ => None,
                    }
                } else {
                    None
                }
            }),
            _ => None,
        },
    }
}

fn is_leaf_value(node: &Expr, allow_bigint: bool, const_env: &ConstEnv<'_>) -> bool {
    is_pure_scalar_lit(node, allow_bigint)
        || matches!(node, Expr::Ident(name) if const_env.is_const(name))
}

fn classify_node(
    node: &Expr,
    steps: &[ProjStep],
    allow_bigint: bool,
    const_env: &ConstEnv<'_>,
) -> PathKind {
    if steps.is_empty() {
        if is_leaf_value(node, allow_bigint, const_env) {
            return PathKind::Leaf;
        }
        return if matches!(node, Expr::Array(_) | Expr::Object(_)) {
            PathKind::Container
        } else {
            PathKind::Invalid
        };
    }
    if is_leaf_value(node, allow_bigint, const_env) {
        return PathKind::PastLeaf;
    }
    let (first, rest) = (&steps[0], &steps[1..]);
    match (node, first) {
        (Expr::Array(children), ProjStep::Index(Some(k))) => match children.get(*k) {
            Some(ArgOrElem::Value(child)) => classify_node(child, rest, allow_bigint, const_env),
            Some(ArgOrElem::Spread(_)) => PathKind::Invalid,
            None => {
                if rest.is_empty() {
                    PathKind::Leaf
                } else {
                    PathKind::PastLeaf
                }
            }
        },
        (Expr::Array(children), ProjStep::Index(None)) => {
            let mut acc: Option<PathKind> = None;
            for child in children {
                let Some(child) = child.as_value() else {
                    return PathKind::Invalid;
                };
                let k = classify_node(child, rest, allow_bigint, const_env);
                let combined = match acc {
                    None => k,
                    Some(prev) => prev.combine(k),
                };
                if combined == PathKind::Invalid {
                    return PathKind::Invalid;
                }
                acc = Some(combined);
            }
            acc.unwrap_or(PathKind::Leaf)
        }
        (Expr::Array(_), ProjStep::Prop(prop)) if prop == "length" => {
            if rest.is_empty() {
                PathKind::Leaf
            } else {
                PathKind::PastLeaf
            }
        }
        (Expr::Object(entries), ProjStep::Prop(prop)) => {
            match entries.iter().rev().find(|(k, _)| k.as_str() == prop) {
                Some((_, val)) => classify_node(val, rest, allow_bigint, const_env),
                None => PathKind::Invalid,
            }
        }
        _ => PathKind::Invalid,
    }
}

type ContainerAliases = BTreeMap<String, BTreeSet<Vec<ProjStep>>>;

enum ProjRoot<'a> {
    TableElem,
    ContainerAlias(&'a str),
}

struct ProjChain<'a> {
    root: ProjRoot<'a>,
    steps: Vec<ProjStep>,
    idx_exprs: Vec<&'a Expr>,
}

fn extract_proj_chain<'a>(
    kind: ReadOnlyKind,
    expr: &'a Expr,
    local: &str,
    slice_aliases: &BTreeSet<String>,
    container_aliases: &ContainerAliases,
) -> Option<ProjChain<'a>> {
    let mut steps = Vec::new();
    let mut idx_exprs = Vec::new();
    let mut cur = expr;
    loop {
        if let Some(outer_idx) = elem_read_index(kind, cur, local, slice_aliases) {
            steps.reverse();
            idx_exprs.push(outer_idx);
            return Some(ProjChain {
                root: ProjRoot::TableElem,
                steps,
                idx_exprs,
            });
        }
        if let Expr::Ident(name) = cur {
            if container_aliases.contains_key(name) {
                steps.reverse();
                return Some(ProjChain {
                    root: ProjRoot::ContainerAlias(name.as_str()),
                    steps,
                    idx_exprs,
                });
            }
            return None;
        }
        match cur {
            Expr::Member(obj, prop) => {
                steps.push(ProjStep::Prop(prop.clone()));
                cur = obj;
            }
            Expr::Index(obj, idx) => {
                steps.push(index_step(idx));
                idx_exprs.push(idx.as_ref());
                cur = obj;
            }
            _ => return None,
        }
    }
}

struct PathClassifier<'a> {
    elems: &'a [ArgOrElem],
    allow_bigint: bool,
    const_env: ConstEnv<'a>,
    cache: BTreeMap<Vec<ProjStep>, PathKind>,
}

impl<'a> PathClassifier<'a> {
    fn new(elems: &'a [ArgOrElem], allow_bigint: bool, const_env: ConstEnv<'a>) -> Self {
        Self {
            elems,
            allow_bigint,
            const_env,
            cache: BTreeMap::new(),
        }
    }

    fn classify_steps(&mut self, steps: &[ProjStep]) -> PathKind {
        if let Some(&cached) = self.cache.get(steps) {
            return cached;
        }
        let mut acc: Option<PathKind> = None;
        for elem in self.elems {
            let Some(elem) = elem.as_value() else {
                self.cache.insert(steps.to_vec(), PathKind::Invalid);
                return PathKind::Invalid;
            };
            let k = classify_node(elem, steps, self.allow_bigint, &self.const_env);
            let combined = match acc {
                None => k,
                Some(prev) => prev.combine(k),
            };
            if combined == PathKind::Invalid {
                self.cache.insert(steps.to_vec(), PathKind::Invalid);
                return PathKind::Invalid;
            }
            acc = Some(combined);
        }
        let result = acc.unwrap_or(PathKind::Leaf);
        self.cache.insert(steps.to_vec(), result);
        result
    }

    fn classify_chain(
        &mut self,
        chain: &ProjChain<'_>,
        container_aliases: &ContainerAliases,
    ) -> PathKind {
        match chain.root {
            ProjRoot::TableElem => self.classify_steps(&chain.steps),
            ProjRoot::ContainerAlias(alias) => {
                let Some(base_paths) = container_aliases.get(alias) else {
                    return PathKind::Invalid;
                };
                let mut acc: Option<PathKind> = None;
                for base in base_paths {
                    let mut full = Vec::with_capacity(base.len() + chain.steps.len());
                    full.extend(base.iter().cloned());
                    full.extend(chain.steps.iter().cloned());
                    let k = self.classify_steps(&full);
                    let combined = match acc {
                        None => k,
                        Some(prev) => prev.combine(k),
                    };
                    if combined == PathKind::Invalid {
                        return PathKind::Invalid;
                    }
                    acc = Some(combined);
                }
                acc.unwrap_or(PathKind::Invalid)
            }
        }
    }
}

/// Pass A: Finds the single declaration and constant initializer of `local` for `kind`,
/// rejecting duplicate declarations, conflicting/non-literal assignments, shadowing, or raw JS.
struct LocalInitScan<'a> {
    local: &'a str,
    kind: ReadOnlyKind,
    allow_bigint: bool,
    const_env: &'a ConstEnv<'a>,
    state: Option<LocalBindingState<(Expr, ConstElemKind)>>,
}

impl LocalInitScan<'_> {
    fn is_disqualified(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(LocalBindingState::is_disqualified)
    }

    fn disqualify(&mut self) {
        self.state = Some(LocalBindingState::Disqualified);
    }

    fn check_init_rhs(&mut self, rhs: &Expr) {
        let elem_kind = self.kind.match_init(rhs, self.allow_bigint, self.const_env);
        if !elem_kind.is_const() {
            self.disqualify();
            return;
        }
        match &mut self.state {
            Some(state) => state.bind_consistent((rhs.clone(), elem_kind)),
            None => self.disqualify(),
        }
    }

    fn record_decl(&mut self, init: &Option<Expr>) {
        if self.state.is_some() {
            self.disqualify();
            return;
        }
        self.state = Some(LocalBindingState::Declared);
        if let Some(rhs) = init {
            self.check_init_rhs(rhs);
        }
    }
}

impl Visit for LocalInitScan<'_> {
    fn visit_stmt(&mut self, s: &Stmt) {
        if self.is_disqualified() {
            return;
        }
        match s {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) if n == self.local => {
                self.check_init_rhs(rhs);
            }
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(AssignTarget::Ident(n), rhs) = item {
                        if n == self.local {
                            self.check_init_rhs(rhs);
                            continue;
                        }
                    }
                    self.visit_expr(item);
                }
            }
            Stmt::Let(n, init) if n == self.local => self.record_decl(init),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if n == self.local {
                        self.record_decl(init);
                    } else if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
            }
            Stmt::Const(n, _) if n == self.local => self.disqualify(),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if binding == self.local {
                    self.disqualify();
                    return;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::FunctionDecl { name, params, body } => {
                if name == self.local || params.iter().any(|p| p == self.local) {
                    self.disqualify();
                    return;
                }
                self.visit_stmts(body);
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&mut self, e: &Expr) {
        if self.is_disqualified() {
            return;
        }
        if let Expr::Arrow(params, _) = e {
            if params.iter().any(|p| p == self.local) {
                self.disqualify();
                return;
            }
        }
        walk_expr(self, e);
    }
}

/// Pass B: Collects derived slice aliases (for `ConstSlice`/`NestedArray`) and nested container
/// aliases (at any depth up to 3 inside `NestedArray` or nested `ConstSlice`).
fn collect_read_only_aliases(
    body: &[Stmt],
    local: &str,
    kind: ReadOnlyKind,
    elem_kind: ConstElemKind,
    classifier: &mut PathClassifier<'_>,
) -> (BTreeSet<String>, ContainerAliases) {
    if matches!(kind, ReadOnlyKind::ScalarTable { .. }) {
        return (BTreeSet::new(), BTreeMap::new());
    }

    struct AliasPass<'a, 'c> {
        kind: ReadOnlyKind,
        local: &'a str,
        slice_aliases: &'a mut BTreeSet<String>,
        container_aliases: &'a mut ContainerAliases,
        elem_kind: ConstElemKind,
        classifier: &'a mut PathClassifier<'c>,
        changed: bool,
    }
    impl AliasPass<'_, '_> {
        fn record(&mut self, dst: &str, rhs: &Expr) {
            if dst == self.local {
                return;
            }
            if !self.container_aliases.contains_key(dst)
                && is_derived_slice_expr(rhs, self.local, self.kind, self.slice_aliases)
            {
                self.changed |= self.slice_aliases.insert(dst.to_owned());
                return;
            }
            if !self.elem_kind.has_nested_aggregates() || self.slice_aliases.contains(dst) {
                return;
            }
            let Some(chain) = extract_proj_chain(
                self.kind,
                rhs,
                self.local,
                self.slice_aliases,
                self.container_aliases,
            ) else {
                return;
            };
            if self
                .classifier
                .classify_chain(&chain, self.container_aliases)
                != PathKind::Container
            {
                return;
            }
            let new_paths: Vec<Vec<ProjStep>> = match chain.root {
                ProjRoot::TableElem => {
                    if chain.steps.len() <= 3 {
                        vec![chain.steps]
                    } else {
                        Vec::new()
                    }
                }
                ProjRoot::ContainerAlias(src) => self
                    .container_aliases
                    .get(src)
                    .into_iter()
                    .flatten()
                    .filter_map(|base| {
                        let len = base.len() + chain.steps.len();
                        if len <= 3 {
                            let mut full = Vec::with_capacity(len);
                            full.extend(base.iter().cloned());
                            full.extend(chain.steps.iter().cloned());
                            Some(full)
                        } else {
                            None
                        }
                    })
                    .collect(),
            };
            if !new_paths.is_empty() {
                let entry = self.container_aliases.entry(dst.to_owned()).or_default();
                for path in new_paths {
                    self.changed |= entry.insert(path);
                }
            }
        }
    }
    impl Visit for AliasPass<'_, '_> {
        fn visit_stmt(&mut self, s: &Stmt) {
            match s {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                    self.record(dst, rhs);
                }
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    for item in items {
                        if let Expr::Assign(AssignTarget::Ident(dst), rhs) = item {
                            self.record(dst, rhs);
                        }
                    }
                }
                Stmt::Let(dst, Some(rhs)) => self.record(dst, rhs),
                Stmt::Lets(decls) => {
                    for (dst, init) in decls {
                        if let Some(rhs) = init {
                            self.record(dst, rhs);
                        }
                    }
                }
                Stmt::FunctionDecl { .. } => {}
                _ => walk_stmt(self, s),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }

    let mut slice_aliases = match kind {
        ReadOnlyKind::ConstSlice => BTreeSet::from([local.to_owned()]),
        _ => BTreeSet::new(),
    };
    let mut container_aliases = BTreeMap::new();
    loop {
        let mut pass = AliasPass {
            kind,
            local,
            slice_aliases: &mut slice_aliases,
            container_aliases: &mut container_aliases,
            elem_kind,
            classifier,
            changed: false,
        };
        pass.visit_stmts(body);
        if !pass.changed {
            break;
        }
    }
    (slice_aliases, container_aliases)
}

/// Pass C: Verifies that every use of `local` and its aliases across `body` is strictly read-only.
struct ReadOnlyUseVerifier<'a, 'c> {
    kind: ReadOnlyKind,
    local: &'a str,
    slice_aliases: &'a BTreeSet<String>,
    container_aliases: &'a ContainerAliases,
    classifier: &'a mut PathClassifier<'c>,
    reads: usize,
    bad: bool,
}

impl ReadOnlyUseVerifier<'_, '_> {
    fn is_tracked(&self, name: &str) -> bool {
        name == self.local
            || self.slice_aliases.contains(name)
            || self.container_aliases.contains_key(name)
    }

    fn is_tracked_container_expr(&mut self, expr: &Expr) -> bool {
        if let Expr::Ident(name) = expr {
            return self.is_tracked(name);
        }
        if let Some(chain) = extract_proj_chain(
            self.kind,
            expr,
            self.local,
            self.slice_aliases,
            self.container_aliases,
        ) {
            return matches!(
                self.classifier
                    .classify_chain(&chain, self.container_aliases),
                PathKind::Container | PathKind::Invalid
            );
        }
        false
    }

    fn check_derived_slice(&mut self, expr: &Expr) {
        if let Expr::Object(entries) = expr {
            for (k, v) in entries {
                if k == mires_jsast::ptr::BUF {
                    self.reads += 1;
                } else {
                    self.visit_expr(v);
                }
            }
        } else {
            self.reads += 1;
        }
    }

    fn check_readonly_ptr_arg(&mut self, arg: &Expr) {
        if let Expr::Ident(name) = arg {
            if self.slice_aliases.contains(name) || self.container_aliases.contains_key(name) {
                self.reads += 1;
                return;
            }
        }
        if let Some(chain) = extract_proj_chain(
            self.kind,
            arg,
            self.local,
            self.slice_aliases,
            self.container_aliases,
        ) {
            if matches!(
                self.classifier
                    .classify_chain(&chain, self.container_aliases),
                PathKind::Container | PathKind::Leaf
            ) {
                self.reads += 1;
                for idx in chain.idx_exprs {
                    self.visit_expr(idx);
                }
                return;
            }
        }
        self.visit_expr(arg);
    }

    /// Handles binding/assignment to `local`, a slice alias, or a container alias.
    /// Returns `true` if `dst` was one of them.
    fn check_alias_write(&mut self, dst: &str, rhs: &Expr) -> bool {
        if dst == self.local {
            return true;
        }
        if matches!(
            self.kind,
            ReadOnlyKind::ConstSlice | ReadOnlyKind::NestedArray
        ) && self.slice_aliases.contains(dst)
        {
            if is_derived_slice_expr(rhs, self.local, self.kind, self.slice_aliases) {
                self.check_derived_slice(rhs);
            } else {
                self.bad = true;
            }
            return true;
        }
        if self.container_aliases.contains_key(dst) {
            if let Some(chain) = extract_proj_chain(
                self.kind,
                rhs,
                self.local,
                self.slice_aliases,
                self.container_aliases,
            ) {
                if self
                    .classifier
                    .classify_chain(&chain, self.container_aliases)
                    == PathKind::Container
                {
                    self.reads += 1;
                    for idx in chain.idx_exprs {
                        self.visit_expr(idx);
                    }
                    return true;
                }
            }
            self.bad = true;
            return true;
        }
        false
    }

    fn check_assign(&mut self, lhs: &AssignTarget, rhs: &Expr) {
        if let AssignTarget::Ident(dst) = lhs {
            if self.check_alias_write(dst, rhs) {
                return;
            }
        }
        self.visit_assign_target(lhs);
        self.visit_expr(rhs);
    }

    /// Handles a projection chain rooted at `local` or an alias. Returns `true` if the expression
    /// was fully handled (either accepted as a leaf read or rejected as invalid/mutated).
    fn check_proj_chain(&mut self, e: &Expr) -> bool {
        let Some(chain) = extract_proj_chain(
            self.kind,
            e,
            self.local,
            self.slice_aliases,
            self.container_aliases,
        ) else {
            return false;
        };
        match self
            .classifier
            .classify_chain(&chain, self.container_aliases)
        {
            PathKind::Leaf => {
                self.reads += 1;
                for idx_expr in chain.idx_exprs {
                    self.visit_expr(idx_expr);
                }
                true
            }
            PathKind::PastLeaf => false,
            PathKind::Container | PathKind::Invalid => {
                self.bad = true;
                true
            }
        }
    }

    fn is_mutated_table_base(&self, obj: &Expr) -> bool {
        if matches!(obj, Expr::Ident(n) if self.is_tracked(n)) {
            return true;
        }
        if matches!(
            obj,
            Expr::Member(base, prop)
                if prop == mires_jsast::ptr::BUF
                    && matches!(base.as_ref(), Expr::Ident(n) if self.slice_aliases.contains(n))
        ) {
            return true;
        }
        extract_proj_chain(
            self.kind,
            obj,
            self.local,
            self.slice_aliases,
            self.container_aliases,
        )
        .is_some()
    }
}

impl Visit for ReadOnlyUseVerifier<'_, '_> {
    fn visit_stmt(&mut self, s: &Stmt) {
        if self.bad {
            return;
        }
        match s {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => self.check_assign(lhs, rhs),
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(lhs, rhs) = item {
                        self.check_assign(lhs, rhs);
                    } else {
                        self.visit_expr(item);
                    }
                    if self.bad {
                        return;
                    }
                }
            }
            Stmt::Let(n, Some(rhs)) => {
                if !self.check_alias_write(n, rhs) {
                    self.visit_expr(rhs);
                }
            }
            Stmt::Let(_, None) => {}
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        if !self.check_alias_write(n, rhs) {
                            self.visit_expr(rhs);
                        }
                        if self.bad {
                            return;
                        }
                    }
                }
            }
            Stmt::Const(n, e) => {
                if self.is_tracked(n) {
                    self.bad = true;
                    return;
                }
                self.visit_expr(e);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.is_tracked(binding) {
                    self.bad = true;
                    return;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::FunctionDecl { name, params, body } => {
                if self.is_tracked(name) || params.iter().any(|p| self.is_tracked(p)) {
                    self.bad = true;
                    return;
                }
                self.visit_stmts(body);
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.bad {
            return;
        }
        match target {
            AssignTarget::Ident(name) => {
                if self.is_tracked(name) {
                    self.bad = true;
                }
            }
            AssignTarget::Member { object: obj, .. } => {
                if self.is_mutated_table_base(obj) {
                    self.bad = true;
                    return;
                }
                self.visit_expr(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if self.is_mutated_table_base(obj) {
                    self.bad = true;
                    return;
                }
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_expr(&mut self, e: &Expr) {
        if self.bad {
            return;
        }
        match e {
            Expr::Ident(name) => {
                if self.is_tracked(name) {
                    self.bad = true;
                }
            }
            Expr::Index(obj, idx) => {
                if self.check_proj_chain(e) {
                    return;
                }
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
            Expr::Member(obj, prop) => {
                if self.check_proj_chain(e) {
                    return;
                }
                if let Expr::Ident(name) = obj.as_ref() {
                    if matches!(
                        self.kind,
                        ReadOnlyKind::ScalarTable { .. } | ReadOnlyKind::NestedArray
                    ) && prop == "length"
                        && name == self.local
                    {
                        self.reads += 1;
                        return;
                    }
                    if matches!(
                        self.kind,
                        ReadOnlyKind::ConstSlice | ReadOnlyKind::NestedArray
                    ) && self.slice_aliases.contains(name)
                    {
                        if matches!(prop.as_str(), mires_jsast::ptr::OFF | mires_jsast::ptr::LEN) {
                            self.reads += 1;
                            return;
                        }
                        self.bad = true;
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            Expr::Call(callee, args)
                if matches!(
                    self.kind,
                    ReadOnlyKind::ConstSlice | ReadOnlyKind::NestedArray
                ) && is_rt_helper_callee(
                    callee,
                    self.classifier.const_env.shadowed,
                    "ptr_eq",
                    "$rt_ptr_eq",
                ) && matches!(args.as_slice(), [ArgOrElem::Value(_), ArgOrElem::Value(_)]) =>
            {
                for a in args {
                    if matches!(a, ArgOrElem::Value(Expr::Ident(n)) if self.slice_aliases.contains(n))
                    {
                        self.reads += 1;
                    } else {
                        self.visit_expr(a.expr());
                    }
                }
            }
            Expr::Call(callee, args)
                if matches!(
                    self.kind,
                    ReadOnlyKind::ConstSlice | ReadOnlyKind::NestedArray
                ) && is_rt_helper_callee(
                    callee,
                    self.classifier.const_env.shadowed,
                    "compare_bytes",
                    "$rt_compare_bytes",
                ) && matches!(
                    args.as_slice(),
                    [
                        ArgOrElem::Value(_),
                        ArgOrElem::Value(_),
                        ArgOrElem::Value(_)
                    ]
                ) =>
            {
                for a in &args[..2] {
                    self.check_readonly_ptr_arg(a.expr());
                }
                self.visit_expr(args[2].expr());
            }
            Expr::Call(callee, args) => {
                if let Expr::Member(recv, _) | Expr::Index(recv, _) = callee.as_ref() {
                    if self.is_tracked_container_expr(recv) {
                        self.bad = true;
                        return;
                    }
                }
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a.expr());
                }
            }
            Expr::Arrow(params, _) => {
                if params.iter().any(|p| self.is_tracked(p)) {
                    self.bad = true;
                    return;
                }
                walk_expr(self, e);
            }
            Expr::Raw(_) => self.bad = true,
            _ => walk_expr(self, e),
        }
    }
}

/// Checks whether `local` across `body` is declared once, initialized once to a constant literal
/// matching `kind`, and only ever used in strictly read-only positions (never mutated, shadowed,
/// or escaped).
pub(super) fn find_read_only_local_init(
    body: &[Stmt],
    local: &str,
    allow_bigint: bool,
    kind: ReadOnlyKind,
    const_env: &ConstEnv<'_>,
) -> Option<Expr> {
    let mut scan = LocalInitScan {
        local,
        kind,
        allow_bigint,
        const_env,
        state: None,
    };
    scan.visit_stmts(body);
    let (init_expr, elem_kind) = scan.state.and_then(LocalBindingState::into_bound)?;
    let elems = table_elements(kind, &init_expr)?;
    let mut classifier = PathClassifier::new(elems, allow_bigint, *const_env);

    let (slice_aliases, container_aliases) =
        collect_read_only_aliases(body, local, kind, elem_kind, &mut classifier);

    let mut verify = ReadOnlyUseVerifier {
        kind,
        local,
        slice_aliases: &slice_aliases,
        container_aliases: &container_aliases,
        classifier: &mut classifier,
        reads: 0,
        bad: false,
    };
    verify.visit_stmts(body);
    (!verify.bad && verify.reads >= 1).then_some(init_expr)
}

pub(super) fn strip_hoisted_table_stmts(
    stmts: &mut Vec<Stmt>,
    hoisted: &BTreeSet<String>,
    min_len: usize,
    const_env: &ConstEnv<'_>,
) {
    struct Stripper<'a> {
        hoisted: &'a BTreeSet<String>,
        min_len: usize,
        const_env: &'a ConstEnv<'a>,
    }
    impl Stripper<'_> {
        fn is_hoisted_init_assign(&self, expr: &Expr) -> bool {
            matches!(
                expr,
                Expr::Assign(AssignTarget::Ident(n), rhs)
                    if self.hoisted.contains(n)
                        && (is_scalar_array_lit(rhs, self.min_len, true)
                            || is_nested_const_array_lit(rhs, 8, true, self.const_env)
                            || is_pure_const_slice_lit(rhs, true, self.const_env).is_const())
            )
        }

        fn retain_stmt(&self, stmt: &mut Stmt) -> bool {
            match stmt {
                Stmt::ExprStmt(e) if self.is_hoisted_init_assign(e) => false,
                Stmt::ExprStmt(Expr::Seq(items)) => {
                    items.retain(|item| !self.is_hoisted_init_assign(item));
                    if items.is_empty() {
                        return false;
                    }
                    if items.len() == 1 {
                        if let Some(single) = items.pop() {
                            *stmt = Stmt::ExprStmt(single);
                        }
                    }
                    true
                }
                Stmt::Let(n, _) if self.hoisted.contains(n) => false,
                Stmt::Lets(decls) => {
                    decls.retain(|(n, _)| !self.hoisted.contains(n));
                    !decls.is_empty()
                }
                _ => true,
            }
        }
    }
    impl VisitMut for Stripper<'_> {
        fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
            stmts.retain_mut(|stmt| self.retain_stmt(stmt));
            jsast::walk_block_mut(self, stmts);
        }

        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if let Stmt::Labeled(_, inner) = stmt {
                if !self.retain_stmt(inner) {
                    **inner = Stmt::Block(Vec::new());
                    return;
                }
            }
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    Stripper {
        hoisted,
        min_len,
        const_env,
    }
    .visit_block_mut(stmts);
}

pub(super) fn exact_int_lit(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Num(n)
            if n.is_finite()
                && n.fract() == 0.0
                && !(*n == 0.0 && n.is_sign_negative())
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(u32::MAX) =>
        {
            Some(*n as i64)
        }
        Expr::Unary(UnOp::Neg, inner) => {
            let v = exact_int_lit(inner)?;
            if v == 0 {
                return None;
            }
            let neg = v.checked_neg()?;
            (neg >= i64::from(i32::MIN) && neg <= i64::from(u32::MAX)).then_some(neg)
        }
        _ => None,
    }
}

fn exact_f64_lit(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Num(n) if n.is_finite() => Some(*n),
        Expr::Unary(UnOp::Neg, inner) => exact_f64_lit(inner).map(|v| -v),
        Expr::Unary(UnOp::Pos, inner) => exact_f64_lit(inner),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScalarTypedArray {
    Uint8,
    Uint16,
    Int32,
    Uint32,
    Float64,
}

impl ScalarTypedArray {
    const fn js_ctor(self) -> &'static str {
        match self {
            Self::Uint8 => "Uint8Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float64 => "Float64Array",
        }
    }
}

fn classify_typed_num_array(elems: &[ArgOrElem], min_len: usize) -> Option<ScalarTypedArray> {
    if elems.len() < min_len {
        return None;
    }
    let mut min_v = i64::MAX;
    let mut max_v = i64::MIN;
    let mut all_int = true;
    for e in elems {
        let e = e.as_value()?;
        if let Some(v) = exact_int_lit(e) {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        } else {
            all_int = false;
            break;
        }
    }
    if all_int {
        if min_v >= 0 && max_v <= 255 {
            return Some(ScalarTypedArray::Uint8);
        } else if min_v >= 0 && max_v <= 65535 {
            return Some(ScalarTypedArray::Uint16);
        } else if min_v >= i64::from(i32::MIN) && max_v <= i64::from(i32::MAX) {
            return Some(ScalarTypedArray::Int32);
        } else if min_v >= 0 && max_v <= i64::from(u32::MAX) {
            return Some(ScalarTypedArray::Uint32);
        }
    }
    if elems
        .iter()
        .all(|e| e.as_value().is_some_and(|e| exact_f64_lit(e).is_some()))
    {
        Some(ScalarTypedArray::Float64)
    } else {
        None
    }
}

pub(super) fn wrap_typed_num_array(expr: Expr, min_len: usize) -> Expr {
    if let Expr::Array(ref elems) = expr {
        if let Some(kind) = classify_typed_num_array(elems, min_len) {
            return jsast::new(jsast::id(kind.js_ctor()), vec![expr]);
        }
    }
    expr
}

/// Removes any candidate identifier referenced by a non-lowered live item (e.g. baseline fallback
/// JS) from `retain_fn`.
pub(super) fn disqualify_non_lowered_refs<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &[R],
    live: &BTreeSet<JsName>,
    mut retain: impl FnMut(&mut dyn FnMut(&str) -> bool),
) {
    let mut lowered_ok: LookupSet<&str> = LookupSet::with_capacity(lowered.len());
    for row in lowered {
        let entry = row.entry();
        if entry.is_lowered_ok() {
            lowered_ok.insert(entry.name().as_str());
        }
    }
    for name in live {
        if lowered_ok.contains(name.as_str()) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.js.is_empty() {
            retain(&mut |c| !item.refs.contains(c));
        } else {
            retain(&mut |c| !item.refs.contains(c) && !item.js.contains(c));
        }
    }
}

/// 256-bit first-byte filter allowing O(1) rejection of identifiers that cannot match any key in
/// a candidate set before hashing or table lookup.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FirstByteMask([u64; 4]);

impl FirstByteMask {
    #[inline]
    pub(super) fn insert(&mut self, s: &str) {
        if let Some(&b) = s.as_bytes().first() {
            self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
    }

    #[inline]
    pub(super) fn may_contain(self, s: &str) -> bool {
        let Some(&b) = s.as_bytes().first() else {
            return false;
        };
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    pub(super) const fn intersects(self, other: Self) -> bool {
        (self.0[0] & other.0[0]) != 0
            || (self.0[1] & other.0[1]) != 0
            || (self.0[2] & other.0[2]) != 0
            || (self.0[3] & other.0[3]) != 0
    }
}

/// Per-function collector of verified read-only local alias bindings (`alias = T`) for candidate
/// top-level array tables.
pub(super) type FnTableAliasCollector =
    fn(&[String], &[Stmt], &BTreeSet<String>) -> BTreeMap<String, String>;

/// Whole-program read-only verification for top-level static array items: removes any candidate in
/// `cands` whose uses across other lowered items are not strictly read-only `T[idx]` / `T.length`
/// (plus optional verified read-only local alias assignments `alias = T` when `aliases_for_fn` is
/// supplied).
pub(super) fn filter_readonly_array_items<R: HoistRow>(
    lowered: &[R],
    cands: &mut BTreeSet<String>,
    aliases_for_fn: Option<FnTableAliasCollector>,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) {
    if let Some(skipped) = skipped {
        for bound in skipped
            .live_bound_idents
            .iter()
            .chain(skipped.dead_bound_idents.iter())
        {
            cands.remove(bound);
        }
    }
    if cands.is_empty() {
        return;
    }

    let cand_names: Vec<String> = cands.iter().cloned().collect();
    let mut cand_idx: LookupMap<&str, usize> = LookupMap::with_capacity(cand_names.len());
    let mut first_bytes = FirstByteMask::default();
    for (idx, name) in cand_names.iter().enumerate() {
        cand_idx.insert(name.as_str(), idx);
        first_bytes.insert(name.as_str());
    }
    let num_cands = cand_names.len();

    struct UseChecker<'a> {
        cand_idx: &'a LookupMap<&'a str, usize>,
        first_bytes: FirstByteMask,
        aliases: &'a BTreeMap<String, String>,
        disqualified: &'a mut [bool],
        disqualified_count: &'a mut usize,
        num_cands: usize,
    }
    impl UseChecker<'_> {
        #[inline]
        fn disqualify(&mut self, id: &str) {
            if !self.first_bytes.may_contain(id) {
                return;
            }
            if let Some(&idx) = self.cand_idx.get(id) {
                if !self.disqualified[idx] {
                    self.disqualified[idx] = true;
                    *self.disqualified_count += 1;
                }
            }
        }
    }
    impl Visit for UseChecker<'_> {
        fn visit_stmt(&mut self, s: &Stmt) {
            if *self.disqualified_count == self.num_cands {
                return;
            }
            match s {
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if !self.aliases.is_empty() => {
                    if let (AssignTarget::Ident(dst), Expr::Ident(src)) = (lhs, rhs.as_ref()) {
                        if self.aliases.get(dst).is_some_and(|t| t == src) {
                            return;
                        }
                    }
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                    return;
                }
                Stmt::Const(n, _) | Stmt::Let(n, _) => {
                    self.disqualify(n);
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.disqualify(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.disqualify(binding);
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.disqualify(name);
                    for p in params {
                        self.disqualify(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, s);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if *self.disqualified_count == self.num_cands {
                return;
            }
            match target {
                AssignTarget::Ident(id) => self.disqualify(id),
                AssignTarget::Member { object: obj, .. } => self.visit_expr(obj),
                AssignTarget::Index(obj, idx) => {
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if *self.disqualified_count == self.num_cands {
                return;
            }
            match e {
                Expr::Ident(id) => {
                    self.disqualify(id);
                }
                Expr::Index(obj, idx) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.first_bytes.may_contain(id)
                            && self.cand_idx.contains_key(id.as_str())
                        {
                            self.visit_expr(idx);
                            return;
                        }
                    }
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
                Expr::Member(obj, prop) => {
                    if prop == "length" {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if self.first_bytes.may_contain(id)
                                && self.cand_idx.contains_key(id.as_str())
                            {
                                return;
                            }
                        }
                    }
                    self.visit_expr(obj);
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.disqualify(p);
                    }
                    walk_expr(self, e);
                }
                _ => walk_expr(self, e),
            }
        }
    }

    let cand_snapshot = &*cands;
    let chunks = par_chunks(lowered.len());
    let disqualified_chunks: Vec<Vec<bool>> = crate::par::map(&chunks, |range| {
        let mut disqualified = vec![false; num_cands];
        let mut disqualified_count = 0usize;
        let empty_aliases = BTreeMap::new();
        for idx in range.clone() {
            if disqualified_count == num_cands {
                break;
            }
            let entry = lowered[idx].entry();
            let item_name = entry.name();
            let Some(item) = entry.item() else { continue };
            if first_bytes.may_contain(item_name.as_str())
                && cand_idx.contains_key(item_name.as_str())
            {
                // Skip scanning the candidate's own top-level declaration.
                continue;
            }
            let bound_scan = item
                .cached_scan()
                .map(super::BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)));
            if let Some(scan) = bound_scan {
                let refs_hit = item.refs.iter().any(|r| {
                    first_bytes.may_contain(r.as_str()) && cand_idx.contains_key(r.as_str())
                });
                if !refs_hit {
                    if scan.bound_first_bytes.intersects(first_bytes) {
                        for b in scan.bound_idents {
                            if first_bytes.may_contain(b.as_str()) {
                                if let Some(&c_idx) = cand_idx.get(b.as_str()) {
                                    if !disqualified[c_idx] {
                                        disqualified[c_idx] = true;
                                        disqualified_count += 1;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if let (Some(collect_aliases), Stmt::FunctionDecl { name, params, body }) =
                (aliases_for_fn, item.decl)
            {
                if first_bytes.may_contain(name) {
                    if let Some(&idx) = cand_idx.get(name.as_str()) {
                        if !disqualified[idx] {
                            disqualified[idx] = true;
                            disqualified_count += 1;
                        }
                    }
                }
                for p in params {
                    if first_bytes.may_contain(p) {
                        if let Some(&idx) = cand_idx.get(p.as_str()) {
                            if !disqualified[idx] {
                                disqualified[idx] = true;
                                disqualified_count += 1;
                            }
                        }
                    }
                }
                let aliases = collect_aliases(params, body, cand_snapshot);
                let mut checker = UseChecker {
                    cand_idx: &cand_idx,
                    first_bytes,
                    aliases: &aliases,
                    disqualified: &mut disqualified,
                    disqualified_count: &mut disqualified_count,
                    num_cands,
                };
                checker.visit_stmts(body);
            } else {
                let mut checker = UseChecker {
                    cand_idx: &cand_idx,
                    first_bytes,
                    aliases: &empty_aliases,
                    disqualified: &mut disqualified,
                    disqualified_count: &mut disqualified_count,
                    num_cands,
                };
                checker.visit_stmt(item.decl);
            }
        }
        disqualified
    });
    for part in disqualified_chunks {
        for (idx, is_bad) in part.into_iter().enumerate() {
            if is_bad {
                cands.remove(&cand_names[idx]);
            }
        }
    }
}

/// Upgrades internal read-only top-level integer static array items (`let T = [int, ...]` with
/// `len >= 4` whose only uses across all live items are read-only `T[idx]` / `T.length`) to
/// `const T = new <TypedArray>([...])` when `opts.is_optimized()`.
pub(super) fn upgrade_readonly_static_int_arrays<R: HoistRow>(
    table: &BTreeMap<JsName, LinkItem>,
    lowered: &mut [R],
    live: &BTreeSet<JsName>,
    exclusions: &ProgramExclusions,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) {
    let mut cands: BTreeSet<String> = BTreeSet::new();
    let mut cand_rows: Vec<(usize, String)> = Vec::new();
    for (idx, row) in lowered.iter().enumerate() {
        let entry = row.entry();
        let item_name = entry.name();
        let Some(item) = entry.item() else { continue };
        let arr_opt = match item.decl {
            Stmt::Let(n, Some(Expr::Array(elems))) | Stmt::Const(n, Expr::Array(elems))
                if n == item_name.as_str() =>
            {
                Some(elems)
            }
            _ => None,
        };
        let Some(elems) = arr_opt else { continue };
        if !live.contains(item_name) {
            continue;
        }
        if table
            .get(item_name)
            .is_some_and(|t| t.linkage.is_exported() || t.kind == ItemKind::Import)
        {
            continue;
        }
        if classify_typed_num_array(elems, 4).is_some()
            && !exclusions.raw_tokens.contains(item_name.as_str())
        {
            let name_str = item_name.as_str().to_owned();
            cands.insert(name_str.clone());
            cand_rows.push((idx, name_str));
        }
    }
    if cands.is_empty() {
        return;
    }

    disqualify_non_lowered_refs(table, lowered, live, |keep| cands.retain(|c| keep(c)));
    filter_readonly_array_items(lowered, &mut cands, None, skipped, binding_hints);
    if cands.is_empty() {
        return;
    }

    for (idx, name_str) in cand_rows {
        if !cands.contains(&name_str) {
            continue;
        }
        let Some((item_name, mut item)) = lowered[idx].entry_mut() else {
            continue;
        };
        let decl_mut = item.decl.edit_mut();
        let decl = std::mem::replace(decl_mut, Stmt::Comment(String::new()));
        let upgraded = match decl {
            Stmt::Let(n, Some(arr)) | Stmt::Const(n, arr) => {
                Stmt::Const(n, wrap_typed_num_array(arr, 4))
            }
            other => other,
        };
        *decl_mut = upgraded;
        *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), item_name);
    }
}

// ---------------------------------------------------------------------------
// Compact Constant-Table Encoding (`hex_u8`, `hex_u8_tuples`, `hex_u64`, `av46_pairs`)
// ---------------------------------------------------------------------------

const COMPACT_HEX_U8_MIN_LEN: usize = 32;
/// Minimum net compact byte savings required before rewriting `new Uint8Array([...])` (or a
/// proven read-only `u8` slice backing array) to `__rt.hex_u8("...")`. Prevents rewriting
/// single-digit `0`/`1` LUTs where `[0,1,...]` and `"0001..."` both cost 2 bytes/element.
const COMPACT_HEX_U8_MIN_SAVINGS: usize = 16;
const COMPACT_HEX_U8_TUPLES_MIN_LEN: usize = 16;
const COMPACT_HEX_U8_TUPLES_MIN_K: usize = 2;
const COMPACT_HEX_U8_TUPLES_MAX_K: usize = 8;
const COMPACT_HEX_U64_MIN_LEN: usize = 12;
const COMPACT_AV46_PAIRS_MIN_LEN: usize = 16;

pub(crate) const SLICE_POOL_MAX_ELEMS: usize = 64;
const SLICE_POOL_MIN_BINDINGS: usize = 16;

const fn decimal_u64_len(mut v: u64) -> usize {
    if v == 0 {
        return 1;
    }
    let mut len = 0usize;
    while v > 0 {
        len += 1;
        v /= 10;
    }
    len
}

const fn decimal_i64_len(v: i64) -> usize {
    if v < 0 {
        1 + decimal_u64_len(v.unsigned_abs())
    } else {
        decimal_u64_len(v as u64)
    }
}

const fn decimal_u8_len(b: u8) -> usize {
    if b < 10 {
        1
    } else if b < 100 {
        2
    } else {
        3
    }
}

/// Encodes `bytes` into an even-length lowercase hexadecimal string matching `__rt.hex_u8` and
/// `__rt.hex_u8_tuples` in `runtime/shim.js`.
pub(super) fn encode_hex_u8(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Encodes `vals` into concatenated 16-char lowercase big-endian hexadecimal chunks matching
/// `__rt.hex_u64` in `runtime/shim.js`.
pub(super) fn encode_hex_u64(vals: &[u64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(vals.len() * 16);
    for &v in vals {
        for shift in (0..16).rev() {
            let nib = ((v >> (shift * 4)) & 0x0f) as usize;
            out.push(HEX[nib] as char);
        }
    }
    out
}

/// Maps a base-92 digit `0..=91` to the printable ASCII alphabet `0x21..=0x7E \ {'"', '\\'}`
/// matching `__rt.av46_pairs` in `runtime/shim.js`.
const fn av46_digit_to_byte(d: u8) -> u8 {
    debug_assert!(d < 92);
    let mut c = d + 33;
    if c >= b'"' {
        c += 1;
    }
    if c >= b'\\' {
        c += 1;
    }
    c
}

const fn zigzag_i64(delta: i64) -> u64 {
    if delta >= 0 {
        (delta as u64) * 2
    } else {
        delta.unsigned_abs() * 2 - 1
    }
}

fn encode_av46_varint(mut v: u64, out: &mut String) {
    // 46^10 > 2^55, well above the max zigzag value for safe integer deltas (< 2^34).
    let mut digits = [0u8; 12];
    let mut len = 0usize;
    digits[len] = (v % 46) as u8;
    len += 1;
    v /= 46;
    while v > 0 {
        digits[len] = 46 + (v % 46) as u8;
        len += 1;
        v /= 46;
    }
    for &d in digits[..len].iter().rev() {
        out.push(av46_digit_to_byte(d) as char);
    }
}

/// Encodes `(lo, hi)` integer pairs using 1-byte-aligned MSB-first base-46 varints with zigzag
/// sequential delta coding (`lo = cur += d_lo; hi = cur += d_hi`), matching `__rt.av46_pairs`
/// in `runtime/shim.js`.
pub(super) fn encode_av46_pairs(pairs: &[(i64, i64)]) -> String {
    let mut out = String::with_capacity(pairs.len() * 3);
    let mut cur: i64 = 0;
    for &(lo, hi) in pairs {
        let d_lo = lo - cur;
        cur = lo;
        let d_hi = hi - cur;
        cur = hi;
        encode_av46_varint(zigzag_i64(d_lo), &mut out);
        encode_av46_varint(zigzag_i64(d_hi), &mut out);
    }
    out
}

fn parse_u64_str(s: &str) -> Option<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<u64>().ok()
    }
}

/// Parses a non-negative `u64` BigInt literal (`Expr::BigInt` or `BigInt("..." | num)`),
/// returning `(value, compact_printed_len)` for `ecma_target`.
fn exact_u64_bigint_lit(expr: &Expr, ecma_target: EcmaTarget) -> Option<(u64, usize)> {
    const MAX_SAFE_INT_F64: f64 = 9_007_199_254_740_991.0;
    match expr {
        Expr::BigInt(digits) => {
            let val = parse_u64_str(digits)?;
            let printed_len = if ecma_target.supports_bigint_literals() {
                // `<digits>n` -> 1 + digits.len()
                1 + digits.len()
            } else {
                // `BigInt("<digits>")` -> 10 + digits.len()
                10 + digits.len()
            };
            Some((val, printed_len))
        }
        Expr::Call(callee, args) if matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt") => {
            match args.as_slice() {
                [ArgOrElem::Value(Expr::Str(s))] => {
                    let val = parse_u64_str(s)?;
                    Some((val, 10 + s.len()))
                }
                [ArgOrElem::Value(Expr::Num(n))]
                    if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= MAX_SAFE_INT_F64 =>
                {
                    let val = *n as u64;
                    Some((val, 8 + decimal_u64_len(val)))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Compact runtime call overhead (excluding string payload) for `__rt.<helper>("<payload>")`.
const fn rt_unary_str_call_overhead(helper: ShimHelper) -> usize {
    // `__rt.` (5) + helper + `("")` (4)
    5 + helper.js_name().len() + 4
}

/// Compact runtime call overhead (excluding string payload) for `__rt.hex_u8_tuples("<payload>",k)`.
const fn rt_hex_u8_tuples_call_overhead() -> usize {
    // `__rt.` (5) + `hex_u8_tuples` (13) + `("",k)` (6, k in 2..=8 is always 1 digit)
    5 + ShimHelper::HexU8Tuples.js_name().len() + 6
}

fn plain_u8_array_elems_len(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let digits: usize = bytes.iter().map(|&b| decimal_u8_len(b)).sum();
    digits + (bytes.len() - 1)
}

fn plain_u8_typed_array_len(bytes: &[u8]) -> usize {
    // `new Uint8Array([` (16) + elems + `])` (2)
    18 + plain_u8_array_elems_len(bytes)
}

fn parse_u8_array_elems(elems: &[ArgOrElem]) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(elems.len());
    for elem in elems {
        let v = elem.as_value().and_then(exact_int_lit)?;
        let b = u8::try_from(v).ok()?;
        bytes.push(b);
    }
    Some(bytes)
}

/// Validated compact encoding plan for a single immutable constant array/TypedArray expression.
enum CompactTablePlan {
    HexU8(Vec<u8>),
    HexU8Tuples { k: u8, bytes: Vec<u8> },
    HexU64(Vec<u64>),
    Av46Pairs(String),
}

impl CompactTablePlan {
    fn into_expr(self) -> Expr {
        match self {
            Self::HexU8(bytes) => jsast::rt_call(
                ShimHelper::HexU8.js_name(),
                vec![jsast::string(encode_hex_u8(&bytes))],
            ),
            Self::HexU8Tuples { k, bytes } => jsast::rt_call(
                ShimHelper::HexU8Tuples.js_name(),
                vec![
                    jsast::string(encode_hex_u8(&bytes)),
                    Expr::Num(f64::from(k)),
                ],
            ),
            Self::HexU64(vals) => jsast::rt_call(
                ShimHelper::HexU64.js_name(),
                vec![jsast::string(encode_hex_u64(&vals))],
            ),
            Self::Av46Pairs(encoded) => jsast::rt_call(
                ShimHelper::Av46Pairs.js_name(),
                vec![jsast::string(encoded)],
            ),
        }
    }
}

fn plan_compact_u8_typed_array(expr: &Expr) -> Option<CompactTablePlan> {
    let Expr::New(ctor, args) = expr else {
        return None;
    };
    if !matches!(ctor.as_ref(), Expr::Ident(id) if id == "Uint8Array") {
        return None;
    }
    let [ArgOrElem::Value(Expr::Array(elems))] = args.as_slice() else {
        return None;
    };
    if elems.len() < COMPACT_HEX_U8_MIN_LEN {
        return None;
    }
    let bytes = parse_u8_array_elems(elems)?;
    let plain_len = plain_u8_typed_array_len(&bytes);
    let encoded_len = rt_unary_str_call_overhead(ShimHelper::HexU8) + bytes.len() * 2;
    (encoded_len + COMPACT_HEX_U8_MIN_SAVINGS <= plain_len)
        .then_some(CompactTablePlan::HexU8(bytes))
}

fn plan_compact_u64_array(
    elems: &[ArgOrElem],
    ecma_target: EcmaTarget,
) -> Option<CompactTablePlan> {
    if elems.len() < COMPACT_HEX_U64_MIN_LEN {
        return None;
    }
    // Fast reject before allocating when the first element is not a u64 BigInt literal.
    exact_u64_bigint_lit(elems[0].as_value()?, ecma_target)?;
    let mut vals = Vec::with_capacity(elems.len());
    let mut plain_len = 2 + (elems.len() - 1);
    for elem in elems {
        let (v, printed_len) = exact_u64_bigint_lit(elem.as_value()?, ecma_target)?;
        vals.push(v);
        plain_len += printed_len;
    }
    let encoded_len = rt_unary_str_call_overhead(ShimHelper::HexU64) + vals.len() * 16;
    (encoded_len < plain_len).then_some(CompactTablePlan::HexU64(vals))
}

fn plan_compact_nested_int_tuples(elems: &[ArgOrElem]) -> Option<CompactTablePlan> {
    let n = elems.len();
    if n < COMPACT_HEX_U8_TUPLES_MIN_LEN {
        return None;
    }
    let Expr::Array(first_row) = elems[0].as_value()? else {
        return None;
    };
    let k = first_row.len();
    if !(COMPACT_HEX_U8_TUPLES_MIN_K..=COMPACT_HEX_U8_TUPLES_MAX_K).contains(&k) {
        return None;
    }

    let mut plain_len = 2 + (n - 1);
    if k == 2 {
        let mut pairs: Vec<(i64, i64)> = Vec::with_capacity(n);
        let mut all_u8 = true;
        for elem in elems {
            let Expr::Array(row) = elem.as_value()? else {
                return None;
            };
            if row.len() != 2 {
                return None;
            }
            let lo = exact_int_lit(row[0].as_value()?)?;
            let hi = exact_int_lit(row[1].as_value()?)?;
            if !(0..=255).contains(&lo) || !(0..=255).contains(&hi) {
                all_u8 = false;
            }
            // `[lo,hi]` -> 3 + len(lo) + len(hi)
            plain_len += 3 + decimal_i64_len(lo) + decimal_i64_len(hi);
            pairs.push((lo, hi));
        }

        let is_sorted_ranges =
            pairs.iter().all(|&(lo, hi)| lo <= hi) && pairs.windows(2).all(|w| w[0].1 <= w[1].0);
        let av46_cand = (n >= COMPACT_AV46_PAIRS_MIN_LEN).then(|| {
            let encoded = encode_av46_pairs(&pairs);
            let len = rt_unary_str_call_overhead(ShimHelper::Av46Pairs) + encoded.len();
            (len, encoded)
        });
        let hex_len = all_u8.then(|| rt_hex_u8_tuples_call_overhead() + n * 4);

        match (av46_cand, hex_len) {
            (Some((a_len, encoded)), Some(h_len)) => {
                // Prefer `av46_pairs` over `hex_u8_tuples(..., 2)` only for sorted range pairs
                // where sequential delta varint coding stays compact; unsorted `[[u8; 2]; N]`
                // byte tables stay on byte-aligned 16-symbol hex for stronger Brotli compression.
                if is_sorted_ranges && encoded.len() < n * 4 && a_len < plain_len {
                    Some(CompactTablePlan::Av46Pairs(encoded))
                } else if h_len < plain_len {
                    let mut bytes = Vec::with_capacity(n * 2);
                    for (lo, hi) in pairs {
                        bytes.push(lo as u8);
                        bytes.push(hi as u8);
                    }
                    Some(CompactTablePlan::HexU8Tuples { k: 2, bytes })
                } else if a_len < plain_len {
                    Some(CompactTablePlan::Av46Pairs(encoded))
                } else {
                    None
                }
            }
            (Some((a_len, encoded)), None) => {
                (a_len < plain_len).then_some(CompactTablePlan::Av46Pairs(encoded))
            }
            (None, Some(h_len)) if h_len < plain_len => {
                let mut bytes = Vec::with_capacity(n * 2);
                for (lo, hi) in pairs {
                    bytes.push(lo as u8);
                    bytes.push(hi as u8);
                }
                Some(CompactTablePlan::HexU8Tuples { k: 2, bytes })
            }
            _ => None,
        }
    } else {
        let mut bytes: Vec<u8> = Vec::with_capacity(n * k);
        for elem in elems {
            let Expr::Array(row) = elem.as_value()? else {
                return None;
            };
            if row.len() != k {
                return None;
            }
            plain_len += 2 + (k - 1);
            for cell in row {
                let v = exact_int_lit(cell.as_value()?)?;
                let b = u8::try_from(v).ok()?;
                plain_len += decimal_u8_len(b);
                bytes.push(b);
            }
        }
        let encoded_len = rt_hex_u8_tuples_call_overhead() + bytes.len() * 2;
        (encoded_len < plain_len).then_some(CompactTablePlan::HexU8Tuples { k: k as u8, bytes })
    }
}

fn plan_compact_expr(
    expr: &Expr,
    ecma_target: EcmaTarget,
    allow_hex_u8: bool,
) -> Option<CompactTablePlan> {
    match expr {
        Expr::New(..) if allow_hex_u8 => plan_compact_u8_typed_array(expr),
        Expr::Array(elems) => plan_compact_u64_array(elems, ecma_target)
            .or_else(|| plan_compact_nested_int_tuples(elems)),
        _ => None,
    }
}

/// Recursively compacts eligible immutable constant array/TypedArray literals inside pure
/// structural constant initializers (arrays, objects, and ES2018 `BigInt` guard conditionals).
///
/// Preserves exact JS runtime types (`Uint8Array` stays `Uint8Array`, plain `Array` stays plain
/// `Array`). Never recurses into functions, arrows, or arbitrary calls.
pub(super) fn compact_const_expr(
    expr: &mut Expr,
    ecma_target: EcmaTarget,
    allow_hex_u8: bool,
) -> bool {
    if let Some(plan) = plan_compact_expr(expr, ecma_target, allow_hex_u8) {
        *expr = plan.into_expr();
        return true;
    }
    let mut changed = false;
    match expr {
        Expr::Object(entries) => {
            for (_, val) in entries {
                changed |= compact_const_expr(val, ecma_target, allow_hex_u8);
            }
        }
        Expr::Array(elems) => {
            for elem in elems {
                if let ArgOrElem::Value(val) = elem {
                    changed |= compact_const_expr(val, ecma_target, allow_hex_u8);
                }
            }
        }
        Expr::Cond(_, then_e, else_e) => {
            changed |= compact_const_expr(then_e, ecma_target, allow_hex_u8);
            changed |= compact_const_expr(else_e, ecma_target, allow_hex_u8);
        }
        _ => {}
    }
    changed
}

/// Read-only check mirroring [`compact_const_expr`] so untouched CoW `Decl`s never deep-clone.
fn can_compact_const_expr(expr: &Expr, ecma_target: EcmaTarget, allow_hex_u8: bool) -> bool {
    if plan_compact_expr(expr, ecma_target, allow_hex_u8).is_some() {
        return true;
    }
    match expr {
        Expr::Object(entries) => entries
            .iter()
            .any(|(_, val)| can_compact_const_expr(val, ecma_target, allow_hex_u8)),
        Expr::Array(elems) => elems.iter().any(|elem| {
            matches!(elem, ArgOrElem::Value(val) if can_compact_const_expr(val, ecma_target, allow_hex_u8))
        }),
        Expr::Cond(_, then_e, else_e) => {
            can_compact_const_expr(then_e, ecma_target, allow_hex_u8)
                || can_compact_const_expr(else_e, ecma_target, allow_hex_u8)
        }
        _ => false,
    }
}

fn can_compact_const_stmt(stmt: &Stmt, ecma_target: EcmaTarget, allow_hex_u8: bool) -> bool {
    match stmt {
        Stmt::Const(_, init) | Stmt::Let(_, Some(init)) => {
            can_compact_const_expr(init, ecma_target, allow_hex_u8)
        }
        _ => false,
    }
}

/// Compacts eligible constant tables inside a module-level `Stmt::Const` or `Stmt::Let`.
pub(super) fn compact_const_stmt(
    stmt: &mut Stmt,
    ecma_target: EcmaTarget,
    allow_hex_u8: bool,
) -> bool {
    match stmt {
        Stmt::Const(_, init) | Stmt::Let(_, Some(init)) => {
            compact_const_expr(init, ecma_target, allow_hex_u8)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Strict Slice-Only Constant Backing Use Verification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SliceUseState {
    Active {
        first_order: Option<(usize, usize)>,
        uses: usize,
    },
    Disqualified,
}

impl SliceUseState {
    const fn new() -> Self {
        Self::Active {
            first_order: None,
            uses: 0,
        }
    }

    #[inline]
    fn record_use(&mut self, order: (usize, usize)) {
        if let Self::Active { first_order, uses } = self {
            if first_order.is_none() {
                *first_order = Some(order);
            }
            *uses += 1;
        }
    }

    #[inline]
    fn disqualify(&mut self) {
        *self = Self::Disqualified;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        match (*self, other) {
            (Self::Disqualified, _) | (_, Self::Disqualified) => *self = Self::Disqualified,
            (
                Self::Active {
                    first_order: a_ord,
                    uses: a_uses,
                },
                Self::Active {
                    first_order: b_ord,
                    uses: b_uses,
                },
            ) => {
                let first_order = match (a_ord, b_ord) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                *self = Self::Active {
                    first_order,
                    uses: a_uses + b_uses,
                };
            }
        }
    }
}

/// Matches a read-only slice literal `{ $b: <cand>, $o: 0, $l: <len> }` where `<len>` equals the
/// candidate's exact backing array length, returning the dense candidate index.
#[inline]
fn match_slice_const_ref_idx(
    expr: &Expr,
    first_bytes: FirstByteMask,
    cand_map: &LookupMap<&str, (usize, usize)>,
) -> Option<usize> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 3 {
        return None;
    }
    let ((k0, buf), (k1, off), (k2, len)) = (&entries[0], &entries[1], &entries[2]);
    if k0 != mires_jsast::ptr::BUF || k1 != mires_jsast::ptr::OFF || k2 != mires_jsast::ptr::LEN {
        return None;
    }
    let Expr::Ident(name) = buf else {
        return None;
    };
    if !first_bytes.may_contain(name) {
        return None;
    }
    let &(cand_idx, expected_len) = cand_map.get(name.as_str())?;
    (exact_int_lit(off) == Some(0) && exact_int_lit(len) == Some(expected_len as i64))
        .then_some(cand_idx)
}

/// Verifies across all live lowered items that each candidate in `cand_lens` is referenced
/// strictly inside `{ $b: <cand>, $o: 0, $l: <len> }` read-only slice literals (never bare, never
/// shadowed, never mutated, never with `$o != 0` or mismatched `$l`), recording deterministic
/// first-encounter use order `(row_idx, local_seq)` for pool packing.
fn verify_slice_only_const_uses<R: HoistRow>(
    lowered: &[R],
    live: &BTreeSet<JsName>,
    cand_lens: &BTreeMap<String, usize>,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) -> BTreeMap<String, SliceUseState> {
    if cand_lens.is_empty() {
        return BTreeMap::new();
    }
    let cand_names: Vec<&str> = cand_lens.keys().map(String::as_str).collect();
    let num_cands = cand_names.len();
    let mut cand_map: LookupMap<&str, (usize, usize)> = LookupMap::with_capacity(num_cands);
    let mut first_bytes = FirstByteMask::default();
    for (idx, (name, &len)) in cand_lens.iter().enumerate() {
        cand_map.insert(name.as_str(), (idx, len));
        first_bytes.insert(name.as_str());
    }

    let mut base_states = vec![SliceUseState::new(); num_cands];
    if let Some(skipped) = skipped {
        for bound in &skipped.live_bound_idents {
            if first_bytes.may_contain(bound) {
                if let Some(&(idx, _)) = cand_map.get(bound.as_str()) {
                    base_states[idx].disqualify();
                }
            }
        }
    }

    struct Scanner<'a> {
        cand_map: &'a LookupMap<&'a str, (usize, usize)>,
        first_bytes: FirstByteMask,
        states: &'a mut [SliceUseState],
        row_idx: usize,
        local_seq: usize,
        in_assign_target: bool,
    }

    impl Scanner<'_> {
        #[inline]
        fn disqualify(&mut self, id: &str) {
            if !self.first_bytes.may_contain(id) {
                return;
            }
            if let Some(&(idx, _)) = self.cand_map.get(id) {
                self.states[idx].disqualify();
            }
        }
    }

    impl Visit for Scanner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.disqualify(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.disqualify(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.disqualify(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.disqualify(name);
                    for p in params {
                        self.disqualify(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            let prev = self.in_assign_target;
            self.in_assign_target = true;
            if let AssignTarget::Ident(id) = target {
                self.disqualify(id);
            }
            jsast::walk_assign_target(self, target);
            self.in_assign_target = prev;
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if !self.in_assign_target {
                if let Some(idx) = match_slice_const_ref_idx(expr, self.first_bytes, self.cand_map)
                {
                    let seq = self.local_seq;
                    self.local_seq += 1;
                    self.states[idx].record_use((self.row_idx, seq));
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => self.disqualify(id),
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.disqualify(p);
                    }
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let chunks = par_chunks(lowered.len());
    let partials: Vec<Vec<SliceUseState>> = crate::par::map(&chunks, |range| {
        let mut states = vec![SliceUseState::new(); num_cands];
        let mut scanner = Scanner {
            cand_map: &cand_map,
            first_bytes,
            states: &mut states,
            row_idx: 0,
            local_seq: 0,
            in_assign_target: false,
        };
        for idx in range.clone() {
            let entry = lowered[idx].entry();
            if !live.contains(entry.name())
                || (first_bytes.may_contain(entry.name().as_str())
                    && cand_map.contains_key(entry.name().as_str()))
            {
                continue;
            }
            let Some(item) = entry.item() else { continue };
            let bound_scan = item
                .cached_scan()
                .map(super::BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)));
            if let Some(scan) = bound_scan {
                let refs_hit = item.refs.iter().any(|r| {
                    first_bytes.may_contain(r.as_str()) && cand_map.contains_key(r.as_str())
                });
                if !refs_hit {
                    if scan.bound_first_bytes.intersects(first_bytes) {
                        for b in scan.bound_idents {
                            scanner.disqualify(b.as_str());
                        }
                    }
                    continue;
                }
            }
            // Visit every live non-candidate item without a valid cached binding scan (or whose
            // free `refs` mention a candidate) so lexical shadowing of a candidate name inside any
            // item disqualifies it cleanly and prevents `SlicePoolRewriter` from ever rewriting a
            // shadowed local binding.
            scanner.row_idx = idx;
            scanner.local_seq = 0;
            scanner.visit_stmt(item.decl);
        }
        states
    });

    for part in partials {
        for (dst, src) in base_states.iter_mut().zip(part) {
            dst.merge(src);
        }
    }

    cand_names
        .into_iter()
        .zip(base_states)
        .map(|(name, st)| (name.to_owned(), st))
        .collect()
}

/// Pass 4: Compacts eligible immutable constant tables across `lowered` (`hex_u8`,
/// `hex_u8_tuples`, `hex_u64`, `av46_pairs`), plus large unpooled proven-`u8` slice-only
/// `$msb$h*` backing arrays (`len >= 32`).
///
/// Returns `true` if any `__rt.*` compact decoder call was introduced.
pub(super) fn compact_const_tables<R: HoistRow>(
    lowered: &mut [R],
    state: &HoistProgramState<'_>,
    opts: &Opts,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) -> bool {
    let table = &*state.table;
    let defined = &*state.defined;
    let live = &*state.live;
    let exclusions = state.exclusions;
    let mutated_idents = state.mutated_idents;
    let ecma_target = opts.ecma_target();
    let uint8_shadowed = defined.contains("Uint8Array");
    let promote_small_u8_ta =
        opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed) && !uint8_shadowed;

    // 1. Identify unpooled proven-`u8` (`$msb$h*`) slice-only backing arrays whose every
    //    occurrence across the program is strictly `{ $b: <ident>, $o: 0, $l: <len> }`:
    //    - large (`len >= 32`) arrays compact to `__rt.hex_u8(...)` when smaller;
    //    - under `ReleaseSpeed`, remaining `len >= 4` arrays wrap in `new Uint8Array([...])` so
    //      `chunks_exact`/`array_ref`/`copy_nonoverlapping` stay monomorphic `Uint8Array` with
    //      zero `Array:Proxy` fallback.
    let mut slice_u8_cands: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut speed_u8_ta_cands: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut compact_row_indices: Vec<usize> = Vec::new();
    for (idx, row) in lowered.iter().enumerate() {
        let entry = row.entry();
        let name = entry.name();
        let Some(item) = entry.item() else { continue };
        let is_top_const_or_let = match item.decl {
            Stmt::Const(n, _) | Stmt::Let(n, Some(_)) => n == name.as_str(),
            _ => false,
        };
        if !is_top_const_or_let {
            continue;
        }
        compact_row_indices.push(idx);
        if !name
            .as_str()
            .starts_with(crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX)
        {
            continue;
        }
        let Stmt::Const(_, Expr::Array(elems)) = item.decl else {
            continue;
        };
        let min_len = if promote_small_u8_ta {
            4
        } else {
            COMPACT_HEX_U8_MIN_LEN
        };
        if elems.len() < min_len || !live.contains(name) {
            continue;
        }
        let Some(t_item) = table.get(name) else {
            continue;
        };
        if t_item.kind != ItemKind::Const
            || t_item.linkage.is_exported()
            || t_item.linkage.fixed_name().is_some()
            || !t_item.refs.is_empty()
            || exclusions.raw_tokens.contains(name.as_str())
            || mutated_idents.contains(name.as_str())
        {
            continue;
        }
        let Some(bytes) = parse_u8_array_elems(elems) else {
            continue;
        };
        if bytes.len() >= COMPACT_HEX_U8_MIN_LEN {
            let plain_len = 2 + plain_u8_array_elems_len(&bytes);
            let encoded_len = rt_unary_str_call_overhead(ShimHelper::HexU8) + bytes.len() * 2;
            if encoded_len + COMPACT_HEX_U8_MIN_SAVINGS <= plain_len {
                slice_u8_cands.insert(name.as_str().to_owned(), bytes);
                continue;
            }
        }
        if promote_small_u8_ta {
            speed_u8_ta_cands.insert(name.as_str().to_owned(), bytes);
        }
    }
    if compact_row_indices.is_empty() {
        return false;
    }
    if !slice_u8_cands.is_empty() || !speed_u8_ta_cands.is_empty() {
        disqualify_non_lowered_refs(table, lowered, live, |keep| {
            slice_u8_cands.retain(|k, _| keep(k));
            speed_u8_ta_cands.retain(|k, _| keep(k));
        });
        let cand_lens: BTreeMap<String, usize> = slice_u8_cands
            .iter()
            .chain(speed_u8_ta_cands.iter())
            .map(|(k, v)| (k.clone(), v.len()))
            .collect();
        let states =
            verify_slice_only_const_uses(lowered, live, &cand_lens, skipped, binding_hints);
        slice_u8_cands.retain(|k, _| {
            matches!(
                states.get(k),
                Some(SliceUseState::Active { uses, .. }) if *uses >= 1
            )
        });
        speed_u8_ta_cands.retain(|k, _| {
            matches!(
                states.get(k),
                Some(SliceUseState::Active { uses, .. }) if *uses >= 1
            )
        });
    }

    // 2. Compact ONLY the filtered `Stmt::Const` / `Stmt::Let` rows in parallel.
    let used_rt = AtomicBool::new(false);
    let tasks: Vec<(usize, ())> = compact_row_indices.into_iter().map(|i| (i, ())).collect();
    par_for_each_indexed_mut(lowered, tasks, |name, mut item, ()| {
        if !live.contains(name) {
            return;
        }
        if let Some(bytes) = slice_u8_cands.get(name.as_str()) {
            let init = CompactTablePlan::HexU8(bytes.clone()).into_expr();
            *item.decl.edit_mut() = Stmt::Const(name.as_str().to_owned(), init);
            *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), name);
            used_rt.store(true, Ordering::Relaxed);
            return;
        }
        if let Some(bytes) = speed_u8_ta_cands.get(name.as_str()) {
            let elems = bytes.iter().map(|&b| jsast::num(f64::from(b))).collect();
            let init = jsast::new(jsast::id("Uint8Array"), vec![jsast::array(elems)]);
            *item.decl.edit_mut() = Stmt::Const(name.as_str().to_owned(), init);
            *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), name);
            return;
        }
        if table.get(name).is_some_and(|t| {
            t.linkage.is_exported()
                || t.kind == ItemKind::Import
                || t.jir
                    .body()
                    .and_then(Body::as_static)
                    .is_some_and(|s| s.mutable)
        }) {
            return;
        }
        if exclusions.raw_tokens.contains(name.as_str()) || mutated_idents.contains(name.as_str()) {
            return;
        }
        if !can_compact_const_stmt(item.decl.as_stmt(), ecma_target, !uint8_shadowed) {
            return;
        }
        if item
            .decl
            .edit_if_changed(|decl| compact_const_stmt(decl, ecma_target, !uint8_shadowed))
        {
            *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), name);
            used_rt.store(true, Ordering::Relaxed);
        }
    });
    used_rt.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Immutable Small Slice-Backing Pool (`$sp_b` / `$sp_i`)
// ---------------------------------------------------------------------------

enum SliceCandidateElems {
    Bytes(Vec<u8>),
    Ints(Vec<i64>),
}

impl SliceCandidateElems {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(v) => v.len(),
            Self::Ints(v) => v.len(),
        }
    }
}

pub(super) struct SlicePoolOutcome {
    pub(super) added_any: bool,
    pub(super) used_rt_helper: bool,
    pub(super) mutated_rows: BTreeSet<usize>,
}

fn pick_fresh_pool_name<R: HoistRow>(
    base: &str,
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
    lowered: &[R],
    using_items: &[usize],
    binding_hints: Option<&super::BindingScanHints<'_>>,
) -> JsName {
    for suffix in 0usize.. {
        let candidate = if suffix == 0 {
            JsName::new(base.to_owned())
        } else {
            JsName::new(format!("{base}_{suffix}"))
        };
        if table.contains_key(&candidate) || defined.contains(&candidate) {
            continue;
        }
        let cand_str = candidate.as_str();
        let mut target_opt: Option<BTreeSet<String>> = None;
        let shadowed = using_items.iter().any(|&idx| {
            lowered[idx].entry().item().is_some_and(|item| {
                let bound_scan = item
                    .cached_scan()
                    .map(super::BoundScanRef::from_cached)
                    .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)));
                if let Some(scan) = bound_scan {
                    scan.bound_first_bytes.may_contain(cand_str)
                        && scan
                            .bound_idents
                            .binary_search_by(|b| b.as_str().cmp(cand_str))
                            .is_ok()
                } else {
                    let target =
                        target_opt.get_or_insert_with(|| BTreeSet::from([cand_str.to_owned()]));
                    !collect_bound_idents_in_set(item.decl, target).is_empty()
                }
            })
        });
        if !shadowed {
            return candidate;
        }
    }
    unreachable!("unbounded pool suffix search always finds a fresh name")
}

fn rewrite_pooled_slice_refs<R: HoistRow>(
    lowered: &mut [R],
    rewrites: &BTreeMap<String, (JsName, usize)>,
    using_items: &[usize],
) {
    let mut rw_map: LookupMap<&str, (&JsName, usize)> = LookupMap::with_capacity(rewrites.len());
    let mut first_bytes = FirstByteMask::default();
    for (k, (pool, off)) in rewrites {
        rw_map.insert(k.as_str(), (pool, *off));
        first_bytes.insert(k.as_str());
    }
    struct SlicePoolRewriter<'a> {
        rewrites: &'a LookupMap<&'a str, (&'a JsName, usize)>,
        first_bytes: FirstByteMask,
        changed: bool,
    }
    impl VisitMut for SlicePoolRewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Object(entries) = expr {
                if entries.len() == 3
                    && entries[0].0 == mires_jsast::ptr::BUF
                    && entries[1].0 == mires_jsast::ptr::OFF
                    && entries[2].0 == mires_jsast::ptr::LEN
                {
                    if let Expr::Ident(id) = &entries[0].1 {
                        if self.first_bytes.may_contain(id.as_str()) {
                            if let Some(&(pool_name, offset)) = self.rewrites.get(id.as_str()) {
                                entries[0].1 = Expr::Ident(pool_name.as_str().to_owned());
                                entries[1].1 = Expr::Num(offset as f64);
                                self.changed = true;
                                return;
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    let tasks: Vec<(usize, ())> = using_items.iter().map(|&idx| (idx, ())).collect();
    par_for_each_indexed_mut(lowered, tasks, |item_name, mut lowered_item, ()| {
        let changed = lowered_item.decl.edit_if_changed(|decl| {
            let mut rw = SlicePoolRewriter {
                rewrites: &rw_map,
                first_bytes,
                changed: false,
            };
            rw.visit_stmt_mut(decl);
            rw.changed
        });
        if changed {
            *lowered_item.refs =
                super::super::compile::refs_of(lowered_item.decl.as_stmt(), item_name);
        }
    });
}

/// Pools small (`1..=64` elements) immutable slice-backing `ItemKind::Const` arrays whose EVERY
/// use across the entire program is strictly `{ $b: <ident>, $o: 0, $l: <len> }`:
///
/// - Proven Rust `u8` backing arrays (`$msb$h*`, `>= 16` bindings) pack into one shared
///   `Uint8Array` pool (`const $sp_b = __rt.hex_u8("...")` or `new Uint8Array([...])`).
/// - All other small integer backing arrays (`>= 16` bindings) pack into one shared plain JS
///   `Array` pool (`const $sp_i = [...]`) in first-encounter use-order with sequence deduplication,
///   preserving exact `Array.isArray` and element semantics.
///
/// Disabled on chunked builds so chunk-specific constants are never pulled into the shared chunk.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass byte/int small slice pool builder with dedup and indexed ref rewriting"
)]
pub(super) fn pool_small_slice_consts<R: HoistRow>(
    lowered: &mut [R],
    state: &mut HoistProgramState<'_>,
    opts: &Opts,
    skipped: Option<&HoistSkippedSummary>,
    binding_hints: Option<&super::BindingScanHints<'_>>,
) -> SlicePoolOutcome {
    let table = &mut *state.table;
    let defined = &mut *state.defined;
    let live = &mut *state.live;
    let const_items = &mut *state.const_items;
    let exclusions = state.exclusions;
    let mutated_idents = state.mutated_idents;
    if super::super::is_chunked(opts, table) {
        return SlicePoolOutcome {
            added_any: false,
            used_rt_helper: false,
            mutated_rows: BTreeSet::new(),
        };
    }

    let mut cands: BTreeMap<String, SliceCandidateElems> = BTreeMap::new();
    for row in lowered.iter() {
        let entry = row.entry();
        let name = entry.name();
        let Some(item) = entry.item() else { continue };
        let Stmt::Const(decl_name, Expr::Array(elems)) = item.decl else {
            continue;
        };
        if decl_name != name.as_str()
            || elems.is_empty()
            || elems.len() > SLICE_POOL_MAX_ELEMS
            || !live.contains(name)
            || !defined.contains(name)
        {
            continue;
        }
        let Some(t_item) = table.get(name) else {
            continue;
        };
        if t_item.kind != ItemKind::Const
            || t_item.linkage.is_exported()
            || t_item.linkage.fixed_name().is_some()
            || !t_item.refs.is_empty()
            || exclusions.raw_tokens.contains(name.as_str())
            || mutated_idents.contains(name.as_str())
        {
            continue;
        }
        let is_proven_u8 = name
            .as_str()
            .starts_with(crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX);
        if is_proven_u8 {
            if let Some(bytes) = parse_u8_array_elems(elems) {
                cands.insert(name.as_str().to_owned(), SliceCandidateElems::Bytes(bytes));
            }
        } else {
            let mut ints = Vec::with_capacity(elems.len());
            let mut all_int = true;
            for elem in elems {
                if let Some(v) = elem.as_value().and_then(exact_int_lit) {
                    ints.push(v);
                } else {
                    all_int = false;
                    break;
                }
            }
            if all_int {
                cands.insert(name.as_str().to_owned(), SliceCandidateElems::Ints(ints));
            }
        }
    }
    if cands.len() < SLICE_POOL_MIN_BINDINGS {
        return SlicePoolOutcome {
            added_any: false,
            used_rt_helper: false,
            mutated_rows: BTreeSet::new(),
        };
    }

    disqualify_non_lowered_refs(table, lowered, live, |keep| {
        cands.retain(|k, _| keep(k));
    });
    if cands.len() < SLICE_POOL_MIN_BINDINGS {
        return SlicePoolOutcome {
            added_any: false,
            used_rt_helper: false,
            mutated_rows: BTreeSet::new(),
        };
    }

    let cand_lens: BTreeMap<String, usize> =
        cands.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let states = verify_slice_only_const_uses(lowered, live, &cand_lens, skipped, binding_hints);

    let mut byte_eligible: Vec<((usize, usize), String, Vec<u8>)> = Vec::new();
    let mut int_eligible: Vec<((usize, usize), String, Vec<i64>)> = Vec::new();
    for (name, elems) in cands {
        let Some(SliceUseState::Active {
            first_order: Some(order),
            uses,
        }) = states.get(&name)
        else {
            continue;
        };
        if *uses == 0 {
            continue;
        }
        match elems {
            SliceCandidateElems::Bytes(bytes) => byte_eligible.push((*order, name, bytes)),
            SliceCandidateElems::Ints(ints) => int_eligible.push((*order, name, ints)),
        }
    }

    let do_bytes = byte_eligible.len() >= SLICE_POOL_MIN_BINDINGS;
    let do_ints = int_eligible.len() >= SLICE_POOL_MIN_BINDINGS;
    if !do_bytes && !do_ints {
        return SlicePoolOutcome {
            added_any: false,
            used_rt_helper: false,
            mutated_rows: BTreeSet::new(),
        };
    }

    let mut pooled_names: LookupSet<&str> =
        LookupSet::with_capacity(byte_eligible.len() + int_eligible.len());
    let mut pooled_first_bytes = FirstByteMask::default();
    if do_bytes {
        for (_, name, _) in &byte_eligible {
            pooled_names.insert(name.as_str());
            pooled_first_bytes.insert(name.as_str());
        }
    }
    if do_ints {
        for (_, name, _) in &int_eligible {
            pooled_names.insert(name.as_str());
            pooled_first_bytes.insert(name.as_str());
        }
    }
    let mut using_items: Vec<usize> = Vec::new();
    let mut rewrite_indices: Vec<usize> = Vec::new();
    for (idx, row) in lowered.iter().enumerate() {
        let entry = row.entry();
        if pooled_first_bytes.may_contain(entry.name().as_str())
            && pooled_names.contains(entry.name().as_str())
        {
            continue;
        }
        let Some(item) = entry.item() else { continue };
        if item.refs.iter().any(|r| {
            pooled_first_bytes.may_contain(r.as_str()) && pooled_names.contains(r.as_str())
        }) {
            rewrite_indices.push(idx);
            if live.contains(entry.name()) {
                using_items.push(idx);
            }
        }
    }
    drop(pooled_names);

    let mut rewrites: BTreeMap<String, (JsName, usize)> = BTreeMap::new();
    let mut synthesized_pools: Vec<LinkItem> = Vec::new();
    let mut used_rt_helper = false;

    if do_bytes {
        byte_eligible.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let pool_name = pick_fresh_pool_name(
            "$sp_b",
            table,
            defined,
            lowered,
            &using_items,
            binding_hints,
        );
        let mut buf: Vec<u8> = Vec::new();
        let mut dedup: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        for (_, name, bytes) in byte_eligible {
            let off = if let Some(&existing_off) = dedup.get(&bytes) {
                existing_off
            } else {
                let start = buf.len();
                buf.extend_from_slice(&bytes);
                dedup.insert(bytes, start);
                start
            };
            rewrites.insert(name, (pool_name.clone(), off));
        }
        let plain_ta_len = plain_u8_typed_array_len(&buf);
        let hex_len = rt_unary_str_call_overhead(ShimHelper::HexU8) + buf.len() * 2;
        let init_expr = if hex_len < plain_ta_len || defined.contains("Uint8Array") {
            used_rt_helper = true;
            CompactTablePlan::HexU8(buf).into_expr()
        } else {
            jsast::new(
                jsast::id("Uint8Array"),
                vec![jsast::array(
                    buf.into_iter().map(|b| Expr::Num(f64::from(b))).collect(),
                )],
            )
        };
        let decl = jsast::const_(pool_name.as_str(), init_expr);
        let item = build_synthesized_link_item_for(
            pool_name.clone(),
            ItemKind::Const,
            decl,
            "pooled immutable byte slice backing array",
            opts,
        );
        defined.insert(pool_name.clone());
        live.insert(pool_name.clone());
        const_items.insert(pool_name.as_str().to_owned());
        synthesized_pools.push(item);
    }

    if do_ints {
        int_eligible.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let pool_name = pick_fresh_pool_name(
            "$sp_i",
            table,
            defined,
            lowered,
            &using_items,
            binding_hints,
        );
        let mut buf: Vec<i64> = Vec::new();
        let mut dedup: BTreeMap<Vec<i64>, usize> = BTreeMap::new();
        for (_, name, ints) in int_eligible {
            let off = if let Some(&existing_off) = dedup.get(&ints) {
                existing_off
            } else {
                let start = buf.len();
                buf.extend_from_slice(&ints);
                dedup.insert(ints, start);
                start
            };
            rewrites.insert(name, (pool_name.clone(), off));
        }
        let init_expr = jsast::array(buf.into_iter().map(|v| Expr::Num(v as f64)).collect());
        let decl = jsast::const_(pool_name.as_str(), init_expr);
        let item = build_synthesized_link_item_for(
            pool_name.clone(),
            ItemKind::Const,
            decl,
            "pooled immutable integer slice backing array",
            opts,
        );
        defined.insert(pool_name.clone());
        live.insert(pool_name.clone());
        const_items.insert(pool_name.as_str().to_owned());
        synthesized_pools.push(item);
    }

    // Rewrite every `{ $b: <cand>, $o: 0, $l: <len> }` -> `{ $b: <pool>, $o: <offset>, $l: <len> }`
    // only across the `rewrite_indices` collected above.
    rewrite_pooled_slice_refs(lowered, &rewrites, &rewrite_indices);

    for pool_item in synthesized_pools {
        table.insert(pool_item.name.clone(), pool_item);
    }
    for dead_name in rewrites.keys() {
        let js_name = JsName::new(dead_name.clone());
        table.remove(&js_name);
        defined.remove(&js_name);
        live.remove(&js_name);
        const_items.remove(dead_name);
    }

    SlicePoolOutcome {
        added_any: true,
        used_rt_helper,
        mutated_rows: using_items.into_iter().collect(),
    }
}

// ---------------------------------------------------------------------------
// Pass 5: Known Immutable TypedArray Guard Folding
// ---------------------------------------------------------------------------

fn known_ta_ctor_name(name: &str) -> Option<&'static str> {
    match name {
        "Uint8Array" => Some("Uint8Array"),
        "Int8Array" => Some("Int8Array"),
        "Uint16Array" => Some("Uint16Array"),
        "Int16Array" => Some("Int16Array"),
        "Uint32Array" => Some("Uint32Array"),
        "Int32Array" => Some("Int32Array"),
        "Float32Array" => Some("Float32Array"),
        "Float64Array" => Some("Float64Array"),
        "BigInt64Array" => Some("BigInt64Array"),
        "BigUint64Array" => Some("BigUint64Array"),
        "Uint8ClampedArray" => Some("Uint8ClampedArray"),
        _ => None,
    }
}

fn parse_exact_typed_array_init(
    expr: &Expr,
    defined: &BTreeSet<JsName>,
) -> Option<(&'static str, usize)> {
    match expr {
        Expr::New(callee, args) => {
            let Expr::Ident(ctor_id) = callee.as_ref() else {
                return None;
            };
            let ctor = known_ta_ctor_name(ctor_id)?;
            if defined.contains(ctor) {
                return None;
            }
            match args.as_slice() {
                [ArgOrElem::Value(Expr::Array(elems))]
                    if elems.iter().all(|e| e.as_value().is_some()) =>
                {
                    Some((ctor, elems.len()))
                }
                [ArgOrElem::Value(Expr::Num(n))]
                    if n.is_finite()
                        && *n >= 0.0
                        && n.fract() == 0.0
                        && *n <= f64::from(u32::MAX) =>
                {
                    Some((ctor, *n as usize))
                }
                _ => None,
            }
        }
        Expr::Call(callee, args) => {
            if defined.contains("Uint8Array") {
                return None;
            }
            let Expr::Member(obj, prop) = callee.as_ref() else {
                return None;
            };
            if !matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt")
                || prop != ShimHelper::HexU8.name()
            {
                return None;
            }
            let [ArgOrElem::Value(Expr::Str(hex))] = args.as_slice() else {
                return None;
            };
            (hex.len() % 2 == 0).then_some(("Uint8Array", hex.len() / 2))
        }
        _ => None,
    }
}

fn collect_written_and_closure_written_stmts(
    stmts: &[Stmt],
    written: &mut BTreeSet<String>,
    closure_written: &mut BTreeSet<String>,
) {
    struct Scan<'a> {
        written: &'a mut BTreeSet<String>,
        closure_written: &'a mut BTreeSet<String>,
        in_closure: bool,
    }
    impl Scan<'_> {
        fn record(&mut self, name: &str) {
            self.written.insert(name.to_owned());
            if self.in_closure {
                self.closure_written.insert(name.to_owned());
            }
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.record(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.record(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.record(binding),
                Stmt::FunctionDecl { name, params, body } => {
                    self.record(name);
                    let prev = self.in_closure;
                    self.in_closure = true;
                    for p in params {
                        self.record(p);
                    }
                    self.visit_stmts(body);
                    self.in_closure = prev;
                    return;
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Assign(AssignTarget::Ident(n), _)
                | Expr::CompoundAssign(_, AssignTarget::Ident(n), _) => {
                    self.record(n);
                }
                Expr::Arrow(params, body) => {
                    let prev = self.in_closure;
                    self.in_closure = true;
                    for p in params {
                        self.record(p);
                    }
                    match body {
                        jsast::ArrowBody::Expr(e) => self.visit_expr(e),
                        jsast::ArrowBody::Block(b) => self.visit_stmts(b),
                    }
                    self.in_closure = prev;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    Scan {
        written,
        closure_written,
        in_closure: false,
    }
    .visit_stmts(stmts);
}

fn collect_written_idents_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    let mut dummy = BTreeSet::new();
    let stmt = Stmt::ExprStmt(expr.clone());
    collect_written_and_closure_written_stmts(std::slice::from_ref(&stmt), out, &mut dummy);
}

fn stmts_have_raw(stmts: &[Stmt]) -> bool {
    struct RawScan {
        found: bool,
    }
    impl Visit for RawScan {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if matches!(expr, Expr::Raw(_)) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = RawScan { found: false };
    scan.visit_stmts(stmts);
    scan.found
}

fn is_known_bool_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Bool(_) => true,
        Expr::Unary(UnOp::Not, _) => true,
        Expr::Binary(
            BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::Instanceof,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            is_known_bool_expr(l) && is_known_bool_expr(r)
        }
        Expr::Call(callee, _) => matches!(
            callee.as_ref(),
            Expr::Member(obj, prop)
                if (matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer") && prop == "isView")
                    || (matches!(obj.as_ref(), Expr::Ident(b) if b == "Array") && prop == "isArray")
        ),
        _ => false,
    }
}

fn intersect_ta_maps(
    a: &BTreeMap<String, (&'static str, usize)>,
    b: &BTreeMap<String, (&'static str, usize)>,
) -> BTreeMap<String, (&'static str, usize)> {
    let mut out = BTreeMap::new();
    for (k, v) in a {
        if b.get(k) == Some(v) {
            out.insert(k.clone(), *v);
        }
    }
    out
}

enum BoundIdentsRef<'a> {
    SortedSlice(&'a [String]),
    OwnedSet(BTreeSet<String>),
}

impl BoundIdentsRef<'_> {
    #[inline]
    fn contains(&self, id: &str) -> bool {
        match self {
            Self::SortedSlice(slice) => slice.binary_search_by(|s| s.as_str().cmp(id)).is_ok(),
            Self::OwnedSet(set) => set.contains(id),
        }
    }
}

struct KnownTaGuardFolder<'a> {
    known_tas: &'a LookupMap<&'a str, (&'static str, usize)>,
    defined: &'a BTreeSet<JsName>,
    bound: &'a BoundIdentsRef<'a>,
    closure_written: &'a BTreeSet<String>,
    local_ta: BTreeMap<String, (&'static str, usize)>,
    changed: bool,
}

impl KnownTaGuardFolder<'_> {
    fn lookup_ta(&self, id: &str) -> Option<(&'static str, usize)> {
        if self.bound.contains(id) {
            self.local_ta.get(id).copied()
        } else {
            self.known_tas.get(id).copied()
        }
    }

    fn unshadowed_ta_ctor(&self, id: &str) -> Option<&'static str> {
        let ctor = known_ta_ctor_name(id)?;
        (!self.defined.contains(ctor) && !self.bound.contains(ctor)).then_some(ctor)
    }

    fn const_num_value(&self, expr: &Expr) -> Option<f64> {
        match expr {
            Expr::Num(n) if n.is_finite() => Some(*n),
            Expr::Member(obj, prop) if prop == "length" => {
                let Expr::Ident(id) = obj.as_ref() else {
                    return None;
                };
                let (_, len) = self.lookup_ta(id)?;
                // All JS TypedArray lengths fit losslessly in f64 (< 2^53).
                (len < (1usize << 53)).then_some(len as f64)
            }
            _ => None,
        }
    }

    fn update_local_binding(&mut self, dst: &str, rhs: &Expr) {
        if self.bound.contains(dst) && !self.closure_written.contains(dst) {
            if let Expr::Ident(src) = rhs {
                if let Some(info) = self.lookup_ta(src) {
                    self.local_ta.insert(dst.to_owned(), info);
                    return;
                }
            }
        }
        self.local_ta.remove(dst);
    }

    fn fold_expr(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Arrow(..) => (),
            Expr::Assign(AssignTarget::Ident(dst), rhs) => {
                self.fold_expr(rhs);
                let dst_name = dst.clone();
                self.update_local_binding(&dst_name, rhs);
            }
            Expr::Assign(lhs, rhs) => {
                self.fold_assign_target(lhs);
                self.fold_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.fold_assign_target(lhs);
                self.fold_expr(rhs);
                if let AssignTarget::Ident(dst) = lhs {
                    self.local_ta.remove(dst.as_str());
                }
            }
            Expr::Seq(arms) => {
                for arm in arms.iter_mut() {
                    self.fold_expr(arm);
                }
                let last_idx = arms.len().saturating_sub(1);
                let mut kept = Vec::with_capacity(arms.len());
                for (idx, arm) in arms.drain(..).enumerate() {
                    let is_noop_self_assign = matches!(
                        &arm,
                        Expr::Assign(AssignTarget::Ident(d), rhs)
                            if matches!(rhs.as_ref(), Expr::Ident(s) if s == d)
                                && self.local_ta.contains_key(d.as_str())
                    );
                    if is_noop_self_assign && idx < last_idx {
                        self.changed = true;
                        continue;
                    }
                    if is_noop_self_assign && idx == last_idx {
                        if let Expr::Assign(AssignTarget::Ident(d), _) = arm {
                            self.changed = true;
                            kept.push(Expr::Ident(d));
                            continue;
                        }
                    }
                    kept.push(arm);
                }
                if kept.len() == 1 {
                    *expr = kept.pop().expect("single seq arm");
                    self.changed = true;
                } else {
                    *arms = kept;
                }
            }
            Expr::Cond(cond, then_e, else_e) => {
                self.fold_expr(cond);
                if let Expr::Bool(b) = cond.as_ref() {
                    let taken = if *b {
                        std::mem::replace(then_e.as_mut(), Expr::Undefined)
                    } else {
                        std::mem::replace(else_e.as_mut(), Expr::Undefined)
                    };
                    *expr = taken;
                    self.changed = true;
                    self.fold_expr(expr);
                    return;
                }
                let before = self.local_ta.clone();
                self.fold_expr(then_e);
                let then_ta = std::mem::replace(&mut self.local_ta, before);
                self.fold_expr(else_e);
                self.local_ta = intersect_ta_maps(&then_ta, &self.local_ta);
            }
            Expr::Binary(BinOp::And, lhs, rhs) => {
                self.fold_expr(lhs);
                match lhs.as_ref() {
                    Expr::Bool(true) => {
                        let taken = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                        *expr = taken;
                        self.changed = true;
                        self.fold_expr(expr);
                        return;
                    }
                    Expr::Bool(false) => {
                        *expr = Expr::Bool(false);
                        self.changed = true;
                        return;
                    }
                    _ => {}
                }
                let before = self.local_ta.clone();
                self.fold_expr(rhs);
                self.local_ta = intersect_ta_maps(&before, &self.local_ta);
                if matches!(rhs.as_ref(), Expr::Bool(true)) && is_known_bool_expr(lhs) {
                    let taken = std::mem::replace(lhs.as_mut(), Expr::Undefined);
                    *expr = taken;
                    self.changed = true;
                }
            }
            Expr::Binary(BinOp::Or, lhs, rhs) => {
                self.fold_expr(lhs);
                match lhs.as_ref() {
                    Expr::Bool(true) => {
                        *expr = Expr::Bool(true);
                        self.changed = true;
                        return;
                    }
                    Expr::Bool(false) => {
                        let taken = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                        *expr = taken;
                        self.changed = true;
                        self.fold_expr(expr);
                        return;
                    }
                    _ => {}
                }
                let before = self.local_ta.clone();
                self.fold_expr(rhs);
                self.local_ta = intersect_ta_maps(&before, &self.local_ta);
                if matches!(rhs.as_ref(), Expr::Bool(false)) && is_known_bool_expr(lhs) {
                    let taken = std::mem::replace(lhs.as_mut(), Expr::Undefined);
                    *expr = taken;
                    self.changed = true;
                }
            }
            Expr::Unary(op, inner) => {
                self.fold_expr(inner);
                if *op == UnOp::Not {
                    if let Expr::Bool(b) = inner.as_ref() {
                        *expr = Expr::Bool(!*b);
                        self.changed = true;
                    }
                }
            }
            Expr::Binary(op, lhs, rhs) => {
                self.fold_expr(lhs);
                self.fold_expr(rhs);
                let op = *op;
                if let Some(folded) = self.try_fold_binary(op, lhs, rhs) {
                    *expr = folded;
                    self.changed = true;
                }
            }
            Expr::Call(callee, args) => {
                self.fold_expr(callee);
                for arg in args.iter_mut() {
                    self.fold_expr(arg.expr_mut());
                }
                if let Expr::Member(obj, prop) = callee.as_ref() {
                    if prop == "isView"
                        && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                    {
                        if let [ArgOrElem::Value(Expr::Ident(id))] = args.as_slice() {
                            if self.lookup_ta(id).is_some() {
                                *expr = Expr::Bool(true);
                                self.changed = true;
                            }
                        }
                    }
                }
            }
            Expr::New(callee, args) => {
                self.fold_expr(callee);
                for arg in args.iter_mut() {
                    self.fold_expr(arg.expr_mut());
                }
            }
            Expr::Member(obj, _) => {
                self.fold_expr(obj);
            }
            Expr::Index(obj, key) => {
                self.fold_expr(obj);
                self.fold_expr(key);
            }
            Expr::Array(elems) => {
                for elem in elems.iter_mut() {
                    self.fold_expr(elem.expr_mut());
                }
            }
            Expr::Object(entries) => {
                for (_, val) in entries.iter_mut() {
                    self.fold_expr(val);
                }
            }
            Expr::Ident(_)
            | Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Raw(_) => (),
        }
    }

    fn try_fold_binary(&self, op: BinOp, lhs: &Expr, rhs: &Expr) -> Option<Expr> {
        let is_eq = matches!(op, BinOp::StrictEq | BinOp::Eq);
        let is_ne = matches!(op, BinOp::StrictNe | BinOp::Ne);
        if is_eq || is_ne {
            let ctor_pair = |a: &Expr, b: &Expr| -> Option<(&'static str, &'static str)> {
                let Expr::Member(obj, prop) = a else {
                    return None;
                };
                if prop != "constructor" {
                    return None;
                }
                let Expr::Ident(id) = obj.as_ref() else {
                    return None;
                };
                let (actual, _) = self.lookup_ta(id)?;
                let Expr::Ident(ctor_id) = b else {
                    return None;
                };
                let expected = self.unshadowed_ta_ctor(ctor_id)?;
                Some((actual, expected))
            };
            if let Some((actual, expected)) = ctor_pair(lhs, rhs).or_else(|| ctor_pair(rhs, lhs)) {
                let eq = actual == expected;
                return Some(Expr::Bool(if is_eq { eq } else { !eq }));
            }

            let is_typeof_num = |a: &Expr, b: &Expr| -> bool {
                matches!(
                    a,
                    Expr::Unary(UnOp::TypeOf, inner) if matches!(inner.as_ref(), Expr::Num(_))
                ) && matches!(b, Expr::Str(s) if s == "number")
            };
            if is_typeof_num(lhs, rhs) || is_typeof_num(rhs, lhs) {
                return Some(Expr::Bool(is_eq));
            }
        }

        if matches!(
            op,
            BinOp::StrictEq
                | BinOp::Eq
                | BinOp::StrictNe
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
        ) {
            let has_ta_len = matches!(lhs, Expr::Member(_, p) if p == "length")
                || matches!(rhs, Expr::Member(_, p) if p == "length");
            if has_ta_len {
                if let (Some(a), Some(b)) = (self.const_num_value(lhs), self.const_num_value(rhs)) {
                    let res = match op {
                        BinOp::StrictEq | BinOp::Eq => a == b,
                        BinOp::StrictNe | BinOp::Ne => a != b,
                        BinOp::Lt => a < b,
                        BinOp::Le => a <= b,
                        BinOp::Gt => a > b,
                        BinOp::Ge => a >= b,
                        _ => unreachable!(),
                    };
                    return Some(Expr::Bool(res));
                }
            }
        }
        None
    }

    fn fold_assign_target(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => self.fold_expr(obj),
            AssignTarget::Index(obj, idx) => {
                self.fold_expr(obj);
                self.fold_expr(idx);
            }
        }
    }

    fn fold_stmts(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0usize;
        while i < stmts.len() {
            let mut drop_stmt = false;
            match &mut stmts[i] {
                Stmt::FunctionDecl { .. }
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::Let(dst, None) => {
                    self.local_ta.remove(dst.as_str());
                }
                Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs) => {
                    self.fold_expr(rhs);
                    let dst_name = dst.clone();
                    self.update_local_binding(&dst_name, rhs);
                }
                Stmt::Lets(decls) => {
                    for (dst, init) in decls.iter_mut() {
                        if let Some(rhs) = init {
                            self.fold_expr(rhs);
                            let dst_name = dst.clone();
                            self.update_local_binding(&dst_name, rhs);
                        } else {
                            self.local_ta.remove(dst.as_str());
                        }
                    }
                }
                Stmt::ExprStmt(e) => {
                    self.fold_expr(e);
                    if matches!(
                        e,
                        Expr::Assign(AssignTarget::Ident(d), rhs)
                            if matches!(rhs.as_ref(), Expr::Ident(s) if s == d)
                                && self.local_ta.contains_key(d.as_str())
                    ) {
                        drop_stmt = true;
                        self.changed = true;
                    }
                }
                Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                    self.fold_expr(e);
                    self.local_ta.clear();
                }
                Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {
                    self.local_ta.clear();
                }
                Stmt::Block(b) => self.fold_stmts(b),
                Stmt::If(cond, tb, eb) => {
                    let prev_changed = self.changed;
                    self.fold_expr(cond);
                    if self.changed != prev_changed {
                        if let Expr::Bool(b) = cond {
                            let taken = if *b {
                                std::mem::take(tb)
                            } else {
                                eb.take().unwrap_or_default()
                            };
                            stmts[i] = Stmt::Block(taken);
                            continue;
                        }
                    }
                    let before = self.local_ta.clone();
                    self.fold_stmts(tb);
                    let then_ta = std::mem::replace(&mut self.local_ta, before.clone());
                    if let Some(else_b) = eb {
                        self.fold_stmts(else_b);
                        self.local_ta = intersect_ta_maps(&then_ta, &self.local_ta);
                    } else {
                        self.local_ta = intersect_ta_maps(&then_ta, &before);
                    }
                }
                Stmt::While(cond, body) => {
                    let mut written = BTreeSet::new();
                    let mut dummy = BTreeSet::new();
                    collect_written_idents_expr(cond, &mut written);
                    collect_written_and_closure_written_stmts(body, &mut written, &mut dummy);
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                    self.fold_expr(cond);
                    self.fold_stmts(body);
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                }
                Stmt::LoopForever(body) => {
                    let mut written = BTreeSet::new();
                    let mut dummy = BTreeSet::new();
                    collect_written_and_closure_written_stmts(body, &mut written, &mut dummy);
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                    self.fold_stmts(body);
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                }
                Stmt::Switch(disc, cases) => {
                    self.fold_expr(disc);
                    let mut written = BTreeSet::new();
                    let mut dummy = BTreeSet::new();
                    for case in cases.iter() {
                        for t in case.tests() {
                            collect_written_idents_expr(t, &mut written);
                        }
                        collect_written_and_closure_written_stmts(
                            case.body(),
                            &mut written,
                            &mut dummy,
                        );
                    }
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                    let before = self.local_ta.clone();
                    for case in cases.iter_mut() {
                        self.local_ta = before.clone();
                        for t in case.tests_mut() {
                            self.fold_expr(t);
                        }
                        self.fold_stmts(case.body_mut());
                    }
                    self.local_ta = before;
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    let mut written = BTreeSet::new();
                    let mut dummy = BTreeSet::new();
                    collect_written_and_closure_written_stmts(body, &mut written, &mut dummy);
                    let mut handler_written = BTreeSet::new();
                    collect_written_and_closure_written_stmts(
                        handler,
                        &mut handler_written,
                        &mut dummy,
                    );
                    let before = self.local_ta.clone();
                    self.fold_stmts(body);
                    self.local_ta = before;
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                    self.local_ta.remove(binding.as_str());
                    self.fold_stmts(handler);
                    for name in &handler_written {
                        self.local_ta.remove(name);
                    }
                }
                Stmt::Labeled(_, inner) => {
                    let mut written = BTreeSet::new();
                    let mut dummy = BTreeSet::new();
                    collect_written_and_closure_written_stmts(
                        std::slice::from_ref(inner.as_ref()),
                        &mut written,
                        &mut dummy,
                    );
                    let mut single = vec![std::mem::replace(
                        inner.as_mut(),
                        Stmt::Comment(String::new()),
                    )];
                    self.fold_stmts(&mut single);
                    *inner.as_mut() = single.pop().unwrap_or_else(|| Stmt::Block(Vec::new()));
                    // A labeled `break` inside `inner` can bypass trailing writes or exit early
                    // with a different binding, so clear any local written inside `inner`.
                    for name in &written {
                        self.local_ta.remove(name);
                    }
                }
            }
            if drop_stmt {
                stmts.remove(i);
            } else {
                i += 1;
            }
        }
    }
}

/// Read-only pre-check matching every AST construct that [`KnownTaGuardFolder`] can ever
/// simplify (`ArrayBuffer.isView`, `.constructor`, `.length`, `typeof`, boolean literals,
/// 1-element sequence expressions, or self-assignments), allowing untouched functions to skip
/// cloning their CoW `Arc<Stmt>` declaration completely.
fn stmts_may_fold_ta_guard(stmts: &[Stmt]) -> bool {
    struct V {
        found: bool,
    }
    impl jsast::Visit for V {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            match expr {
                Expr::Bool(_) | Expr::Unary(UnOp::TypeOf, _) => {
                    self.found = true;
                    return;
                }
                Expr::Member(_, prop)
                    if matches!(prop.as_str(), "isView" | "constructor" | "length") =>
                {
                    self.found = true;
                    return;
                }
                Expr::Seq(arms) if arms.len() == 1 => {
                    self.found = true;
                    return;
                }
                Expr::Assign(AssignTarget::Ident(d), rhs) if matches!(rhs.as_ref(), Expr::Ident(s) if s == d) =>
                {
                    self.found = true;
                    return;
                }
                Expr::Arrow(..) => return,
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut v = V { found: false };
    for s in stmts {
        jsast::Visit::visit_stmt(&mut v, s);
        if v.found {
            return true;
        }
    }
    false
}

/// Pass 5: Eliminates redundant runtime `ArrayBuffer.isView(x) && x.constructor === <TA>` and
/// exact-length checks over immutable, non-exported top-level `TypedArray` bindings (such as
/// readonly static `Uint8Array` LUTs compacted via `__rt.hex_u8` or `new Uint8Array([...])`) and
/// their flow-sensitive local aliases.
pub(super) fn fold_known_typed_array_guards<R: HoistRow>(
    lowered: &mut [R],
    state: &HoistProgramState<'_>,
    binding_hints: Option<&BindingScanHints<'_>>,
) {
    let table = &*state.table;
    let defined = &*state.defined;
    let live = &*state.live;
    let exclusions = state.exclusions;
    let mutated_idents = state.mutated_idents;
    if defined.contains("ArrayBuffer") {
        return;
    }

    let mut known_tas_owned: Vec<(String, (&'static str, usize))> = Vec::new();
    for row in lowered.iter() {
        let entry = row.entry();
        let name = entry.name();
        let Some(item) = entry.item() else { continue };
        let init = match item.decl {
            Stmt::Const(n, init) | Stmt::Let(n, Some(init)) if n == name.as_str() => init,
            _ => continue,
        };
        if !live.contains(name) {
            continue;
        }
        if table.get(name).is_some_and(|t| {
            t.linkage.is_exported()
                || matches!(t.kind, ItemKind::Fn | ItemKind::Import | ItemKind::Alloc)
                || t.jir
                    .body()
                    .and_then(Body::as_static)
                    .is_some_and(|s| s.mutable)
        }) {
            continue;
        }
        if exclusions.raw_tokens.contains(name.as_str()) || mutated_idents.contains(name.as_str()) {
            continue;
        }
        if let Some(info) = parse_exact_typed_array_init(init, defined) {
            known_tas_owned.push((name.as_str().to_owned(), info));
        }
    }
    if known_tas_owned.is_empty() {
        return;
    }
    let mut known_tas: LookupMap<&str, (&'static str, usize)> =
        LookupMap::with_capacity(known_tas_owned.len());
    let mut known_first_bytes = FirstByteMask::default();
    for (name, info) in &known_tas_owned {
        known_tas.insert(name.as_str(), *info);
        known_first_bytes.insert(name.as_str());
    }

    let chunks = par_chunks(lowered.len());
    let tasks: Vec<(usize, Option<BTreeSet<String>>)> = crate::par::map(&chunks, |range| {
        let mut out = Vec::new();
        for idx in range.clone() {
            let entry = lowered[idx].entry();
            let item_name = entry.name();
            if !live.contains(item_name) {
                continue;
            }
            let Some(item) = entry.item() else { continue };
            if !item.refs.iter().any(|r| {
                known_first_bytes.may_contain(r.as_str()) && known_tas.contains_key(r.as_str())
            }) {
                continue;
            }
            let Stmt::FunctionDecl {
                name: fn_name,
                params,
                body,
            } = item.decl
            else {
                continue;
            };
            if stmts_have_raw(body) || !stmts_may_fold_ta_guard(body) {
                continue;
            }
            if let Some(scan) = item
                .cached_scan()
                .map(super::BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)))
            {
                if scan.bound_first_bytes.may_contain("ArrayBuffer")
                    && scan
                        .bound_idents
                        .binary_search_by(|b| b.as_str().cmp("ArrayBuffer"))
                        .is_ok()
                {
                    continue;
                }
                // `None` signals reuse of `binding_hints` / `cached_scan` sorted slice directly
                // inside `par_for_each_indexed_mut` without cloning into a `BTreeSet<String>`.
                out.push((idx, None));
            } else {
                let bound = collect_bound_idents(fn_name, params, body);
                if bound.contains("ArrayBuffer") {
                    continue;
                }
                out.push((idx, Some(bound)));
            }
        }
        out
    })
    .into_iter()
    .flatten()
    .collect();

    if tasks.is_empty() {
        return;
    }

    struct GuardRewriteTask {
        idx: usize,
        bound_opt: Option<BTreeSet<String>>,
    }
    let task_indices: Vec<(usize, GuardRewriteTask)> = tasks
        .into_iter()
        .map(|(idx, bound_opt)| (idx, GuardRewriteTask { idx, bound_opt }))
        .collect();
    super::par_for_each_indexed_mut(
        lowered,
        task_indices,
        |item_name, mut item, GuardRewriteTask { idx, bound_opt }| {
            let bound_ref = match bound_opt {
                Some(set) => BoundIdentsRef::OwnedSet(set),
                None => {
                    let slice = binding_hints
                        .and_then(|h| h.bound_scan_for(idx))
                        .map(|s| s.bound_idents);
                    match slice {
                        Some(s) => BoundIdentsRef::SortedSlice(s),
                        None => match item.decl.as_stmt() {
                            Stmt::FunctionDecl {
                                name: fn_name,
                                params,
                                body,
                            } => BoundIdentsRef::OwnedSet(collect_bound_idents(
                                fn_name, params, body,
                            )),
                            _ => return,
                        },
                    }
                }
            };
            let changed = item.decl.edit_if_changed(|decl| {
                let Stmt::FunctionDecl { body, .. } = decl else {
                    return false;
                };
                let mut all_written = BTreeSet::new();
                let mut closure_written = BTreeSet::new();
                collect_written_and_closure_written_stmts(
                    body,
                    &mut all_written,
                    &mut closure_written,
                );
                let mut folder = KnownTaGuardFolder {
                    known_tas: &known_tas,
                    defined,
                    bound: &bound_ref,
                    closure_written: &closure_written,
                    local_ta: BTreeMap::new(),
                    changed: false,
                };
                folder.fold_stmts(body);
                folder.changed
            });
            if changed {
                *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), item_name);
            }
        },
    );
}
