//! Post-lowering AST constant hoisting and unreachable-throw outlining.
//!
//! Runs after Phase C lowering when `opts.is_optimized()`:
//! - Single-assignment read-only scalar array lookup tables (`len >= 2`, at any statement depth
//!   including inside loops/branches) are hoisted to module-level `const` items and wrapped in
//!   TypedArrays where numeric.
//! - `Location` literals (`{ filename, line, col }`), inline scalar array indexing literals
//!   (`[...][i]`), inline `new Uint8Array([...])[i]` LUTs, and capture-free `() => <const>`
//!   factories are hoisted to module `const`s.
//! - Repeated `throw __rt.abort_error(new Error("rustc_codegen_js: entered unreachable code"))`
//!   statements (`>= 2` occurrences) are outlined into a shared zero-argument helper function.

mod bigint_props;
mod bstr_const;
mod exclusions;
mod tables;
mod tag_encode;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jsast::{self, walk_expr, walk_stmt, ArgOrElem, ArrowBody, Expr, Stmt, Visit};
use crate::lower::js::ast_util;
use crate::lower::LoweredItem;
use crate::opt::OptStats;
use crate::opts::{EcmaTarget, Opts};
use crate::sourcemap::item_map;

pub(super) use bstr_const::{
    collect_ascii_const_names, rewrite_bstr_location_const_item, synthesize_bstr_const_item,
};

use self::bigint_props::{fold_readonly_bigint_tables, split_bigint_props};
use self::exclusions::collect_program_exclusions;
use self::tables::{
    collect_bound_idents, collect_declared_locals, collect_potential_table_locals, decl_binds_any,
    exact_int_lit, find_read_only_local_init, is_pure_scalar_lit, is_scalar_array_lit,
    strip_hoisted_table_stmts, upgrade_readonly_static_int_arrays, wrap_typed_num_array, ConstEnv,
    ReadOnlyKind,
};
use self::tag_encode::encode_internal_tags;

pub(super) type LoweredRow = (
    JsName,
    Result<LoweredItem, Decline>,
    OptStats,
    Option<String>,
);

/// Borrowed read-only view over one entry in the lowered-item slice passed to [`run`].
#[derive(Clone, Copy)]
pub(super) struct LoweredEntry<'a> {
    pub(super) name: &'a JsName,
    pub(super) outcome: &'a Result<LoweredItem, Decline>,
}

impl<'a> LoweredEntry<'a> {
    pub(super) fn from_row(row: &'a LoweredRow) -> Self {
        Self {
            name: &row.0,
            outcome: &row.1,
        }
    }

    pub(super) fn item(self) -> Option<&'a LoweredItem> {
        self.outcome.as_ref().ok()
    }
}

/// Borrowed mutable view over one entry in the lowered-item slice passed to [`run`].
pub(super) struct LoweredEntryMut<'a> {
    pub(super) name: &'a JsName,
    pub(super) outcome: &'a mut Result<LoweredItem, Decline>,
}

impl<'a> LoweredEntryMut<'a> {
    pub(super) fn from_row(row: &'a mut LoweredRow) -> Self {
        Self {
            name: &row.0,
            outcome: &mut row.1,
        }
    }

    pub(super) fn item_mut(&mut self) -> Option<&mut LoweredItem> {
        self.outcome.as_mut().ok()
    }
}

/// Runs `f` in parallel across every successfully lowered item in `lowered`.
pub(super) fn par_for_each_lowered_mut<F>(lowered: &mut [LoweredRow], f: F)
where
    F: Fn(&JsName, &mut LoweredItem) + Sync,
{
    crate::par::for_each_mut(lowered, |row| {
        let mut entry = LoweredEntryMut::from_row(row);
        let name = entry.name;
        if let Some(item) = entry.item_mut() {
            f(name, item);
        }
    });
}

/// State machine for a single-declaration local binding analyzed across a function body.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum LocalBindingState<T> {
    /// Declared once (`let x;`), not yet bound to a validated value.
    Declared,
    /// Declared once and observed in a verified read before its binding in AST order.
    DeclaredRead,
    /// Declared once and bound to `T`, with no verified read observed yet.
    Bound(T),
    /// Declared once, bound to `T`, and observed in at least one verified read.
    VerifiedRead(T),
    /// Violated single-declaration, value, shadowing, or read-only invariants.
    Disqualified,
}

impl<T> LocalBindingState<T> {
    pub(super) const fn is_disqualified(&self) -> bool {
        matches!(self, Self::Disqualified)
    }

    /// Transitions on a verified read of the binding.
    pub(super) fn record_read(&mut self) {
        let prev = std::mem::replace(self, Self::Disqualified);
        *self = match prev {
            Self::Declared | Self::DeclaredRead => Self::DeclaredRead,
            Self::Bound(val) | Self::VerifiedRead(val) => Self::VerifiedRead(val),
            Self::Disqualified => Self::Disqualified,
        };
    }

    /// Binds a single-write local: any second write disqualifies the binding.
    pub(super) fn bind_once(&mut self, value: T) {
        let prev = std::mem::replace(self, Self::Disqualified);
        *self = match prev {
            Self::Declared => Self::Bound(value),
            Self::DeclaredRead => Self::VerifiedRead(value),
            Self::Bound(_) | Self::VerifiedRead(_) | Self::Disqualified => Self::Disqualified,
        };
    }

    /// Binds a consistent-value local: repeated identical writes keep the bound state; a differing
    /// write disqualifies the binding.
    pub(super) fn bind_consistent(&mut self, value: T)
    where
        T: PartialEq,
    {
        let prev = std::mem::replace(self, Self::Disqualified);
        *self = match prev {
            Self::Declared => Self::Bound(value),
            Self::DeclaredRead => Self::VerifiedRead(value),
            Self::Bound(prev_val) if prev_val == value => Self::Bound(prev_val),
            Self::VerifiedRead(prev_val) if prev_val == value => Self::VerifiedRead(prev_val),
            Self::Bound(_) | Self::VerifiedRead(_) | Self::Disqualified => Self::Disqualified,
        };
    }

    /// Borrows the bound value only if at least one verified read was observed.
    pub(super) fn verified_read(&self) -> Option<&T> {
        match self {
            Self::VerifiedRead(val) => Some(val),
            Self::Declared | Self::DeclaredRead | Self::Bound(_) | Self::Disqualified => None,
        }
    }

    /// Extracts the bound value whether or not a read was observed.
    pub(super) fn into_bound(self) -> Option<T> {
        match self {
            Self::Bound(val) | Self::VerifiedRead(val) => Some(val),
            Self::Declared | Self::DeclaredRead | Self::Disqualified => None,
        }
    }
}

/// Records a `let <name>` declaration in a per-function binding-state table, disqualifying
/// duplicates or prior uses.
pub(super) fn declare_binding<T>(map: &mut BTreeMap<String, LocalBindingState<T>>, name: &str) {
    match map.entry(name.to_owned()) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert(LocalBindingState::Declared);
        }
        std::collections::btree_map::Entry::Occupied(mut entry) => {
            entry.insert(LocalBindingState::Disqualified);
        }
    }
}

/// Balanced chunk ranges for parallel read-only scans over `lowered` or item slices.
pub(super) fn par_chunks(len: usize) -> Vec<std::ops::Range<usize>> {
    if len == 0 {
        return Vec::new();
    }
    let n_chunks = (crate::par::num_threads() * 4).clamp(1, len);
    let chunk_size = len.div_ceil(n_chunks).max(1);
    (0..len)
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(len))
        .collect()
}

/// Typed key identifying a hoistable constant expression across collection, deduplication, and
/// AST rewriting.
///
/// Variant declaration order matches the canonical lexical sort order of hoisted constants so
/// generated `$hc_*` names stay deterministic.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum HoistKey {
    ScalarArr(String),
    PureFactory(String),
    Loc(String),
    Bstr(String),
    U8Lut(String),
}

fn is_pure_factory_expr(expr: &Expr, allow_bigint: bool) -> bool {
    if is_pure_scalar_lit(expr, allow_bigint) {
        return true;
    }
    match expr {
        Expr::Call(callee, args) => {
            allow_bigint
                && matches!(&**callee, Expr::Ident(n) if n == "BigInt")
                && matches!(
                    args.as_slice(),
                    [ArgOrElem::Value(Expr::Str(_) | Expr::Num(_))]
                )
        }
        Expr::Array(items) => {
            items.len() <= 32
                && items.iter().all(|item| {
                    item.as_value()
                        .is_some_and(|e| is_pure_factory_expr(e, allow_bigint))
                })
        }
        Expr::Object(entries) => {
            entries.len() <= 32
                && entries
                    .iter()
                    .all(|(_, v)| is_pure_factory_expr(v, allow_bigint))
        }
        _ => false,
    }
}

/// Matches a pure inline `new Uint8Array([b0, b1, ...])` lookup table literal (`len >= 8`, all
/// entries exact integers in `0..=255`) such as the 128/256-byte ASCII LUTs synthesized by
/// `post_opt::lower_dense_ascii_luts`.
fn is_u8_lut_lit(expr: &Expr) -> bool {
    let Expr::New(ctor, args) = expr else {
        return false;
    };
    if !matches!(ctor.as_ref(), Expr::Ident(id) if id == "Uint8Array") {
        return false;
    }
    let [ArgOrElem::Value(Expr::Array(elems))] = args.as_slice() else {
        return false;
    };
    elems.len() >= 8
        && elems.iter().all(|elem| {
            elem.as_value()
                .and_then(exact_int_lit)
                .is_some_and(|v| (0..=255).contains(&v))
        })
}

fn is_location_filename_expr(expr: &Expr) -> bool {
    matches!(expr, Expr::Str(_))
        || matches!(
            ast_util::rt_call(expr),
            Some((
                "str_bytes" | "bstr_bytes" | "bstr_bytes_const",
                [ArgOrElem::Value(Expr::Str(_))]
            ))
        )
}

fn is_location_object(expr: &Expr) -> bool {
    let Expr::Object(entries) = expr else {
        return false;
    };
    if entries.len() != 3 {
        return false;
    }
    matches!(
        (&entries[0], &entries[1], &entries[2]),
        (
            (k0, file_expr),
            (k1, Expr::Num(_) | Expr::RawNum(_)),
            (k2, Expr::Num(_) | Expr::RawNum(_)),
        ) if k0 == "filename" && k1 == "line" && k2 == "col" && is_location_filename_expr(file_expr)
    )
}

fn is_unreachable_abort_expr(expr: &Expr) -> bool {
    let Some(("abort_error", [ArgOrElem::Value(Expr::New(err_ctor, err_args))])) =
        ast_util::rt_call(expr)
    else {
        return false;
    };
    matches!(err_ctor.as_ref(), Expr::Ident(id) if id == "Error")
        && matches!(
            err_args.as_slice(),
            [ArgOrElem::Value(Expr::Str(msg))] if msg == "rustc_codegen_js: entered unreachable code"
        )
}

fn is_hoistable_bstr(s: &str) -> bool {
    !s.is_ascii() && s.chars().count() >= crate::lower::js::constant::HOIST_STRING_BYTES
}

#[derive(Default, Clone, Copy)]
struct ConstUsage {
    count: usize,
    in_loop: bool,
}

struct HoistCollector {
    allow_bigint: bool,
    bstr_strings: bool,
    allow_u8_lut: bool,
    in_loop: bool,
    counts: BTreeMap<HoistKey, (Expr, ConstUsage)>,
    unreachable_throws: usize,
}

impl HoistCollector {
    fn record(&mut self, key: HoistKey, expr: &Expr) {
        let entry = self
            .counts
            .entry(key)
            .or_insert_with(|| (expr.clone(), ConstUsage::default()));
        entry.1.count += 1;
        entry.1.in_loop |= self.in_loop;
    }
}

impl Visit for HoistCollector {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Throw(e) => {
                if is_unreachable_abort_expr(e) {
                    self.unreachable_throws += 1;
                } else {
                    self.visit_expr(e);
                }
            }
            Stmt::LoopForever(body) => {
                let prev = self.in_loop;
                self.in_loop = true;
                self.visit_stmts(body);
                self.in_loop = prev;
            }
            Stmt::While(test, body) => {
                let prev = self.in_loop;
                self.in_loop = true;
                self.visit_expr(test);
                self.visit_stmts(body);
                self.in_loop = prev;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if is_location_object(expr) {
            self.record(HoistKey::Loc(expr.to_string()), expr);
            return;
        }
        if let Expr::Index(obj, idx) = expr {
            if self.allow_u8_lut && is_u8_lut_lit(obj) {
                self.record(HoistKey::U8Lut(obj.to_string()), obj);
                self.visit_expr(idx);
                return;
            }
            if is_scalar_array_lit(obj, 2, self.allow_bigint) {
                self.record(HoistKey::ScalarArr(obj.to_string()), obj);
                self.visit_expr(idx);
                return;
            }
        }
        if let Expr::Arrow(params, ArrowBody::Expr(inner)) = expr {
            if params.is_empty() && is_pure_factory_expr(inner, self.allow_bigint) {
                self.record(HoistKey::PureFactory(expr.to_string()), expr);
                return;
            }
        }
        if self.bstr_strings {
            if let Expr::Str(s) = expr {
                if is_hoistable_bstr(s) {
                    self.record(HoistKey::Bstr(s.clone()), expr);
                    return;
                }
            }
        }
        walk_expr(self, expr);
    }
}

struct HoistRewriter<'a> {
    allow_bigint: bool,
    bstr_strings: bool,
    allow_u8_lut: bool,
    const_map: &'a BTreeMap<HoistKey, JsName>,
    unreachable_fn: Option<&'a JsName>,
    changed: bool,
}

impl HoistRewriter<'_> {
    fn rewrite_stmt(&mut self, stmt: &mut Stmt) {
        jsast::VisitMut::visit_stmt_mut(self, stmt);
    }
}

impl jsast::VisitMut for HoistRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::Throw(e) = stmt {
            if let Some(ur_name) = self.unreachable_fn {
                if is_unreachable_abort_expr(e) {
                    *e = Expr::Call(
                        Box::new(Expr::Ident(ur_name.as_str().to_owned())),
                        Vec::new(),
                    );
                    self.changed = true;
                    return;
                }
            }
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if self.const_map.is_empty() {
            return;
        }
        if is_location_object(expr) {
            let key = HoistKey::Loc(expr.to_string());
            if let Some(hoisted) = self.const_map.get(&key) {
                *expr = Expr::Ident(hoisted.as_str().to_owned());
                self.changed = true;
                return;
            }
        }
        if let Expr::Index(obj, idx) = expr {
            if self.allow_u8_lut && is_u8_lut_lit(obj) {
                let key = HoistKey::U8Lut(obj.to_string());
                if let Some(hoisted) = self.const_map.get(&key) {
                    **obj = Expr::Ident(hoisted.as_str().to_owned());
                    self.changed = true;
                    self.visit_expr_mut(idx);
                    return;
                }
            }
            if is_scalar_array_lit(obj, 2, self.allow_bigint) {
                let key = HoistKey::ScalarArr(obj.to_string());
                if let Some(hoisted) = self.const_map.get(&key) {
                    **obj = Expr::Ident(hoisted.as_str().to_owned());
                    self.changed = true;
                    self.visit_expr_mut(idx);
                    return;
                }
            }
        }
        if let Expr::Arrow(params, ArrowBody::Expr(inner)) = expr {
            if params.is_empty() && is_pure_factory_expr(inner, self.allow_bigint) {
                let key = HoistKey::PureFactory(expr.to_string());
                if let Some(hoisted) = self.const_map.get(&key) {
                    *expr = Expr::Ident(hoisted.as_str().to_owned());
                    self.changed = true;
                    return;
                }
            }
        }
        if self.bstr_strings {
            if let Expr::Str(s) = expr {
                if is_hoistable_bstr(s) {
                    if let Some(hoisted) = self.const_map.get(&HoistKey::Bstr(s.clone())) {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                        return;
                    }
                }
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

fn fresh_item_name(
    prefix: &str,
    counter: &mut usize,
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
) -> JsName {
    loop {
        let candidate = JsName::new(format!("{prefix}_{}", *counter));
        *counter += 1;
        if !table.contains_key(&candidate) && !defined.contains(&candidate) {
            return candidate;
        }
    }
}

pub(super) fn build_synthesized_link_item_for(
    name: JsName,
    kind: ItemKind,
    mut decl: Stmt,
    debug_path: &str,
    opts: &Opts,
) -> LinkItem {
    let refs = super::lane::refs_of(&decl, &name);
    let mut names = Vec::new();
    crate::minify::shorten_locals_decl(&mut decl, &mut names, opts.link.minify);
    let (js, mappings) = jsast::render_item_mapped(
        &decl,
        kind,
        debug_path,
        None,
        &names,
        opts.link.comments,
        opts,
    );
    LinkItem {
        name,
        kind,
        js,
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        order: None,
        map: item_map(mappings),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

/// Collects immutable module-level `ItemKind::Const` items safe to reference from hoisted
/// constant tables (including `s$h*`, `$ms$h*`, `$cr$h*`, `$fs$h*`, `loc$h*`, and synthesized
/// `bs$h*` byte-string siblings).
///
/// Newly synthesized `$hc_*` items have fresh names, so no existing binding can reference them;
/// referencing these `Const` items is guaranteed acyclic and `statics::layout` emits every
/// referenced `Const` before the hoisted table.
fn collect_immutable_const_items(
    table: &BTreeMap<JsName, LinkItem>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> BTreeSet<String> {
    let mut const_items = BTreeSet::new();
    for (name, item) in table {
        if item.kind == ItemKind::Const
            && item.order.is_none()
            && live.contains(name)
            && !item
                .refs
                .iter()
                .any(|r| table.get(r).is_some_and(|t| t.kind == ItemKind::Static))
        {
            const_items.insert(name.as_str().to_owned());
        }
    }
    if !fat_str && crate::lower::bstr::enabled_for(opts) {
        for name in defined {
            if !live.contains(name) {
                continue;
            }
            if let Some(suffix) = name.as_str().strip_prefix("bs$h") {
                let s_name = JsName::new(format!("s$h{suffix}"));
                if table
                    .get(&s_name)
                    .is_some_and(|it| it.kind == ItemKind::Const && it.order.is_none())
                {
                    const_items.insert(name.as_str().to_owned());
                }
            }
        }
    }
    const_items
}

struct TableHoistState<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    defined: &'a mut BTreeSet<JsName>,
    live: &'a mut BTreeSet<JsName>,
    opts: &'a Opts,
    const_items: &'a BTreeSet<String>,
    allow_bigint: bool,
    counter: &'a mut usize,
    synthesized: &'a mut Vec<LinkItem>,
    table_dedup: &'a mut BTreeMap<HoistKey, JsName>,
}

struct DiscoveredFnTables {
    idx: usize,
    shadowed: BTreeSet<String>,
    candidates: Vec<(String, HoistKey, Expr)>,
}

struct FnTableRewrite {
    idx: usize,
    shadowed: BTreeSet<String>,
    hoisted_set: BTreeSet<String>,
    replacements: Vec<(String, JsName)>,
}

fn build_synthesized_consts(
    pending: Vec<(JsName, Stmt)>,
    debug_path: &str,
    opts: &Opts,
) -> Vec<LinkItem> {
    if pending.is_empty() {
        return Vec::new();
    }
    if pending.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map_owned(pending, |(name, decl)| {
            build_synthesized_link_item_for(name, ItemKind::Const, decl, debug_path, opts)
        })
    } else {
        pending
            .into_iter()
            .map(|(name, decl)| {
                build_synthesized_link_item_for(name, ItemKind::Const, decl, debug_path, opts)
            })
            .collect()
    }
}

/// Pass 1: Hoist single-assignment read-only scalar lookup tables (`len >= 2`, including
/// small constant numeric/scalar array literals such as 4-word ASCII bitmasks inside loops),
/// nested constant tables (`len >= 8`, up to depth 3 including immutable `ItemKind::Const`
/// references), and constant slices (`len >= 4`), wrapping flat numeric tables in TypedArrays.
fn hoist_local_tables(lowered: &mut [LoweredRow], state: &mut TableHoistState<'_>) -> bool {
    const TABLE_MIN_LEN: usize = 2;

    let const_items = state.const_items;
    let allow_bigint = state.allow_bigint;
    let chunks = par_chunks(lowered.len());
    let discovered_chunks: Vec<Vec<DiscoveredFnTables>> = crate::par::map(&chunks, |range| {
        let mut out = Vec::new();
        for idx in range.clone() {
            let Some(lowered_item) = LoweredEntry::from_row(&lowered[idx]).item() else {
                continue;
            };
            let Stmt::FunctionDecl {
                name: fn_name,
                params,
                body,
            } = &lowered_item.decl
            else {
                continue;
            };
            let potential = collect_potential_table_locals(body);
            if potential.is_empty() {
                continue;
            }
            let param_set: BTreeSet<String> = params.iter().cloned().collect();
            let mut declared_locals: Vec<String> = Vec::new();
            collect_declared_locals(body, &param_set, &mut declared_locals);
            let shadowed = collect_bound_idents(fn_name, params, body);
            let const_env = ConstEnv {
                const_items,
                shadowed: &shadowed,
            };

            let mut candidates: Vec<(String, HoistKey, Expr)> = Vec::new();
            for local in &declared_locals {
                if !potential.contains(local) {
                    continue;
                }
                let matched = if let Some(arr_expr) = find_read_only_local_init(
                    body,
                    local,
                    allow_bigint,
                    ReadOnlyKind::ScalarTable {
                        min_len: TABLE_MIN_LEN,
                    },
                    &const_env,
                ) {
                    Some((arr_expr, true))
                } else if let Some(nested_expr) = find_read_only_local_init(
                    body,
                    local,
                    allow_bigint,
                    ReadOnlyKind::NestedArray,
                    &const_env,
                ) {
                    Some((nested_expr, false))
                } else {
                    find_read_only_local_init(
                        body,
                        local,
                        allow_bigint,
                        ReadOnlyKind::ConstSlice,
                        &const_env,
                    )
                    .map(|slice_expr| (slice_expr, false))
                };
                if let Some((arr_expr, is_read_only_table)) = matched {
                    let arr_expr = if is_read_only_table {
                        wrap_typed_num_array(arr_expr, TABLE_MIN_LEN)
                    } else {
                        arr_expr
                    };
                    let key = HoistKey::ScalarArr(arr_expr.to_string());
                    candidates.push((local.clone(), key, arr_expr));
                }
            }
            if !candidates.is_empty() {
                out.push(DiscoveredFnTables {
                    idx,
                    shadowed,
                    candidates,
                });
            }
        }
        out
    });

    let mut added_any = false;
    let mut pending_synth: Vec<(JsName, Stmt)> = Vec::new();
    let mut rewrites: Vec<FnTableRewrite> = Vec::new();
    for chunk in discovered_chunks {
        for fn_tables in chunk {
            let mut hoisted_set: BTreeSet<String> = BTreeSet::new();
            let mut replacements: Vec<(String, JsName)> = Vec::new();
            for (local, key, arr_expr) in fn_tables.candidates {
                let hc_name = if let Some(existing) = state.table_dedup.get(&key) {
                    existing.clone()
                } else {
                    let new_name =
                        fresh_item_name("$hc", state.counter, state.table, state.defined);
                    state.defined.insert(new_name.clone());
                    state.live.insert(new_name.clone());
                    pending_synth
                        .push((new_name.clone(), jsast::const_(new_name.as_str(), arr_expr)));
                    state.table_dedup.insert(key, new_name.clone());
                    added_any = true;
                    new_name
                };
                hoisted_set.insert(local.clone());
                replacements.push((local, hc_name));
            }
            rewrites.push(FnTableRewrite {
                idx: fn_tables.idx,
                shadowed: fn_tables.shadowed,
                hoisted_set,
                replacements,
            });
        }
    }

    state.synthesized.extend(build_synthesized_consts(
        pending_synth,
        "hoisted constant table",
        state.opts,
    ));

    for rewrite in rewrites {
        let mut entry = LoweredEntryMut::from_row(&mut lowered[rewrite.idx]);
        let item_name = entry.name;
        let Some(lowered_item) = entry.item_mut() else {
            continue;
        };
        let Stmt::FunctionDecl { body, .. } = &mut lowered_item.decl else {
            continue;
        };
        let const_env = ConstEnv {
            const_items: state.const_items,
            shadowed: &rewrite.shadowed,
        };
        strip_hoisted_table_stmts(body, &rewrite.hoisted_set, TABLE_MIN_LEN, &const_env);
        for (local, hc_name) in rewrite.replacements {
            ast_util::rename_ident_stmts(body, &local, hc_name.as_str());
        }
        lowered_item.refs = super::lane::refs_of(&lowered_item.decl, item_name);
    }
    added_any
}

/// Hoists read-only scalar lookup tables, nested constant tables, `Location` objects, inline
/// LUTs/arrays, and outlines repeated `entered unreachable code` throws into a shared helper.
///
/// Only runs when `opts.is_optimized()`. Returns `true` if any synthesized module item was
/// inserted into `table` (signaling downstream reachability recomputation).
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    lowered: &mut [LoweredRow],
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> bool {
    if !opts.is_optimized() {
        return false;
    }

    // Whole-program `BigInt` object property `(lo, hi)` splitting and internal enum `TAG` integer
    // encoding run before Pass 1 and Pass 2 so hoisted nested tables receive split `(lo, hi)`
    // properties and integer `TAG`s in lockstep with their readers, and eliminated `BigInt`
    // constants are never hoisted as ES2018 `BigInt("...")` bindings.
    let exclusions = collect_program_exclusions(table, lowered, live);
    split_bigint_props(lowered, &exclusions);
    encode_internal_tags(lowered, &exclusions);

    let mut counter = 0usize;
    let mut synthesized: Vec<LinkItem> = Vec::new();
    let mut table_dedup: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    let allow_bigint = opts.link.ecma_target != EcmaTarget::Es2018;
    let const_items = collect_immutable_const_items(table, defined, live, opts, fat_str);

    let mut added_any = hoist_local_tables(
        lowered,
        &mut TableHoistState {
            table,
            defined,
            live,
            opts,
            const_items: &const_items,
            allow_bigint,
            counter: &mut counter,
            synthesized: &mut synthesized,
            table_dedup: &mut table_dedup,
        },
    );

    // Pass 2: Expression constants (`Location` objects, inline `[...][i]`, inline `new Uint8Array([...])[i]`
    // LUTs, capture-free `() => <const>`) and shared unreachable-abort outlining. ES2018 BigInt
    // constants are hoisted afterwards by `lower::bigint::hoist` with load-safe `$BI_ok` / `$BI_no()` guards.
    let bstr_strings = !fat_str && crate::lower::bstr::enabled_for(opts);
    let collect_chunks = par_chunks(lowered.len());
    let collector_partials: Vec<HoistCollector> = crate::par::map(&collect_chunks, |range| {
        let mut collector = HoistCollector {
            allow_bigint,
            bstr_strings,
            allow_u8_lut: true,
            in_loop: false,
            counts: BTreeMap::new(),
            unreachable_throws: 0,
        };
        for row in &lowered[range.clone()] {
            if let Some(lowered_item) = LoweredEntry::from_row(row).item() {
                collector.allow_u8_lut = !decl_binds_any(&lowered_item.decl, &["Uint8Array"]);
                collector.visit_stmt(&lowered_item.decl);
            }
        }
        collector
    });
    let mut counts: BTreeMap<HoistKey, (Expr, ConstUsage)> = BTreeMap::new();
    let mut unreachable_throws = 0usize;
    for part in collector_partials {
        unreachable_throws += part.unreachable_throws;
        for (key, (expr, usage)) in part.counts {
            let entry = counts
                .entry(key)
                .or_insert_with(|| (expr, ConstUsage::default()));
            entry.1.count += usage.count;
            entry.1.in_loop |= usage.in_loop;
        }
    }

    let mut const_map: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    let mut pending_const_synth: Vec<(JsName, Stmt)> = Vec::new();
    for (key, (expr, usage)) in &counts {
        let qualify = match key {
            HoistKey::U8Lut(_) | HoistKey::Loc(_) | HoistKey::PureFactory(_) => true,
            HoistKey::Bstr(_) => usage.in_loop || usage.count >= 2,
            HoistKey::ScalarArr(_) => {
                let len = match expr {
                    Expr::Array(elems) => elems.len(),
                    _ => 0,
                };
                usage.in_loop || usage.count >= 2 || len >= 4
            }
        };
        if !qualify {
            continue;
        }
        let init_expr = match key {
            HoistKey::ScalarArr(_) => wrap_typed_num_array(expr.clone(), 2),
            _ => expr.clone(),
        };
        let dedup_key = match key {
            HoistKey::ScalarArr(_) | HoistKey::U8Lut(_) => {
                HoistKey::ScalarArr(init_expr.to_string())
            }
            other => other.clone(),
        };
        let hc_name = if let Some(existing) = table_dedup.get(&dedup_key) {
            existing.clone()
        } else {
            let new_name = fresh_item_name("$hc", &mut counter, table, defined);
            defined.insert(new_name.clone());
            live.insert(new_name.clone());
            let mut decl = jsast::const_(new_name.as_str(), init_expr);
            if bstr_strings {
                crate::lower::bstr::rewrite(&mut decl, opts);
                if matches!(key, HoistKey::Loc(_)) {
                    if let Stmt::Const(_, Expr::Object(entries)) = &mut decl {
                        if let Some((_, Expr::Call(callee, _))) = entries.first_mut() {
                            if let Expr::Member(ns, method) = callee.as_mut() {
                                if matches!(ns.as_ref(), Expr::Ident(id) if id == "__rt")
                                    && method == "bstr_bytes"
                                {
                                    *method = "bstr_bytes_const".to_owned();
                                }
                            }
                        }
                    }
                }
            }
            pending_const_synth.push((new_name.clone(), decl));
            table_dedup.insert(dedup_key, new_name.clone());
            added_any = true;
            new_name
        };
        const_map.insert(key.clone(), hc_name);
    }

    synthesized.extend(build_synthesized_consts(
        pending_const_synth,
        "hoisted constant",
        opts,
    ));

    let unreachable_fn = if unreachable_throws >= 2 {
        let ur_name = fresh_item_name("$ur", &mut counter, table, defined);
        defined.insert(ur_name.clone());
        live.insert(ur_name.clone());
        let abort_expr = jsast::rt_call(
            "abort_error",
            vec![jsast::new(
                jsast::id("Error"),
                vec![jsast::string("rustc_codegen_js: entered unreachable code")],
            )],
        );
        let decl = jsast::function(
            ur_name.as_str(),
            Vec::new(),
            vec![Stmt::Return(Some(abort_expr))],
        );
        let item = build_synthesized_link_item_for(
            ur_name.clone(),
            ItemKind::Fn,
            decl,
            "shared unreachable error helper",
            opts,
        );
        synthesized.push(item);
        added_any = true;
        Some(ur_name)
    } else {
        None
    };

    if !const_map.is_empty() || unreachable_fn.is_some() {
        par_for_each_lowered_mut(lowered, |item_name, lowered_item| {
            let allow_u8_lut = !decl_binds_any(&lowered_item.decl, &["Uint8Array"]);
            let mut rewriter = HoistRewriter {
                allow_bigint,
                bstr_strings,
                allow_u8_lut,
                const_map: &const_map,
                unreachable_fn: unreachable_fn.as_ref(),
                changed: false,
            };
            rewriter.rewrite_stmt(&mut lowered_item.decl);
            if rewriter.changed {
                lowered_item.refs = super::lane::refs_of(&lowered_item.decl, item_name);
            }
        });
    }

    // Install synthesized items before Pass 3 so `upgrade_readonly_static_int_arrays` sees any
    // module-level backing arrays referenced by hoisted `$hc_*` tables (e.g. `$ms$h*` inside
    // `{ $b: $ms$h..., $o: 0, $l: 5 }`) and does not re-wrap them into mismatched TypedArrays.
    for item in synthesized {
        table.insert(item.name.clone(), item);
    }

    // Pass 3: Upgrade internal read-only top-level integer static array items (`CRCT`, `DEO`, etc.)
    // to `const NAME = new <TypedArray>([...])`, and fold constant-indexed reads of read-only
    // `BigInt` lookup tables (e.g. SHA-512 `K64`) directly into signed-`Int32` `(lo, hi)` literals.
    upgrade_readonly_static_int_arrays(table, lowered, live, &exclusions);
    fold_readonly_bigint_tables(table, lowered, live, &exclusions);

    added_any
}
