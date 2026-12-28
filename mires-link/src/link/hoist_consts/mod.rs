//! Post-lowering AST constant hoisting and unreachable-throw outlining.
//!
//! Runs after Phase C lowering when `opts.is_optimized()`:
//! - Single-assignment read-only scalar array lookup tables (`len >= 2`, at any statement depth
//!   including inside loops/branches) are hoisted to module-level `const` items and wrapped in
//!   TypedArrays where numeric.
//! - `Location` literals (`{ filename, line, col }`), inline scalar array indexing literals
//!   (`[...][i]`), inline `new Uint8Array([...])[i]` LUTs, and capture-free `() => <const>`
//!   factories are hoisted to module `const`s.
//! - Repeated `throw __rt.abort_error(new Error("mires: entered unreachable code"))`
//!   statements (`>= 2` occurrences) are outlined into a shared zero-argument helper function.

mod bigint_props;
mod exclusions;
mod tables;
mod tag_encode;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_object::jir::hash::{Hash128, Hasher128};
use mires_runtime::rt_helper::ShimHelper;

use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jsast::{
    self, walk_expr, walk_stmt, ArgOrElem, ArrowBody, AssignTarget, Expr, Stmt, Visit,
};
use crate::lower::js::ast_util;
use crate::lower::LoweredItem;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::sourcemap::item_map;

use self::bigint_props::{fold_readonly_bigint_tables, split_bigint_props};
use self::exclusions::{collect_program_exclusions, ProgramExclusions};
pub(crate) use self::tables::SLICE_POOL_MAX_ELEMS;

use self::tables::{
    collect_bound_idents, collect_bound_idents_in_set, collect_declared_locals,
    collect_potential_table_locals, compact_const_stmt, compact_const_tables, decl_binds_any,
    exact_int_lit, find_read_only_local_init, fold_known_typed_array_guards, is_pure_scalar_lit,
    is_scalar_array_lit, pool_small_slice_consts, strip_hoisted_table_stmts,
    upgrade_readonly_static_int_arrays, wrap_typed_num_array, ConstEnv, ReadOnlyKind,
};
use self::tag_encode::encode_internal_tags;

pub(super) type LoweredRow = (
    JsName,
    Result<LoweredItem, Decline>,
    OptStats,
    Option<String>,
);

/// Borrowed read-only view over a retained item's AST and reference set.
#[derive(Clone, Copy)]
pub(super) struct HoistItemRef<'a> {
    pub(super) decl: &'a Stmt,
    pub(super) refs: &'a BTreeSet<JsName>,
    pub(super) has_dts: bool,
}

/// Borrowed read-only view over one entry in the slice passed to [`run`] or [`run_sparse`].
#[derive(Clone, Copy)]
pub(super) enum LoweredEntry<'a> {
    Retained {
        name: &'a JsName,
        item: HoistItemRef<'a>,
    },
    Streamed {
        name: &'a JsName,
        has_dts: bool,
    },
    Declined {
        name: &'a JsName,
    },
}

impl<'a> LoweredEntry<'a> {
    pub(super) fn name(self) -> &'a JsName {
        match self {
            Self::Retained { name, .. } | Self::Streamed { name, .. } | Self::Declined { name } => {
                name
            }
        }
    }

    pub(super) fn is_lowered_ok(self) -> bool {
        matches!(self, Self::Retained { .. } | Self::Streamed { .. })
    }

    pub(super) fn has_dts(self) -> bool {
        match self {
            Self::Retained { item, .. } => item.has_dts,
            Self::Streamed { has_dts, .. } => has_dts,
            Self::Declined { .. } => false,
        }
    }

    pub(super) fn item(self) -> Option<HoistItemRef<'a>> {
        match self {
            Self::Retained { item, .. } => Some(item),
            Self::Streamed { .. } | Self::Declined { .. } => None,
        }
    }
}

/// Mutable declaration handle that automatically demotes `Decl::Verified` when mutated.
pub(super) enum HoistDeclMut<'a> {
    Stmt(&'a mut Stmt),
    Tracked(&'a mut super::compile::Decl),
}

impl HoistDeclMut<'_> {
    pub(super) fn as_stmt(&self) -> &Stmt {
        match self {
            Self::Stmt(s) => s,
            Self::Tracked(d) => d.as_stmt(),
        }
    }

    pub(super) fn edit_mut(&mut self) -> &mut Stmt {
        match self {
            Self::Stmt(s) => s,
            Self::Tracked(d) => d.edit_mut(),
        }
    }

    pub(super) fn edit_if_changed(&mut self, f: impl FnOnce(&mut Stmt) -> bool) -> bool {
        match self {
            Self::Stmt(s) => f(s),
            Self::Tracked(d) => d.edit_if_changed(f),
        }
    }
}

/// Borrowed mutable view over one retained item's AST and free reference set.
pub(super) struct HoistItemMut<'a> {
    pub(super) decl: HoistDeclMut<'a>,
    pub(super) refs: &'a mut BTreeSet<JsName>,
}

/// Unified row interface shared by [`LoweredRow`] (`hoist_consts::run`) and
/// [`super::compile::PhaseCRow`] (`hoist_consts::run_sparse`) so sparse hoisting operates
/// directly on `&mut [PhaseCRow]` with zero fake `FunctionDecl` stubs.
pub(super) trait HoistRow: Send + Sync {
    fn entry(&self) -> LoweredEntry<'_>;
    fn entry_mut(&mut self) -> Option<(&JsName, HoistItemMut<'_>)>;
}

impl HoistRow for LoweredRow {
    fn entry(&self) -> LoweredEntry<'_> {
        match &self.1 {
            Ok(item) => LoweredEntry::Retained {
                name: &self.0,
                item: HoistItemRef {
                    decl: &item.decl,
                    refs: &item.refs,
                    has_dts: item.dts.is_some(),
                },
            },
            Err(_) => LoweredEntry::Declined { name: &self.0 },
        }
    }

    fn entry_mut(&mut self) -> Option<(&JsName, HoistItemMut<'_>)> {
        let item = self.1.as_mut().ok()?;
        Some((
            &self.0,
            HoistItemMut {
                decl: HoistDeclMut::Stmt(&mut item.decl),
                refs: &mut item.refs,
            },
        ))
    }
}

impl<C: Send + Sync> HoistRow for super::compile::PhaseCRow<C> {
    fn entry(&self) -> LoweredEntry<'_> {
        match self {
            Self::Retained(row) => match &row.result {
                Ok(body) => LoweredEntry::Retained {
                    name: &row.name,
                    item: HoistItemRef {
                        decl: body.decl.as_stmt(),
                        refs: &body.refs,
                        has_dts: body.dts.is_some(),
                    },
                },
                Err(_) => LoweredEntry::Declined { name: &row.name },
            },
            Self::Streamed { name, has_dts, .. } => LoweredEntry::Streamed {
                name,
                has_dts: *has_dts,
            },
            Self::Declined { name, .. } => LoweredEntry::Declined { name },
        }
    }

    fn entry_mut(&mut self) -> Option<(&JsName, HoistItemMut<'_>)> {
        match self {
            Self::Retained(row) => {
                let body = row.result.as_mut().ok()?;
                Some((
                    &row.name,
                    HoistItemMut {
                        decl: HoistDeclMut::Tracked(&mut body.decl),
                        refs: &mut body.refs,
                    },
                ))
            }
            Self::Streamed { .. } | Self::Declined { .. } => None,
        }
    }
}

/// Shared whole-program state threaded through Stage 6 hoisting sub-passes.
struct HoistProgramState<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    defined: &'a mut BTreeSet<JsName>,
    live: &'a mut BTreeSet<JsName>,
    const_items: &'a mut BTreeSet<String>,
    exclusions: &'a ProgramExclusions,
    mutated_idents: &'a BTreeSet<String>,
}

/// Runs `f` in parallel across every retained lowered item in `lowered`.
pub(super) fn par_for_each_lowered_mut<R, F>(lowered: &mut [R], f: F)
where
    R: HoistRow,
    F: Fn(&JsName, HoistItemMut<'_>) + Sync,
{
    crate::par::for_each_mut(lowered, |row| {
        if let Some((name, item)) = row.entry_mut() {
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
fn par_chunks_with(len: usize, factor: usize) -> Vec<std::ops::Range<usize>> {
    if len == 0 {
        return Vec::new();
    }
    let threads = crate::par::num_threads();
    if threads <= 1 {
        return std::iter::once(0..len).collect();
    }
    let n_chunks = (threads * factor).clamp(1, len);
    let chunk_size = len.div_ceil(n_chunks).max(1);
    (0..len)
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(len))
        .collect()
}

/// Balanced chunk ranges for parallel read-only scans over `lowered` or item slices.
pub(super) fn par_chunks(len: usize) -> Vec<std::ops::Range<usize>> {
    par_chunks_with(len, 8)
}

/// Mutates only the rows of `lowered` named by strictly ascending `(idx, payload)` tasks in
/// parallel, without scanning or locking any untouched row.
fn par_for_each_indexed_mut<R: HoistRow, P: Send>(
    lowered: &mut [R],
    tasks: Vec<(usize, P)>,
    f: impl Fn(&JsName, HoistItemMut<'_>, P) + Sync,
) {
    if tasks.is_empty() {
        return;
    }
    let mut pairs: Vec<(&mut R, Option<P>)> = Vec::with_capacity(tasks.len());
    let mut rest: &mut [R] = lowered;
    let mut offset = 0usize;
    for (idx, payload) in tasks {
        let rel = idx
            .checked_sub(offset)
            .expect("invariant: indexed mutation tasks are strictly ascending");
        let (_, tail) = rest.split_at_mut(rel);
        let (row, next) = tail
            .split_first_mut()
            .expect("invariant: indexed mutation task index in bounds");
        pairs.push((row, Some(payload)));
        rest = next;
        offset += rel + 1;
    }
    crate::par::for_each_mut(&mut pairs, |(row, payload)| {
        let payload = payload
            .take()
            .expect("invariant: each indexed task runs once");
        if let Some((name, item)) = row.entry_mut() {
            f(name, item, payload);
        }
    });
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
    PodDag(String),
    BstrBytesConst(String),
    BstrConstSlot(String),
    EmptySlice(u32),
}

impl HoistKey {
    fn qualifies(&self, expr: &Expr, usage: ConstUsage) -> bool {
        match self {
            Self::U8Lut(_)
            | Self::Loc(_)
            | Self::PureFactory(_)
            | Self::PodDag(_)
            | Self::EmptySlice(_) => true,
            Self::Bstr(_) | Self::BstrBytesConst(_) | Self::BstrConstSlot(_) => {
                usage.in_loop || usage.count >= 2
            }
            Self::ScalarArr(_) => {
                let len = match expr {
                    Expr::Array(elems) => elems.len(),
                    _ => 0,
                };
                usage.in_loop || usage.count >= 2 || len >= 4
            }
        }
    }

    const fn needs_bstr_rewrite(&self, bstr_strings: bool) -> bool {
        bstr_strings
            && !matches!(
                self,
                Self::PodDag(_)
                    | Self::BstrBytesConst(_)
                    | Self::BstrConstSlot(_)
                    | Self::EmptySlice(_)
            )
    }
}

/// Returns the argument index of an immutable POD DAG descriptor array literal for canonical
/// `__rt.*` POD helpers, or `None` for any other helper.
fn pod_dag_arg_index(helper: &str) -> Option<usize> {
    match ShimHelper::from_name(helper)? {
        ShimHelper::PodInitRef | ShimHelper::PodInitSlot => Some(1),
        ShimHelper::PodByteView
        | ShimHelper::PodUnbyteView
        | ShimHelper::PodByteArrayView
        | ShimHelper::PodByteArraySlice
        | ShimHelper::PodByteArrayRef
        | ShimHelper::PodUnbyteRef
        | ShimHelper::PodElemView
        | ShimHelper::PodUnelemView
        | ShimHelper::PodElemArrayView
        | ShimHelper::PodElemArraySlice
        | ShimHelper::PodElemArrayRef
        | ShimHelper::PodUnelemRef => Some(2),
        ShimHelper::UnscalePodScalar => Some(4),
        _ => None,
    }
}

/// Matches a non-empty pure immutable POD DAG descriptor array literal (nested arrays of numbers
/// and string literals with bounded nesting depth).
fn is_pod_dag_lit(expr: &Expr) -> bool {
    fn is_pod_dag_atom(expr: &Expr, depth: usize) -> bool {
        match expr {
            Expr::Num(_) | Expr::Str(_) => true,
            Expr::Array(elems) if depth < 6 => elems.iter().all(|elem| {
                elem.as_value()
                    .is_some_and(|v| is_pod_dag_atom(v, depth + 1))
            }),
            _ => false,
        }
    }
    matches!(expr, Expr::Array(elems) if !elems.is_empty() && is_pod_dag_atom(expr, 0))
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

fn bstr_bytes_const_call_lit<'a>(callee: &Expr, args: &'a [ArgOrElem]) -> Option<&'a str> {
    let Expr::Member(obj, member) = callee else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt")
        || ShimHelper::from_name(member) != Some(ShimHelper::BstrBytesConst)
    {
        return None;
    }
    match args {
        [ArgOrElem::Value(Expr::Str(lit))] => Some(lit.as_str()),
        _ => None,
    }
}

fn bstr_bytes_const_lit(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Call(callee, args) => bstr_bytes_const_call_lit(callee, args),
        _ => None,
    }
}

/// Matches a 2-arg constant empty dangling slice constructor `__rt.slice_from_parts(align, 0)` or
/// `__rt.sfp(align, 0)` where `align` is a finite positive integer alignment in `1..4096` and
/// `len === 0`. Returns `Some(align)`.
fn empty_dangling_slice_call_align(callee: &Expr, args: &[ArgOrElem]) -> Option<u32> {
    let Expr::Member(obj, member) = callee else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt")
        || !matches!(
            ShimHelper::from_name(member),
            Some(ShimHelper::SliceFromParts | ShimHelper::Sfp)
        )
    {
        return None;
    }
    match args {
        [ArgOrElem::Value(Expr::Num(align)), ArgOrElem::Value(Expr::Num(len))]
            if align.is_finite()
                && align.fract() == 0.0
                && !align.is_sign_negative()
                && *align >= 1.0
                && *align < 4096.0
                && *len == 0.0
                && !len.is_sign_negative() =>
        {
            Some(*align as u32)
        }
        _ => None,
    }
}

fn empty_dangling_slice_align(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Call(callee, args) => empty_dangling_slice_call_align(callee, args),
        _ => None,
    }
}

fn canonical_empty_slice_init(align: u32) -> Expr {
    jsast::rt_call(
        ShimHelper::SliceFromParts.js_name(),
        vec![jsast::num(align as f64), jsast::num(0.0)],
    )
}

/// Collects local identifiers whose object properties or elements are assigned in place inside
/// `stmts` (`x.$b = ...`, `x.$o = ...`, `x.$l = ...`, `x[k] = ...`, or compound assignments).
/// Fail-closed guard: never hoist a constant empty slice bound directly to a local whose fields
/// are mutated in place.
fn collect_prop_mutated_locals(stmts: &[Stmt]) -> BTreeSet<String> {
    struct Scan {
        out: BTreeSet<String>,
    }
    impl Visit for Scan {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => match lhs {
                    AssignTarget::Member { object, .. } | AssignTarget::Index(object, _) => {
                        if let Expr::Ident(id) = object.as_ref() {
                            self.out.insert(id.clone());
                        }
                    }
                    AssignTarget::Ident(_) => {}
                },
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Scan {
        out: BTreeSet::new(),
    };
    scan.visit_stmts(stmts);
    scan.out
}

fn bstr_const_slot_lit(expr: &Expr) -> Option<&str> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    let [(k0, buf_expr), (k1, Expr::Num(off))] = entries.as_slice() else {
        return None;
    };
    if k0 != mires_jsast::ptr::BUF || k1 != mires_jsast::ptr::OFF || *off != 0.0 {
        return None;
    }
    let Expr::Member(inner, prop) = buf_expr else {
        return None;
    };
    if prop != mires_jsast::ptr::BUF {
        return None;
    }
    bstr_bytes_const_lit(inner)
}

fn is_location_filename_expr(expr: &Expr) -> bool {
    matches!(expr, Expr::Str(_))
        || matches!(
            ast_util::rt_call(expr),
            Some((
                "bstr_bytes" | "bstr_bytes_const",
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
            (k1, Expr::Num(_)),
            (k2, Expr::Num(_)),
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
            [ArgOrElem::Value(Expr::Str(msg))] if msg == "mires: entered unreachable code"
        )
}

fn is_hoistable_bstr(s: &str) -> bool {
    s.len() >= crate::lower::js::constant::HOIST_STRING_BYTES
        && !s.is_ascii()
        && s.chars().count() >= crate::lower::js::constant::HOIST_STRING_BYTES
}

#[derive(Default, Clone, Copy)]
struct ConstUsage {
    count: usize,
    in_loop: bool,
}

struct Pass2ItemHit {
    idx: usize,
    has_unreachable: bool,
    has_u8_lut: bool,
    keys: BTreeSet<HoistKey>,
}

struct Pass2Collection {
    counts: BTreeMap<HoistKey, (Expr, ConstUsage)>,
    unreachable_throws: usize,
    item_hits: Vec<Pass2ItemHit>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HoistPolicy {
    allow_bigint: bool,
    bstr_strings: bool,
}

#[derive(Default)]
struct CollectorItemState<'a> {
    current_decl: Option<&'a Stmt>,
    allow_u8_lut_cache: Option<bool>,
    mutated_slice_locals_cache: Option<BTreeSet<String>>,
    in_fn_body: bool,
    unreachable: bool,
    u8_lut: bool,
    keys: BTreeSet<HoistKey>,
}

struct HoistCollector<'a> {
    policy: HoistPolicy,
    in_loop: bool,
    counts: BTreeMap<HoistKey, (Expr, ConstUsage)>,
    unreachable_throws: usize,
    item: CollectorItemState<'a>,
}

impl<'a> HoistCollector<'a> {
    fn reset_item(&mut self, decl: &'a Stmt) {
        self.item.current_decl = Some(decl);
        self.item.allow_u8_lut_cache = None;
        self.item.mutated_slice_locals_cache = None;
        self.item.in_fn_body = false;
        self.item.unreachable = false;
        self.item.u8_lut = false;
        self.item.keys.clear();
    }

    fn is_mutated_slice_local(&mut self, ident: &str) -> bool {
        if self.item.mutated_slice_locals_cache.is_none() {
            let set = match self.item.current_decl {
                Some(Stmt::FunctionDecl { body, .. }) => collect_prop_mutated_locals(body),
                _ => BTreeSet::new(),
            };
            self.item.mutated_slice_locals_cache = Some(set);
        }
        self.item
            .mutated_slice_locals_cache
            .as_ref()
            .is_some_and(|s| s.contains(ident))
    }

    fn take_item_hit(&mut self, idx: usize) -> Option<Pass2ItemHit> {
        (self.item.unreachable || !self.item.keys.is_empty()).then(|| Pass2ItemHit {
            idx,
            has_unreachable: self.item.unreachable,
            has_u8_lut: self.item.u8_lut,
            keys: std::mem::take(&mut self.item.keys),
        })
    }

    fn allow_u8_lut(&mut self) -> bool {
        if let Some(allowed) = self.item.allow_u8_lut_cache {
            return allowed;
        }
        let allowed = self
            .item
            .current_decl
            .is_none_or(|decl| !decl_binds_any(decl, &["Uint8Array"]));
        self.item.allow_u8_lut_cache = Some(allowed);
        allowed
    }

    fn record(&mut self, key: HoistKey, expr: &Expr) {
        if let Some(entry) = self.counts.get_mut(&key) {
            entry.1.count += 1;
            entry.1.in_loop |= self.in_loop;
        } else {
            self.counts.insert(
                key.clone(),
                (
                    expr.clone(),
                    ConstUsage {
                        count: 1,
                        in_loop: self.in_loop,
                    },
                ),
            );
        }
        self.item.keys.insert(key);
    }
}

impl Visit for HoistCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { body, .. } => {
                let prev = self.item.in_fn_body;
                self.item.in_fn_body = true;
                self.visit_stmts(body);
                self.item.in_fn_body = prev;
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
                if self.item.in_fn_body
                    && empty_dangling_slice_align(rhs).is_some()
                    && self.is_mutated_slice_local(name) => {}
            Stmt::Lets(decls) if self.item.in_fn_body => {
                for (name, init) in decls {
                    if let Some(rhs) = init {
                        if empty_dangling_slice_align(rhs).is_some()
                            && self.is_mutated_slice_local(name)
                        {
                            continue;
                        }
                        self.visit_expr(rhs);
                    }
                }
            }
            Stmt::Throw(e) => {
                if is_unreachable_abort_expr(e) {
                    self.unreachable_throws += 1;
                    self.item.unreachable = true;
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
        match expr {
            Expr::Assign(AssignTarget::Ident(name), rhs)
                if self.item.in_fn_body
                    && empty_dangling_slice_align(rhs).is_some()
                    && self.is_mutated_slice_local(name) =>
            {
                return;
            }
            Expr::Assign(AssignTarget::Member { object, .. }, rhs)
            | Expr::Assign(AssignTarget::Index(object, _), rhs)
            | Expr::CompoundAssign(_, AssignTarget::Member { object, .. }, rhs)
            | Expr::CompoundAssign(_, AssignTarget::Index(object, _), rhs)
                if self.item.in_fn_body && empty_dangling_slice_align(object).is_some() =>
            {
                self.visit_expr(rhs);
                return;
            }
            Expr::Object(_) if is_location_object(expr) => {
                self.record(HoistKey::Loc(expr.to_string()), expr);
                return;
            }
            Expr::Object(_) => {
                if let Some(lit) = bstr_const_slot_lit(expr) {
                    self.record(HoistKey::BstrConstSlot(lit.to_owned()), expr);
                    return;
                }
            }
            Expr::Index(obj, idx) => {
                if is_u8_lut_lit(obj) && self.allow_u8_lut() {
                    self.item.u8_lut = true;
                    self.record(HoistKey::U8Lut(obj.to_string()), obj);
                    self.visit_expr(idx);
                    return;
                }
                if is_scalar_array_lit(obj, 2, self.policy.allow_bigint) {
                    self.record(HoistKey::ScalarArr(obj.to_string()), obj);
                    self.visit_expr(idx);
                    return;
                }
            }
            Expr::Arrow(params, ArrowBody::Expr(inner))
                if params.is_empty() && is_pure_factory_expr(inner, self.policy.allow_bigint) =>
            {
                self.record(HoistKey::PureFactory(expr.to_string()), expr);
                return;
            }
            Expr::Call(..) => {
                if let Some(lit) = bstr_bytes_const_lit(expr) {
                    self.record(HoistKey::BstrBytesConst(lit.to_owned()), expr);
                    return;
                }
                if self.item.in_fn_body {
                    if let Some(align) = empty_dangling_slice_align(expr) {
                        self.record(
                            HoistKey::EmptySlice(align),
                            &canonical_empty_slice_init(align),
                        );
                        return;
                    }
                }
                if let Some((helper, args)) = ast_util::rt_call(expr) {
                    if let Some(dag_idx) = pod_dag_arg_index(helper) {
                        if let Some(ArgOrElem::Value(dag_expr)) = args.get(dag_idx) {
                            if is_pod_dag_lit(dag_expr) {
                                self.record(HoistKey::PodDag(dag_expr.to_string()), dag_expr);
                                for (idx, arg) in args.iter().enumerate() {
                                    if idx != dag_idx {
                                        match arg {
                                            ArgOrElem::Value(e) | ArgOrElem::Spread(e) => {
                                                self.visit_expr(e);
                                            }
                                        }
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            Expr::Str(s) if self.policy.bstr_strings && is_hoistable_bstr(s) => {
                self.record(HoistKey::Bstr(s.clone()), expr);
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

struct HoistRewriter<'a> {
    policy: HoistPolicy,
    allow_u8_lut: bool,
    in_fn_body: bool,
    mutated_slice_locals: Option<BTreeSet<String>>,
    current_item: &'a str,
    shadowed: BTreeSet<String>,
    const_map: &'a BTreeMap<HoistKey, JsName>,
    unreachable_fn: Option<&'a JsName>,
    changed: bool,
}

impl HoistRewriter<'_> {
    fn rewrite_stmt(&mut self, stmt: &mut Stmt) {
        jsast::VisitMut::visit_stmt_mut(self, stmt);
    }

    fn resolve(&self, key: &HoistKey) -> Option<&JsName> {
        self.const_map.get(key).filter(|hoisted| {
            hoisted.as_str() != self.current_item && !self.shadowed.contains(hoisted.as_str())
        })
    }

    fn is_mutated_slice_local(&self, ident: &str) -> bool {
        self.mutated_slice_locals
            .as_ref()
            .is_some_and(|s| s.contains(ident))
    }
}

impl jsast::VisitMut for HoistRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { body, .. } => {
                let prev_in_fn = self.in_fn_body;
                let prev_mut = self.mutated_slice_locals.take();
                self.in_fn_body = true;
                if self
                    .const_map
                    .keys()
                    .any(|k| matches!(k, HoistKey::EmptySlice(_)))
                {
                    self.mutated_slice_locals = Some(collect_prop_mutated_locals(body));
                }
                for s in body.iter_mut() {
                    self.visit_stmt_mut(s);
                }
                self.mutated_slice_locals = prev_mut;
                self.in_fn_body = prev_in_fn;
                return;
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
                if self.in_fn_body
                    && empty_dangling_slice_align(rhs).is_some()
                    && self.is_mutated_slice_local(name) =>
            {
                return;
            }
            Stmt::Lets(decls) if self.in_fn_body => {
                for (name, init) in decls.iter_mut() {
                    if let Some(rhs) = init {
                        if empty_dangling_slice_align(rhs).is_some()
                            && self.is_mutated_slice_local(name)
                        {
                            continue;
                        }
                        self.visit_expr_mut(rhs);
                    }
                }
                return;
            }
            Stmt::Throw(e) => {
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
            _ => {}
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if self.const_map.is_empty() {
            return;
        }
        match expr {
            Expr::Assign(AssignTarget::Ident(name), rhs)
                if self.in_fn_body
                    && empty_dangling_slice_align(rhs).is_some()
                    && self.is_mutated_slice_local(name) =>
            {
                return;
            }
            Expr::Assign(AssignTarget::Member { object, .. }, rhs)
            | Expr::Assign(AssignTarget::Index(object, _), rhs)
            | Expr::CompoundAssign(_, AssignTarget::Member { object, .. }, rhs)
            | Expr::CompoundAssign(_, AssignTarget::Index(object, _), rhs)
                if self.in_fn_body && empty_dangling_slice_align(object).is_some() =>
            {
                self.visit_expr_mut(rhs);
                return;
            }
            Expr::Object(_) => {
                if is_location_object(expr) {
                    let key = HoistKey::Loc(expr.to_string());
                    if let Some(hoisted) = self.resolve(&key) {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                        return;
                    }
                } else if let Some(key) =
                    bstr_const_slot_lit(expr).map(|lit| HoistKey::BstrConstSlot(lit.to_owned()))
                {
                    if let Some(hoisted) = self.resolve(&key) {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                    }
                    return;
                }
            }
            Expr::Index(obj, idx) => {
                if self.allow_u8_lut && is_u8_lut_lit(obj) {
                    let key = HoistKey::U8Lut(obj.to_string());
                    if let Some(hoisted) = self.resolve(&key) {
                        **obj = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                        self.visit_expr_mut(idx);
                        return;
                    }
                }
                if is_scalar_array_lit(obj, 2, self.policy.allow_bigint) {
                    let key = HoistKey::ScalarArr(obj.to_string());
                    if let Some(hoisted) = self.resolve(&key) {
                        **obj = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                        self.visit_expr_mut(idx);
                        return;
                    }
                }
            }
            Expr::Arrow(params, ArrowBody::Expr(inner))
                if params.is_empty() && is_pure_factory_expr(inner, self.policy.allow_bigint) =>
            {
                let key = HoistKey::PureFactory(expr.to_string());
                if let Some(hoisted) = self.resolve(&key) {
                    *expr = Expr::Ident(hoisted.as_str().to_owned());
                    self.changed = true;
                    return;
                }
            }
            Expr::Call(callee, args) => {
                if let Some(key) = bstr_bytes_const_call_lit(callee, args)
                    .map(|lit| HoistKey::BstrBytesConst(lit.to_owned()))
                {
                    if let Some(hoisted) = self.resolve(&key) {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.changed = true;
                    }
                    return;
                }
                if self.in_fn_body {
                    if let Some(align) = empty_dangling_slice_call_align(callee, args) {
                        let key = HoistKey::EmptySlice(align);
                        if let Some(hoisted) = self.resolve(&key) {
                            *expr = Expr::Ident(hoisted.as_str().to_owned());
                            self.changed = true;
                        }
                        return;
                    }
                }
                let dag_idx = match callee.as_ref() {
                    Expr::Member(obj, member) if matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt") => {
                        pod_dag_arg_index(member)
                    }
                    _ => None,
                };
                if let Some(dag_idx) = dag_idx {
                    let mut hoisted_dag = false;
                    if let Some(ArgOrElem::Value(dag_expr)) = args.get_mut(dag_idx) {
                        if is_pod_dag_lit(dag_expr) {
                            let key = HoistKey::PodDag(dag_expr.to_string());
                            if let Some(hoisted) = self.resolve(&key) {
                                *dag_expr = Expr::Ident(hoisted.as_str().to_owned());
                                self.changed = true;
                                hoisted_dag = true;
                            }
                        }
                    }
                    if hoisted_dag {
                        for (idx, arg) in args.iter_mut().enumerate() {
                            if idx != dag_idx {
                                match arg {
                                    ArgOrElem::Value(e) | ArgOrElem::Spread(e) => {
                                        jsast::VisitMut::visit_expr_mut(self, e);
                                    }
                                }
                            }
                        }
                        return;
                    }
                }
            }
            Expr::Str(s) if self.policy.bstr_strings && is_hoistable_bstr(s) => {
                if let Some(hoisted) = self.resolve(&HoistKey::Bstr(s.clone())) {
                    *expr = Expr::Ident(hoisted.as_str().to_owned());
                    self.changed = true;
                    return;
                }
            }
            _ => {}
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
    let refs = super::compile::refs_of(&decl, &name);
    let mut names = Vec::new();
    crate::minify::shorten_locals_decl(&mut decl, &mut names, opts.minify());
    let (js, mappings) =
        jsast::render_item_mapped(&decl, kind, debug_path, None, &names, opts.comments(), opts);
    LinkItem {
        name,
        kind,
        js,
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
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
    _opts: &Opts,
    fat_str: bool,
) -> BTreeSet<String> {
    let mut const_items = BTreeSet::new();
    for (name, item) in table {
        if item.kind == ItemKind::Const
            && live.contains(name)
            && !item
                .refs
                .iter()
                .any(|r| table.get(r).is_some_and(|t| t.kind == ItemKind::Static))
        {
            const_items.insert(name.as_str().to_owned());
        }
    }
    if !fat_str {
        for name in defined {
            if !live.contains(name) {
                continue;
            }
            if let Some(suffix) = name.as_str().strip_prefix("bs$h") {
                let s_name = JsName::new(format!("s$h{suffix}"));
                if table
                    .get(&s_name)
                    .is_some_and(|it| it.kind == ItemKind::Const)
                {
                    const_items.insert(name.as_str().to_owned());
                }
            }
        }
    }
    const_items
}

/// Returns `true` when `expr` is a strictly pure immutable constant initializer (scalars,
/// arrays/objects/TypedArrays thereof, immutable `ItemKind::Const`/`Fn`/`Vtable` references,
/// static byte-string/dangling-slice constructors, or pure capture-free arrow factories).
fn is_pure_const_item_expr(expr: &Expr, pure_idents: &HashSet<&str>, allow_bigint: bool) -> bool {
    if is_pure_scalar_lit(expr, allow_bigint) {
        return true;
    }
    match expr {
        Expr::Ident(id) => pure_idents.contains(id.as_str()),
        Expr::Array(elems) => elems.iter().all(|e| {
            e.as_value()
                .is_some_and(|v| is_pure_const_item_expr(v, pure_idents, allow_bigint))
        }),
        Expr::Object(_) if bstr_const_slot_lit(expr).is_some() => true,
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| is_pure_const_item_expr(v, pure_idents, allow_bigint)),
        Expr::New(ctor, args) => {
            matches!(
                ctor.as_ref(),
                Expr::Ident(id)
                    if matches!(
                        id.as_str(),
                        "Uint8Array"
                            | "Uint16Array"
                            | "Int32Array"
                            | "Uint32Array"
                            | "Float64Array"
                    )
            ) && matches!(
                args.as_slice(),
                [ArgOrElem::Value(Expr::Array(elems))]
                    if elems.iter().all(|e| {
                        e.as_value().is_some_and(|v| is_pure_scalar_lit(v, false))
                    })
            )
        }
        Expr::Call(..) => matches!(
            ast_util::rt_call(expr),
            Some((
                "bstr_bytes" | "bstr_bytes_const",
                [ArgOrElem::Value(Expr::Str(_))]
            )) | Some((
                "slice_from_parts",
                [
                    ArgOrElem::Value(Expr::Num(_)),
                    ArgOrElem::Value(Expr::Num(_))
                ]
            ))
        ),
        Expr::Arrow(params, ArrowBody::Expr(inner)) => {
            if params.is_empty() {
                is_pure_factory_expr(inner, allow_bigint)
            } else if let Expr::Call(callee, args) = inner.as_ref() {
                matches!(callee.as_ref(), Expr::Ident(id) if pure_idents.contains(id.as_str()))
                    && args.iter().all(|arg| {
                        arg.as_value().is_some_and(|v| match v {
                            Expr::Undefined => true,
                            Expr::Ident(p) => params.contains(p),
                            _ => is_pure_scalar_lit(v, allow_bigint),
                        })
                    })
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Collects every top-level `const`/`let` item name rooted in an assignment target or mutating
/// method call across `lowered` so mutated bindings are never deduplicated, pooled, or compacted.
fn collect_mutated_idents<R: HoistRow>(lowered: &[R]) -> BTreeSet<String> {
    let candidates: HashSet<&str> = lowered
        .iter()
        .filter_map(|row| {
            let entry = row.entry();
            let item = entry.item()?;
            match item.decl {
                Stmt::Const(n, _) | Stmt::Let(n, Some(_)) if n == entry.name().as_str() => {
                    Some(entry.name().as_str())
                }
                _ => None,
            }
        })
        .collect();
    if candidates.is_empty() {
        return BTreeSet::new();
    }

    struct MutScan<'a> {
        candidates: &'a HashSet<&'a str>,
        mutated: HashSet<String>,
    }
    impl MutScan<'_> {
        fn record_ident(&mut self, id: &str) {
            if self.candidates.contains(id) && !self.mutated.contains(id) {
                self.mutated.insert(id.to_owned());
            }
        }

        fn record_root(&mut self, mut expr: &Expr) {
            loop {
                match expr {
                    Expr::Ident(id) => {
                        self.record_ident(id);
                        return;
                    }
                    Expr::Member(inner, _) | Expr::Index(inner, _) => expr = inner,
                    _ => return,
                }
            }
        }
    }
    impl Visit for MutScan<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(id) => self.record_ident(id),
                AssignTarget::Member { object: obj, .. } => {
                    self.record_root(obj);
                    self.visit_expr(obj);
                }
                AssignTarget::Index(obj, idx) => {
                    self.record_root(obj);
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Call(callee, _) = expr {
                if let Expr::Member(obj, method) = callee.as_ref() {
                    if matches!(
                        method.as_str(),
                        "push"
                            | "pop"
                            | "shift"
                            | "unshift"
                            | "splice"
                            | "reverse"
                            | "sort"
                            | "fill"
                            | "copyWithin"
                            | "set"
                            | "delete"
                            | "clear"
                            | "add"
                    ) {
                        self.record_root(obj);
                    }
                }
            }
            walk_expr(self, expr);
        }
    }

    let chunks = par_chunks(lowered.len());
    let partials: Vec<HashSet<String>> = crate::par::map(&chunks, |range| {
        let mut scan = MutScan {
            candidates: &candidates,
            mutated: HashSet::new(),
        };
        for row in &lowered[range.clone()] {
            if let Some(item) = row.entry().item() {
                scan.visit_stmt(item.decl);
            }
        }
        scan.mutated
    });
    let mut out = BTreeSet::new();
    for part in partials {
        out.extend(part);
    }
    out
}

/// Renames free module-level const references in `decl` according to `redirects` (`dup -> canon`),
/// preserving top-level declaration names. Callers verify none of the redirected names are
/// lexically bound inside `decl`.
fn rename_const_refs_in_decl(decl: &mut Stmt, redirects: &BTreeMap<String, String>) -> bool {
    struct Renamer<'a> {
        redirects: &'a BTreeMap<String, String>,
        changed: bool,
    }
    impl jsast::VisitMut for Renamer<'_> {
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Ident(id) = target {
                if let Some(canon) = self.redirects.get(id) {
                    *id = canon.clone();
                    self.changed = true;
                }
                return;
            }
            jsast::walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Ident(id) = expr {
                if let Some(canon) = self.redirects.get(id) {
                    *id = canon.clone();
                    self.changed = true;
                }
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut renamer = Renamer {
        redirects,
        changed: false,
    };
    match decl {
        Stmt::Const(_, init) | Stmt::Let(_, Some(init)) => {
            jsast::VisitMut::visit_expr_mut(&mut renamer, init);
        }
        Stmt::FunctionDecl { body, .. } => {
            jsast::VisitMut::visit_block_mut(&mut renamer, body);
        }
        other => jsast::VisitMut::visit_stmt_mut(&mut renamer, other),
    }
    renamer.changed
}

fn render_const_rhs_key<R: HoistRow>(row: &R) -> Option<(bool, String)> {
    let entry = row.entry();
    let item = entry.item()?;
    let Stmt::Const(_, init_expr) = item.decl else {
        return None;
    };
    let is_u8_slot = entry
        .name()
        .as_str()
        .starts_with(crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX);
    Some((is_u8_slot, init_expr.to_string()))
}

fn find_unsafe_const_redirects<R: HoistRow>(
    lowered: &[R],
    redirects: &BTreeMap<String, String>,
) -> (BTreeSet<String>, Vec<usize>) {
    let chunks = par_chunks(lowered.len());
    let partials: Vec<(BTreeSet<String>, Vec<usize>)> = crate::par::map(&chunks, |range| {
        let mut local_unsafe = BTreeSet::new();
        let mut local_matches = Vec::new();
        for idx in range.clone() {
            let entry = lowered[idx].entry();
            if redirects.contains_key(entry.name().as_str()) {
                continue;
            }
            let Some(item) = entry.item() else { continue };
            let mut local_involved = BTreeSet::new();
            for r in item.refs {
                if let Some(canon) = redirects.get(r.as_str()) {
                    local_involved.insert(r.as_str().to_owned());
                    local_involved.insert(canon.clone());
                }
            }
            if local_involved.is_empty() {
                continue;
            }
            local_matches.push(idx);
            let bound = collect_bound_idents_in_set(item.decl, &local_involved);
            if !bound.is_empty() {
                for r in item.refs {
                    if let Some(canon) = redirects.get(r.as_str()) {
                        if bound.contains(r.as_str()) || bound.contains(canon.as_str()) {
                            local_unsafe.insert(r.as_str().to_owned());
                        }
                    }
                }
            }
        }
        (local_unsafe, local_matches)
    });

    let mut unsafe_dups = BTreeSet::new();
    let mut matching_indices = Vec::new();
    for (part_unsafe, part_matches) in partials {
        unsafe_dups.extend(part_unsafe);
        matching_indices.extend(part_matches);
    }
    (unsafe_dups, matching_indices)
}

/// Deduplicates identical immutable pure `ItemKind::Const` items in `lowered` (e.g. `$cr$h*`,
/// `$ms$h*`, `$msb$h*`, `$fs$h*` emitted across distinct `TypeId`s or element widths with identical
/// JS RHS) while keeping proven-`u8` `$msb$h*` items disjoint from other scalar arrays so `u8`
/// provenance stays unforgeable.
///
/// Respects export boundaries (`!linkage.is_exported()`), source-ordered items (`order.is_none()`),
/// static dependencies, direct mutations, raw-JS tokens, non-lowered baseline references, and
/// lexical shadowing. Returns `(deduped_any, surviving_indices)` for [`seed_table_dedup`].
fn deduplicate_const_items<R: HoistRow>(
    lowered: &mut [R],
    state: &mut HoistProgramState<'_>,
    allow_bigint: bool,
) -> (bool, Vec<usize>) {
    let table = &*state.table;
    let defined = &*state.defined;
    let live = &*state.live;
    let const_items = &mut *state.const_items;
    let exclusions = state.exclusions;
    let mutated_idents = state.mutated_idents;
    let mut pinned: HashSet<&str> = exclusions.raw_tokens.iter().map(String::as_str).collect();
    let eligible_indices: Vec<usize> = {
        let mut pure_idents: HashSet<&str> = const_items.iter().map(String::as_str).collect();
        for (name, item) in table {
            if live.contains(name) && matches!(item.kind, ItemKind::Fn | ItemKind::Vtable) {
                pure_idents.insert(name.as_str());
            }
        }
        let mut lowered_ok: HashSet<&str> = HashSet::with_capacity(lowered.len());
        for row in lowered.iter() {
            match row.entry() {
                LoweredEntry::Retained { name, item } => {
                    lowered_ok.insert(name.as_str());
                    if matches!(item.decl, Stmt::FunctionDecl { .. }) {
                        pure_idents.insert(name.as_str());
                    }
                }
                LoweredEntry::Streamed { name, .. } => {
                    lowered_ok.insert(name.as_str());
                    pure_idents.insert(name.as_str());
                }
                LoweredEntry::Declined { .. } => {}
            }
        }
        for item in table.values() {
            if !live.contains(&item.name) || lowered_ok.contains(item.name.as_str()) {
                continue;
            }
            for r in &item.refs {
                pinned.insert(r.as_str());
            }
        }

        let chunks = par_chunks(lowered.len());
        crate::par::map(&chunks, |range| {
            let mut out = Vec::new();
            for idx in range.clone() {
                let entry = lowered[idx].entry();
                let name = entry.name();
                let Some(item) = entry.item() else { continue };
                if !live.contains(name) || !defined.contains(name) {
                    continue;
                }
                let Stmt::Const(decl_name, init_expr) = item.decl else {
                    continue;
                };
                if decl_name != name.as_str() {
                    continue;
                }
                let Some(t_item) = table.get(name) else {
                    continue;
                };
                if t_item.kind != ItemKind::Const
                    || t_item.linkage.is_exported()
                    || t_item
                        .refs
                        .iter()
                        .any(|r| table.get(r).is_some_and(|dep| dep.kind == ItemKind::Static))
                {
                    continue;
                }
                if mutated_idents.contains(name.as_str())
                    || ast_util::expr_mentions_ident(init_expr, name.as_str())
                    || !is_pure_const_item_expr(init_expr, &pure_idents, allow_bigint)
                {
                    continue;
                }
                out.push(idx);
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    };
    if eligible_indices.is_empty() {
        return (false, Vec::new());
    }

    let mut cached_rhs: Vec<Option<(bool, String)>> =
        if eligible_indices.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&eligible_indices, |&idx| {
                render_const_rhs_key(&lowered[idx])
            })
        } else {
            eligible_indices
                .iter()
                .map(|&idx| render_const_rhs_key(&lowered[idx]))
                .collect()
        };

    // Up to 4 fixpoint rounds so nested const tables referencing deduplicated inner consts also
    // collapse into identical canonical expressions.
    let mut eliminated: BTreeSet<String> = BTreeSet::new();
    let mut dirty_eligible: Vec<usize> = Vec::new();
    let mut deduped_any = false;
    for round in 0..4 {
        if round > 0 {
            if dirty_eligible.is_empty() {
                break;
            }
            if dirty_eligible.len() >= 16 && crate::par::num_threads() > 1 {
                let updated: Vec<Option<(bool, String)>> =
                    crate::par::map(&dirty_eligible, |&pos| {
                        render_const_rhs_key(&lowered[eligible_indices[pos]])
                    });
                for (pos, key) in dirty_eligible.drain(..).zip(updated) {
                    cached_rhs[pos] = key;
                }
            } else {
                for pos in dirty_eligible.drain(..) {
                    cached_rhs[pos] = render_const_rhs_key(&lowered[eligible_indices[pos]]);
                }
            }
        }

        let mut redirects: BTreeMap<String, String> = BTreeMap::new();
        {
            let mut by_rhs: BTreeMap<(bool, &str), Vec<JsName>> = BTreeMap::new();
            for (pos, &idx) in eligible_indices.iter().enumerate() {
                let entry = lowered[idx].entry();
                if eliminated.contains(entry.name().as_str()) {
                    continue;
                }
                let Some((is_u8_slot, rhs_str)) = cached_rhs[pos].as_ref() else {
                    continue;
                };
                by_rhs
                    .entry((*is_u8_slot, rhs_str.as_str()))
                    .or_default()
                    .push(entry.name().clone());
            }
            for (_, mut names) in by_rhs {
                if names.len() < 2 {
                    continue;
                }
                // Prefer pinned names as canonical so external/non-lowered references stay intact,
                // tie-breaking deterministically by JsName order.
                names.sort_by(|a, b| {
                    (!pinned.contains(a.as_str()))
                        .cmp(&(!pinned.contains(b.as_str())))
                        .then_with(|| a.cmp(b))
                });
                let canon = names[0].as_str().to_owned();
                for dup in &names[1..] {
                    if !pinned.contains(dup.as_str()) {
                        redirects.insert(dup.as_str().to_owned(), canon.clone());
                    }
                }
            }
        }
        if redirects.is_empty() {
            break;
        }

        // Reject any redirect whose source or target is lexically shadowed inside an item that
        // references the duplicate const.
        let (unsafe_dups, matching_indices) = find_unsafe_const_redirects(lowered, &redirects);
        for bad in unsafe_dups {
            redirects.remove(&bad);
        }
        if redirects.is_empty() {
            break;
        }

        if round + 1 < 4 {
            for (pos, &idx) in eligible_indices.iter().enumerate() {
                let entry = lowered[idx].entry();
                if eliminated.contains(entry.name().as_str())
                    || redirects.contains_key(entry.name().as_str())
                {
                    continue;
                }
                if entry.item().is_some_and(|item| {
                    item.refs.iter().any(|r| redirects.contains_key(r.as_str()))
                }) {
                    dirty_eligible.push(pos);
                }
            }
        }

        let rewrite_tasks: Vec<(usize, ())> =
            matching_indices.into_iter().map(|idx| (idx, ())).collect();
        par_for_each_indexed_mut(lowered, rewrite_tasks, |item_name, mut lowered_item, ()| {
            if !lowered_item
                .refs
                .iter()
                .any(|r| redirects.contains_key(r.as_str()))
            {
                return;
            }
            if lowered_item
                .decl
                .edit_if_changed(|decl| rename_const_refs_in_decl(decl, &redirects))
            {
                *lowered_item.refs =
                    super::compile::refs_of(lowered_item.decl.as_stmt(), item_name);
            }
        });
        for dup in redirects.keys() {
            eliminated.insert(dup.clone());
            const_items.remove(dup);
        }
        deduped_any = true;
    }

    let surviving: Vec<usize> = eligible_indices
        .into_iter()
        .filter(|&idx| !eliminated.contains(lowered[idx].entry().name().as_str()))
        .collect();
    (deduped_any, surviving)
}

fn seed_dedup_key_for_row<R: HoistRow>(
    row: &R,
    allow_bigint: bool,
    bstr_strings: bool,
) -> Option<(HoistKey, JsName)> {
    let entry = row.entry();
    let item = entry.item()?;
    let Stmt::Const(_, init_expr) = item.decl else {
        return None;
    };
    if matches!(
        init_expr,
        Expr::Arrow(params, ArrowBody::Expr(inner))
            if params.is_empty() && is_pure_factory_expr(inner, allow_bigint)
    ) {
        return Some((
            HoistKey::PureFactory(init_expr.to_string()),
            entry.name().clone(),
        ));
    }
    if bstr_strings {
        if let Expr::Str(s) = init_expr {
            return is_hoistable_bstr(s).then(|| (HoistKey::Bstr(s.clone()), entry.name().clone()));
        }
    }
    if let Some(lit) = bstr_bytes_const_lit(init_expr) {
        return Some((
            HoistKey::BstrBytesConst(lit.to_owned()),
            entry.name().clone(),
        ));
    }
    if let Some(lit) = bstr_const_slot_lit(init_expr) {
        return Some((
            HoistKey::BstrConstSlot(lit.to_owned()),
            entry.name().clone(),
        ));
    }
    if let Some(align) = empty_dangling_slice_align(init_expr) {
        return Some((HoistKey::EmptySlice(align), entry.name().clone()));
    }
    if matches!(init_expr, Expr::Array(_) | Expr::Object(_) | Expr::New(..))
        && !is_location_object(init_expr)
    {
        return Some((
            HoistKey::ScalarArr(init_expr.to_string()),
            entry.name().clone(),
        ));
    }
    None
}

/// Seeds `table_dedup` from surviving pure immutable `ItemKind::Const` items in deterministic
/// `JsName` order so Pass 1 and Pass 2 reuse them instead of emitting duplicate `$hc_*` tables.
fn seed_table_dedup<R: HoistRow>(
    lowered: &[R],
    live: &BTreeSet<JsName>,
    mut surviving: Vec<usize>,
    allow_bigint: bool,
    bstr_strings: bool,
    table_dedup: &mut BTreeMap<HoistKey, JsName>,
) {
    surviving.retain(|&idx| live.contains(lowered[idx].entry().name()));
    surviving.sort_by(|&a, &b| lowered[a].entry().name().cmp(lowered[b].entry().name()));
    let entries: Vec<Option<(HoistKey, JsName)>> =
        if surviving.len() >= 32 && crate::par::num_threads() > 1 {
            crate::par::map(&surviving, |&idx| {
                seed_dedup_key_for_row(&lowered[idx], allow_bigint, bstr_strings)
            })
        } else {
            surviving
                .iter()
                .map(|&idx| seed_dedup_key_for_row(&lowered[idx], allow_bigint, bstr_strings))
                .collect()
        };
    for (key, name) in entries.into_iter().flatten() {
        table_dedup.entry(key).or_insert(name);
    }
}

/// Normalizes a `Location` object's `filename` expression for module-level hoisting, rewriting
/// `__rt.bstr_bytes(...)` to `__rt.bstr_bytes_const(...)`.
fn normalize_location_filename_expr(mut file_expr: Expr, bstr_strings: bool, _opts: &Opts) -> Expr {
    if bstr_strings {
        if let Expr::Call(callee, _) = &mut file_expr {
            if let Expr::Member(ns, method) = callee.as_mut() {
                if matches!(ns.as_ref(), Expr::Ident(id) if id == "__rt") && method == "bstr_bytes"
                {
                    *method = "bstr_bytes_const".to_owned();
                }
            }
        }
    }
    file_expr
}

fn is_shareable_location_filename(expr: &Expr) -> bool {
    matches!(expr, Expr::Call(..)) || matches!(expr, Expr::Str(s) if s.len() >= 4)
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
    used_rt_helper: &'a mut bool,
}

struct DiscoveredFnTables {
    idx: usize,
    shadowed: BTreeSet<String>,
    candidates: Vec<(String, HoistKey, Option<HoistKey>, Expr)>,
}

struct FnTableRewrite {
    shadowed: BTreeSet<String>,
    hoisted_set: BTreeSet<String>,
    replacements: Vec<(String, JsName)>,
}

struct PendingSynthConst {
    name: JsName,
    decl: Stmt,
    needs_bstr_rewrite: bool,
}

fn compact_and_build_synthesized_consts(
    pending: Vec<PendingSynthConst>,
    debug_path: &str,
    allow_hex_u8: bool,
    opts: &Opts,
) -> (Vec<LinkItem>, bool) {
    if pending.is_empty() {
        return (Vec::new(), false);
    }
    let ecma_target = opts.ecma_target();
    let build_one = |mut task: PendingSynthConst| {
        if task.needs_bstr_rewrite {
            crate::lower::bstr::rewrite(&mut task.decl, opts);
        }
        let used_rt = compact_const_stmt(&mut task.decl, ecma_target, allow_hex_u8);
        let item = build_synthesized_link_item_for(
            task.name,
            ItemKind::Const,
            task.decl,
            debug_path,
            opts,
        );
        (item, used_rt)
    };
    let built: Vec<(LinkItem, bool)> = if pending.len() >= 4 && crate::par::num_threads() > 1 {
        crate::par::map_owned(pending, build_one)
    } else {
        pending.into_iter().map(build_one).collect()
    };
    let mut items = Vec::with_capacity(built.len());
    let mut used_rt = false;
    for (item, item_used_rt) in built {
        used_rt |= item_used_rt;
        items.push(item);
    }
    (items, used_rt)
}

fn rename_hoisted_locals(body: &mut [Stmt], replacements: &[(String, JsName)]) {
    if let [(local, hc_name)] = replacements {
        ast_util::rename_ident_stmts(body, local, hc_name.as_str());
        return;
    }
    let mut map: HashMap<&str, &str> = HashMap::with_capacity(replacements.len());
    let mut disjoint = true;
    for (local, hc_name) in replacements {
        if map.insert(local.as_str(), hc_name.as_str()).is_some() {
            disjoint = false;
            break;
        }
    }
    if disjoint
        && replacements
            .iter()
            .all(|(_, hc)| !map.contains_key(hc.as_str()))
    {
        struct MultiRenamer<'a> {
            map: &'a HashMap<&'a str, &'a str>,
        }
        impl jsast::VisitMut for MultiRenamer<'_> {
            fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
                if let AssignTarget::Ident(name) = target {
                    if let Some(&to) = self.map.get(name.as_str()) {
                        *name = to.to_owned();
                    }
                    return;
                }
                jsast::walk_assign_target_mut(self, target);
            }
            fn visit_expr_mut(&mut self, expr: &mut Expr) {
                if let Expr::Ident(name) = expr {
                    if let Some(&to) = self.map.get(name.as_str()) {
                        *name = to.to_owned();
                    }
                    return;
                }
                jsast::walk_expr_mut(self, expr);
            }
        }
        jsast::VisitMut::visit_stmts_mut(&mut MultiRenamer { map: &map }, body);
    } else {
        for (local, hc_name) in replacements {
            ast_util::rename_ident_stmts(body, local, hc_name.as_str());
        }
    }
}

const LOCAL_TABLE_MIN_LEN: usize = 2;

fn discover_fn_tables<R: HoistRow>(
    lowered: &[R],
    const_items: &BTreeSet<String>,
    allow_bigint: bool,
) -> Vec<Vec<DiscoveredFnTables>> {
    let chunks = par_chunks_with(lowered.len(), 16);
    crate::par::map(&chunks, |range| {
        let mut out = Vec::new();
        for idx in range.clone() {
            let Some(lowered_item) = lowered[idx].entry().item() else {
                continue;
            };
            let Stmt::FunctionDecl {
                name: fn_name,
                params,
                body,
            } = lowered_item.decl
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

            let mut candidates: Vec<(String, HoistKey, Option<HoistKey>, Expr)> = Vec::new();
            for local in &declared_locals {
                if !potential.contains(local) {
                    continue;
                }
                let matched = if let Some(arr_expr) = find_read_only_local_init(
                    body,
                    local,
                    allow_bigint,
                    ReadOnlyKind::ScalarTable {
                        min_len: LOCAL_TABLE_MIN_LEN,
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
                if let Some((raw_expr, is_read_only_table)) = matched {
                    let arr_expr = if is_read_only_table {
                        wrap_typed_num_array(raw_expr.clone(), LOCAL_TABLE_MIN_LEN)
                    } else {
                        raw_expr.clone()
                    };
                    let key = HoistKey::ScalarArr(arr_expr.to_string());
                    let raw_key = (is_read_only_table && arr_expr != raw_expr)
                        .then(|| HoistKey::ScalarArr(raw_expr.to_string()));
                    candidates.push((local.clone(), key, raw_key, arr_expr));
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
    })
}

fn apply_local_table_rewrites<R: HoistRow>(
    lowered: &mut [R],
    rewrites: Vec<(usize, FnTableRewrite)>,
    const_items: &BTreeSet<String>,
) {
    par_for_each_indexed_mut(lowered, rewrites, |item_name, mut lowered_item, rewrite| {
        let changed = lowered_item.decl.edit_if_changed(|decl| {
            let Stmt::FunctionDecl { body, .. } = decl else {
                return false;
            };
            let const_env = ConstEnv {
                const_items,
                shadowed: &rewrite.shadowed,
            };
            strip_hoisted_table_stmts(body, &rewrite.hoisted_set, LOCAL_TABLE_MIN_LEN, &const_env);
            rename_hoisted_locals(body, &rewrite.replacements);
            true
        });
        if changed {
            *lowered_item.refs = super::compile::refs_of(lowered_item.decl.as_stmt(), item_name);
        }
    });
}

/// Pass 1: Hoist single-assignment read-only scalar lookup tables (`len >= 2`, including
/// small constant numeric/scalar array literals such as 4-word ASCII bitmasks inside loops),
/// nested constant tables (`len >= 8`, up to depth 3 including immutable `ItemKind::Const`
/// references), and constant slices (`len >= 4`), wrapping flat numeric tables in TypedArrays.
fn hoist_local_tables<R: HoistRow>(lowered: &mut [R], state: &mut TableHoistState<'_>) -> bool {
    let const_items = state.const_items;
    let discovered_chunks = discover_fn_tables(lowered, const_items, state.allow_bigint);

    let mut added_any = false;
    let mut pending_synth: Vec<PendingSynthConst> = Vec::new();
    let mut rewrites: Vec<(usize, FnTableRewrite)> = Vec::new();
    for chunk in discovered_chunks {
        for fn_tables in chunk {
            let mut hoisted_set: BTreeSet<String> = BTreeSet::new();
            let mut replacements: Vec<(String, JsName)> = Vec::new();
            for (local, key, raw_key, arr_expr) in fn_tables.candidates {
                let existing = state
                    .table_dedup
                    .get(&key)
                    .or_else(|| raw_key.as_ref().and_then(|rk| state.table_dedup.get(rk)))
                    .filter(|name| !fn_tables.shadowed.contains(name.as_str()));
                let hc_name = if let Some(existing) = existing {
                    existing.clone()
                } else {
                    let new_name =
                        fresh_item_name("$hc", state.counter, state.table, state.defined);
                    state.defined.insert(new_name.clone());
                    state.live.insert(new_name.clone());
                    pending_synth.push(PendingSynthConst {
                        name: new_name.clone(),
                        decl: jsast::const_(new_name.as_str(), arr_expr),
                        needs_bstr_rewrite: false,
                    });
                    state
                        .table_dedup
                        .entry(key)
                        .or_insert_with(|| new_name.clone());
                    added_any = true;
                    new_name
                };
                hoisted_set.insert(local.clone());
                replacements.push((local, hc_name));
            }
            rewrites.push((
                fn_tables.idx,
                FnTableRewrite {
                    shadowed: fn_tables.shadowed,
                    hoisted_set,
                    replacements,
                },
            ));
        }
    }

    let allow_hex_u8 = !state.defined.contains("Uint8Array");
    let (built_items, synth_used_rt) = compact_and_build_synthesized_consts(
        pending_synth,
        "hoisted constant table",
        allow_hex_u8,
        state.opts,
    );
    *state.used_rt_helper |= synth_used_rt;
    state.synthesized.extend(built_items);

    apply_local_table_rewrites(lowered, rewrites, const_items);
    added_any
}

fn collect_pass2_counts<R: HoistRow>(
    lowered: &[R],
    allow_bigint: bool,
    bstr_strings: bool,
) -> Pass2Collection {
    let collect_chunks = par_chunks(lowered.len());
    let collector_partials: Vec<Pass2Collection> = crate::par::map(&collect_chunks, |range| {
        let mut collector = HoistCollector {
            policy: HoistPolicy {
                allow_bigint,
                bstr_strings,
            },
            in_loop: false,
            counts: BTreeMap::new(),
            unreachable_throws: 0,
            item: CollectorItemState::default(),
        };
        let mut item_hits = Vec::new();
        for idx in range.clone() {
            if let Some(lowered_item) = lowered[idx].entry().item() {
                collector.reset_item(lowered_item.decl);
                collector.visit_stmt(lowered_item.decl);
                if let Some(hit) = collector.take_item_hit(idx) {
                    item_hits.push(hit);
                }
            }
        }
        Pass2Collection {
            counts: collector.counts,
            unreachable_throws: collector.unreachable_throws,
            item_hits,
        }
    });
    let mut counts: BTreeMap<HoistKey, (Expr, ConstUsage)> = BTreeMap::new();
    let mut unreachable_throws = 0usize;
    let mut item_hits = Vec::new();
    for part in collector_partials {
        unreachable_throws += part.unreachable_throws;
        for (key, (expr, usage)) in part.counts {
            let entry = counts
                .entry(key)
                .or_insert_with(|| (expr, ConstUsage::default()));
            entry.1.count += usage.count;
            entry.1.in_loop |= usage.in_loop;
        }
        item_hits.extend(part.item_hits);
    }
    Pass2Collection {
        counts,
        unreachable_throws,
        item_hits,
    }
}

fn raw_loc_file_key(expr: &Expr) -> Option<(Option<&str>, &str)> {
    match expr {
        Expr::Str(s) => Some((None, s.as_str())),
        _ => match ast_util::rt_call(expr) {
            Some((m @ ("bstr_bytes" | "bstr_bytes_const"), [ArgOrElem::Value(Expr::Str(s))])) => {
                Some((Some(m), s.as_str()))
            }
            _ => None,
        },
    }
}

fn normalize_location_filename_cached<'a>(
    file_expr: &'a Expr,
    bstr_strings: bool,
    opts: &Opts,
    cache: &mut HashMap<(Option<&'a str>, &'a str), (Expr, String)>,
) -> (Expr, String) {
    if let Some(key) = raw_loc_file_key(file_expr) {
        return cache
            .entry(key)
            .or_insert_with(|| {
                let norm = normalize_location_filename_expr(file_expr.clone(), bstr_strings, opts);
                let norm_key = norm.to_string();
                (norm, norm_key)
            })
            .clone();
    }
    let norm = normalize_location_filename_expr(file_expr.clone(), bstr_strings, opts);
    let norm_key = norm.to_string();
    (norm, norm_key)
}

fn count_shareable_location_filenames<'a>(
    counts: &'a BTreeMap<HoistKey, (Expr, ConstUsage)>,
    table_dedup: &BTreeMap<HoistKey, JsName>,
    bstr_strings: bool,
    opts: &Opts,
    norm_cache: &mut HashMap<(Option<&'a str>, &'a str), (Expr, String)>,
) -> BTreeMap<String, (Expr, usize)> {
    let mut seen_norm_locs: BTreeSet<String> = BTreeSet::new();
    let mut loc_file_counts: BTreeMap<String, (Expr, usize)> = BTreeMap::new();
    for (key, (expr, _)) in counts {
        if !matches!(key, HoistKey::Loc(_)) || table_dedup.contains_key(key) {
            continue;
        }
        if let Expr::Object(entries) = expr {
            if let Some((_, file_expr)) = entries.first() {
                let (norm, norm_key) =
                    normalize_location_filename_cached(file_expr, bstr_strings, opts, norm_cache);
                let mut norm_entries = entries.clone();
                norm_entries[0].1 = norm.clone();
                if !seen_norm_locs.insert(Expr::Object(norm_entries).to_string()) {
                    continue;
                }
                if is_shareable_location_filename(&norm) {
                    let slot = loc_file_counts.entry(norm_key).or_insert((norm, 0));
                    slot.1 += 1;
                }
            }
        }
    }
    loc_file_counts
}

struct Pass2RewriteCfg<'a> {
    allow_bigint: bool,
    bstr_strings: bool,
    const_map: &'a BTreeMap<HoistKey, JsName>,
    unreachable_fn: Option<&'a JsName>,
}

fn rewrite_pass2_items<R: HoistRow>(
    lowered: &mut [R],
    item_hits: Vec<Pass2ItemHit>,
    cfg: &Pass2RewriteCfg<'_>,
) {
    if cfg.const_map.is_empty() && cfg.unreachable_fn.is_none() {
        return;
    }
    let seeded_targets: BTreeSet<String> = cfg
        .const_map
        .values()
        .filter(|name| !name.as_str().starts_with("$hc_"))
        .map(|name| name.as_str().to_owned())
        .collect();
    let has_any_bstr_const =
        cfg.bstr_strings && cfg.const_map.keys().any(|k| matches!(k, HoistKey::Bstr(_)));
    let has_seeded_bstr_const = cfg.bstr_strings
        && cfg
            .const_map
            .iter()
            .any(|(k, v)| matches!(k, HoistKey::Bstr(_)) && !v.as_str().starts_with("$hc_"));

    let mut rewrite_tasks: Vec<(usize, (bool, bool))> = Vec::new();
    for hit in item_hits {
        let item_name = lowered[hit.idx].entry().name().as_str();
        let mut needs_rewrite = hit.has_unreachable && cfg.unreachable_fn.is_some();
        let mut needs_shadowed = false;
        let mut has_unhoisted_scalar_arr = false;
        let mut has_self_target = false;
        for key in &hit.keys {
            if let Some(target) = cfg.const_map.get(key) {
                needs_rewrite = true;
                if !target.as_str().starts_with("$hc_") {
                    needs_shadowed = true;
                }
                if target.as_str() == item_name {
                    has_self_target = true;
                }
            } else if matches!(key, HoistKey::ScalarArr(_)) {
                has_unhoisted_scalar_arr = true;
            }
        }
        if has_unhoisted_scalar_arr && has_any_bstr_const {
            needs_rewrite = true;
            if has_seeded_bstr_const {
                needs_shadowed = true;
            }
        }
        if has_self_target && has_seeded_bstr_const {
            needs_shadowed = true;
        }
        if needs_rewrite {
            rewrite_tasks.push((hit.idx, (hit.has_u8_lut, needs_shadowed)));
        }
    }

    par_for_each_indexed_mut(
        lowered,
        rewrite_tasks,
        |item_name, mut lowered_item, (allow_u8_lut, needs_shadowed)| {
            let shadowed = if needs_shadowed {
                collect_bound_idents_in_set(lowered_item.decl.as_stmt(), &seeded_targets)
            } else {
                BTreeSet::new()
            };
            let changed = lowered_item.decl.edit_if_changed(|decl| {
                let mut rewriter = HoistRewriter {
                    policy: HoistPolicy {
                        allow_bigint: cfg.allow_bigint,
                        bstr_strings: cfg.bstr_strings,
                    },
                    allow_u8_lut,
                    in_fn_body: false,
                    mutated_slice_locals: None,
                    current_item: item_name.as_str(),
                    shadowed,
                    const_map: cfg.const_map,
                    unreachable_fn: cfg.unreachable_fn,
                    changed: false,
                };
                rewriter.rewrite_stmt(decl);
                rewriter.changed
            });
            if changed {
                *lowered_item.refs =
                    super::compile::refs_of(lowered_item.decl.as_stmt(), item_name);
            }
        },
    );
}

/// Compact read-only facts extracted from a `hoist_consts`-free item before dropping its
/// `jsast::Stmt` AST.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct HoistSkippedItemFacts {
    bigint_excluded: BTreeSet<String>,
    tag_bad_strings: BTreeSet<String>,
    mutated_idents: BTreeSet<String>,
    bound_idents: BTreeSet<String>,
}

/// Program-wide accumulator of read-only facts across all items whose `jsast::Stmt` ASTs were
/// finalized and dropped before [`run_sparse`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct HoistSkippedSummary {
    bigint_excluded: BTreeSet<String>,
    tag_bad_strings: BTreeSet<String>,
    mutated_idents: BTreeSet<String>,
    live_bound_idents: BTreeSet<String>,
    dead_bound_idents: BTreeSet<String>,
}

impl HoistSkippedSummary {
    /// Merges one skipped item's read-only facts into this program-wide summary.
    pub(crate) fn absorb(&mut self, facts: HoistSkippedItemFacts, is_live: bool) {
        self.bigint_excluded.extend(facts.bigint_excluded);
        self.tag_bad_strings.extend(facts.tag_bad_strings);
        self.mutated_idents.extend(facts.mutated_idents);
        if is_live {
            self.live_bound_idents.extend(facts.bound_idents);
        } else {
            self.dead_bound_idents.extend(facts.bound_idents);
        }
    }

    /// Merges two worker-local summaries deterministically.
    #[cfg(test)]
    pub(crate) fn merge(&mut self, other: Self) {
        self.bigint_excluded.extend(other.bigint_excluded);
        self.tag_bad_strings.extend(other.tag_bad_strings);
        self.mutated_idents.extend(other.mutated_idents);
        self.live_bound_idents.extend(other.live_bound_idents);
        self.dead_bound_idents.extend(other.dead_bound_idents);
    }
}

/// Result of pre-scanning a lowered item before Stage 6 (`hoist_consts::run`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum HoistPreScan {
    /// `hoist_consts::run` may collect counts from, depend on, or rewrite this item; retain its
    /// `jsast::Stmt` until after `hoist_consts`.
    Retain,
    /// Proven untouched by every sub-pass of `hoist_consts::run` (never mutated, never increments
    /// any hoist count). Absorb the returned facts into [`HoistSkippedSummary`] and drop the
    /// `Stmt` immediately.
    Skip(HoistSkippedItemFacts),
}

fn is_fixed_blacklisted_bigint_prop(name: &str) -> bool {
    matches!(
        name,
        "_0" | "_1"
            | "_2"
            | "_3"
            | "_4"
            | "_5"
            | "_6"
            | "_7"
            | "_8"
            | "_9"
            | "TAG"
            | "buf"
            | "off"
            | "len"
            | "sc"
            | "ptr"
            | "meta"
            | mires_jsast::ptr::BUF
            | mires_jsast::ptr::OFF
            | mires_jsast::ptr::LEN
            | mires_jsast::ptr::SCALE
            | mires_jsast::ptr::WINDOW
            | mires_jsast::ptr::PTR
            | mires_jsast::ptr::META
    ) || name.ends_with("$lo")
        || name.ends_with("$hi")
        || name.ends_with("$l0")
        || name.ends_with("$l1")
        || name.ends_with("$l2")
        || name.ends_with("$l3")
}

fn record_bigint_excluded(out: &mut BTreeSet<String>, name: &str) {
    if let Some(base) = name
        .strip_suffix("$lo")
        .or_else(|| name.strip_suffix("$hi"))
        .or_else(|| name.strip_suffix("$l0"))
        .or_else(|| name.strip_suffix("$l1"))
        .or_else(|| name.strip_suffix("$l2"))
        .or_else(|| name.strip_suffix("$l3"))
    {
        if !is_fixed_blacklisted_bigint_prop(base) {
            out.insert(base.to_owned());
        }
    } else if !is_fixed_blacklisted_bigint_prop(name) {
        out.insert(name.to_owned());
    }
}

fn is_fixed_bad_tag_str(s: &str) -> bool {
    matches!(s, "Ok" | "Err" | "Ready" | "Pending" | "")
}

fn is_packed_bigint_bitor(expr: &Expr) -> bool {
    match expr {
        Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Neg, inner) => is_packed_bigint_bitor(inner),
        Expr::Call(callee, _) => matches!(callee.as_ref(), Expr::Ident(n) if n == "BigInt"),
        Expr::Binary(jsast::BinOp::Shl, l, _) => is_packed_bigint_bitor(l),
        Expr::Binary(jsast::BinOp::BitOr, l, r) => {
            is_packed_bigint_bitor(l) || is_packed_bigint_bitor(r)
        }
        _ => false,
    }
}

pub(super) fn rhs_may_be_packed_bigint_or_copy(expr: &Expr, prop: &str) -> bool {
    match expr {
        Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Neg, inner) => rhs_may_be_packed_bigint_or_copy(inner, prop),
        Expr::Call(callee, _) => matches!(callee.as_ref(), Expr::Ident(n) if n == "BigInt"),
        Expr::Binary(jsast::BinOp::BitOr, l, r) => {
            matches!(l.as_ref(), Expr::Binary(jsast::BinOp::Shl, ..))
                || matches!(r.as_ref(), Expr::Binary(jsast::BinOp::Shl, ..))
                || is_packed_bigint_bitor(l)
                || is_packed_bigint_bitor(r)
        }
        Expr::Member(_, k) => k == prop,
        _ => false,
    }
}

fn is_potential_local_table_rhs(rhs: &Expr) -> bool {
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

fn is_tag_str_eq(l: &Expr, r: &Expr) -> bool {
    matches!(
        (l, r),
        (Expr::Member(_, k), Expr::Str(_)) | (Expr::Str(_), Expr::Member(_, k)) if k == "TAG"
    )
}

fn is_mutating_method_name(method: &str) -> bool {
    matches!(
        method,
        "push"
            | "pop"
            | "shift"
            | "unshift"
            | "splice"
            | "reverse"
            | "sort"
            | "fill"
            | "copyWithin"
            | "set"
            | "delete"
            | "clear"
            | "add"
    )
}

fn record_mutated_root(out: &mut BTreeSet<String>, mut expr: &Expr) {
    loop {
        match expr {
            Expr::Ident(id) => {
                out.insert(id.clone());
                return;
            }
            Expr::Member(inner, _) | Expr::Index(inner, _) => expr = inner,
            _ => return,
        }
    }
}

fn is_known_non_const_global(name: &str) -> bool {
    matches!(
        name,
        "__rt"
            | "Array"
            | "ArrayBuffer"
            | "BigInt"
            | "BigInt64Array"
            | "BigUint64Array"
            | "Boolean"
            | "DataView"
            | "Error"
            | "Float32Array"
            | "Float64Array"
            | "Function"
            | "Infinity"
            | "Int16Array"
            | "Int32Array"
            | "Int8Array"
            | "JSON"
            | "Map"
            | "Math"
            | "NaN"
            | "Number"
            | "Object"
            | "Promise"
            | "Proxy"
            | "RangeError"
            | "Reflect"
            | "RegExp"
            | "Set"
            | "String"
            | "Symbol"
            | "TextDecoder"
            | "TextEncoder"
            | "TypeError"
            | "Uint16Array"
            | "Uint32Array"
            | "Uint8Array"
            | "Uint8ClampedArray"
            | "console"
            | "globalThis"
            | "isFinite"
            | "isNaN"
            | "parseFloat"
            | "parseInt"
            | "undefined"
    ) || crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
        || name.starts_with(crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX)
        || name.starts_with("$soa_")
}

fn ref_may_be_const_or_static(name: &JsName, table: &BTreeMap<JsName, LinkItem>) -> bool {
    if let Some(item) = table.get(name) {
        return !matches!(item.kind, ItemKind::Fn | ItemKind::Import | ItemKind::Alloc);
    }
    !is_known_non_const_global(name.as_str())
}

struct HoistPreScanner {
    policy: HoistPolicy,
    retain: bool,
    facts: HoistSkippedItemFacts,
}

impl Visit for HoistPreScanner {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.retain {
            return;
        }
        match stmt {
            Stmt::Throw(e) if is_unreachable_abort_expr(e) => {
                self.retain = true;
                return;
            }
            Stmt::Switch(Expr::Member(_, prop), cases) if prop == "TAG" => {
                if cases
                    .iter()
                    .any(|c| c.tests().any(|t| matches!(t, Expr::Str(_))))
                {
                    self.retain = true;
                    return;
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs {
                AssignTarget::Ident(_) if is_potential_local_table_rhs(rhs) => {
                    self.retain = true;
                    return;
                }
                AssignTarget::Member { prop: k, .. } => {
                    let k = k.as_str();
                    if k == "TAG" && matches!(rhs.as_ref(), Expr::Str(_)) {
                        self.retain = true;
                        return;
                    }
                    if (!is_fixed_blacklisted_bigint_prop(k)
                        || k.ends_with("$lo")
                        || k.ends_with("$hi")
                        || k.ends_with("$l0")
                        || k.ends_with("$l1")
                        || k.ends_with("$l2")
                        || k.ends_with("$l3"))
                        && rhs_may_be_packed_bigint_or_copy(rhs, k)
                    {
                        self.retain = true;
                        return;
                    }
                }
                _ => {}
            },
            Stmt::ExprStmt(Expr::Seq(items)) => {
                if items.iter().any(|item| {
                    matches!(
                        item,
                        Expr::Assign(AssignTarget::Ident(_), rhs)
                            if is_potential_local_table_rhs(rhs)
                    )
                }) {
                    self.retain = true;
                    return;
                }
            }
            Stmt::Let(n, init) => {
                self.facts.bound_idents.insert(n.clone());
                if init.as_ref().is_some_and(is_potential_local_table_rhs) {
                    self.retain = true;
                    return;
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    self.facts.bound_idents.insert(n.clone());
                    if init.as_ref().is_some_and(is_potential_local_table_rhs) {
                        self.retain = true;
                        return;
                    }
                }
            }
            Stmt::Const(n, _) => {
                self.facts.bound_idents.insert(n.clone());
            }
            Stmt::TryCatch { binding, .. } => {
                self.facts.bound_idents.insert(binding.clone());
            }
            Stmt::FunctionDecl { name, params, .. } => {
                self.facts.bound_idents.insert(name.clone());
                self.facts.bound_idents.extend(params.iter().cloned());
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.retain {
            return;
        }
        match target {
            AssignTarget::Ident(id) => {
                self.facts.mutated_idents.insert(id.clone());
            }
            AssignTarget::Member {
                object: obj,
                prop: k,
            } => {
                record_mutated_root(&mut self.facts.mutated_idents, obj);
                record_bigint_excluded(&mut self.facts.bigint_excluded, k.as_str());
                self.visit_expr(obj);
            }
            AssignTarget::Index(obj, idx) => {
                record_mutated_root(&mut self.facts.mutated_idents, obj);
                self.visit_expr(obj);
                self.visit_expr(idx);
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.retain {
            return;
        }
        match expr {
            Expr::Raw(_) => {
                self.retain = true;
                return;
            }
            Expr::BigInt(_) if !self.policy.allow_bigint => {
                self.retain = true;
                return;
            }
            Expr::Str(s) => {
                if self.policy.bstr_strings && is_hoistable_bstr(s) {
                    self.retain = true;
                    return;
                }
                if !is_fixed_bad_tag_str(s) {
                    self.facts.tag_bad_strings.insert(s.clone());
                }
                record_bigint_excluded(&mut self.facts.bigint_excluded, s);
                return;
            }
            Expr::Object(entries) => {
                if is_location_object(expr) || bstr_const_slot_lit(expr).is_some() {
                    self.retain = true;
                    return;
                }
                for (k, v) in entries {
                    let k = k.as_str();
                    if k == "TAG" && matches!(v, Expr::Str(_)) {
                        self.retain = true;
                        return;
                    }
                    if !is_fixed_blacklisted_bigint_prop(k)
                        && rhs_may_be_packed_bigint_or_copy(v, k)
                    {
                        self.retain = true;
                        return;
                    }
                    record_bigint_excluded(&mut self.facts.bigint_excluded, k);
                }
            }
            Expr::Assign(AssignTarget::Member { prop: k, .. }, rhs)
                if k == "TAG" && matches!(rhs.as_ref(), Expr::Str(_)) =>
            {
                self.retain = true;
                return;
            }
            Expr::Binary(jsast::BinOp::StrictEq | jsast::BinOp::StrictNe, l, r)
                if is_tag_str_eq(l, r) =>
            {
                self.retain = true;
                return;
            }
            Expr::Member(obj, k) => {
                if matches!(obj.as_ref(), Expr::Ident(n) if n == "BigInt") && k == "asIntN" {
                    self.retain = true;
                    return;
                }
                record_bigint_excluded(&mut self.facts.bigint_excluded, k);
            }
            Expr::Index(obj, _)
                if is_u8_lut_lit(obj) || is_scalar_array_lit(obj, 2, self.policy.allow_bigint) =>
            {
                self.retain = true;
                return;
            }
            Expr::Arrow(params, body) => {
                if params.is_empty()
                    && matches!(
                        body,
                        ArrowBody::Expr(inner) if is_pure_factory_expr(inner, self.policy.allow_bigint)
                    )
                {
                    self.retain = true;
                    return;
                }
                self.facts.bound_idents.extend(params.iter().cloned());
            }
            Expr::Call(callee, args) => {
                if bstr_bytes_const_call_lit(callee, args).is_some()
                    || empty_dangling_slice_call_align(callee, args).is_some()
                {
                    self.retain = true;
                    return;
                }
                if let Some((helper, rt_args)) = ast_util::rt_call(expr) {
                    if let Some(dag_idx) = pod_dag_arg_index(helper) {
                        if matches!(
                            rt_args.get(dag_idx),
                            Some(ArgOrElem::Value(dag_expr)) if is_pod_dag_lit(dag_expr)
                        ) {
                            self.retain = true;
                            return;
                        }
                    }
                }
                if let Expr::Member(obj, method) = callee.as_ref() {
                    if is_mutating_method_name(method) {
                        record_mutated_root(&mut self.facts.mutated_idents, obj);
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Pre-scans `decl` (for item `name` with free references `refs`) to determine whether [`run`] or
/// [`run_sparse`] (plus Stage 6 ES2018 BigInt hoisting) can ever rewrite it or collect hoist
/// counts from it.
///
/// Soundness invariant: if this returns [`HoistPreScan::Skip`], every sub-pass of
/// `hoist_consts::run` is guaranteed never to mutate `decl` and never to increment any hoist
/// count, table count, or unreachable-throw count from `decl`; absorbing the returned
/// [`HoistSkippedItemFacts`] into [`HoistSkippedSummary`] makes [`run_sparse`] bit-for-bit
/// identical to [`run`].
pub(crate) fn prescan_item_for_hoist_consts(
    name: &JsName,
    decl: &Stmt,
    refs: &BTreeSet<JsName>,
    has_hoisted_consts: bool,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    fat_str: bool,
) -> HoistPreScan {
    if !opts.is_optimized() {
        return HoistPreScan::Skip(HoistSkippedItemFacts::default());
    }
    if has_hoisted_consts {
        return HoistPreScan::Retain;
    }
    let Stmt::FunctionDecl {
        name: fn_name,
        params,
        body,
    } = decl
    else {
        return HoistPreScan::Retain;
    };
    if fn_name != name.as_str() {
        return HoistPreScan::Retain;
    }
    if refs.iter().any(|r| ref_may_be_const_or_static(r, table)) {
        return HoistPreScan::Retain;
    }

    let mut scanner = HoistPreScanner {
        policy: HoistPolicy {
            allow_bigint: opts.ecma_target().supports_bigint_literals(),
            bstr_strings: !fat_str,
        },
        retain: false,
        facts: HoistSkippedItemFacts {
            bound_idents: params.iter().cloned().collect(),
            ..HoistSkippedItemFacts::default()
        },
    };
    scanner.visit_stmts(body);
    if scanner.retain {
        HoistPreScan::Retain
    } else {
        HoistPreScan::Skip(scanner.facts)
    }
}

/// Compact per-item hoist scan predicate allowing Stage 5 (`lower_all`) to finalize and
/// immediately drop `jsast::Stmt` trees for items that `hoist_consts::run` can provably never
/// rewrite or collect counts from.
#[cfg(test)]
pub(crate) fn item_may_be_rewritten_by_hoist_consts(
    name: &JsName,
    decl: &Stmt,
    refs: &BTreeSet<JsName>,
    has_hoisted_consts: bool,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    fat_str: bool,
) -> bool {
    matches!(
        prescan_item_for_hoist_consts(name, decl, refs, has_hoisted_consts, table, opts, fat_str,),
        HoistPreScan::Retain
    )
}

/// Sparse equivalent of [`run`] that operates directly in place on [`super::compile::PhaseCRow`]
/// entries where hoist-free items have already dropped their `jsast::Stmt` ASTs, preserving
/// canonical iteration order and producing bit-for-bit identical output to [`run`].
pub(crate) fn run_sparse<C: Send + Sync>(
    table: &mut BTreeMap<JsName, LinkItem>,
    entries: &mut [super::compile::PhaseCRow<C>],
    skipped: &HoistSkippedSummary,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> bool {
    run_inner(table, entries, defined, live, opts, fat_str, Some(skipped))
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
    run_inner(table, lowered, defined, live, opts, fat_str, None)
}

fn run_inner<R: HoistRow>(
    table: &mut BTreeMap<JsName, LinkItem>,
    lowered: &mut [R],
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    skipped: Option<&HoistSkippedSummary>,
) -> bool {
    if !opts.is_optimized() {
        return false;
    }

    // Whole-program `BigInt` object property `(lo, hi)` splitting and internal enum `TAG` integer
    // encoding run before Pass 1 and Pass 2 so hoisted nested tables receive split `(lo, hi)`
    // properties and integer `TAG`s in lockstep with their readers, and eliminated `BigInt`
    // constants are never hoisted as ES2018 `BigInt("...")` bindings.
    let mut exclusions = collect_program_exclusions(table, lowered, live);
    if let Some(skipped) = skipped {
        exclusions
            .boundary_fields
            .extend(skipped.bigint_excluded.iter().cloned());
        exclusions
            .boundary_variants
            .extend(skipped.tag_bad_strings.iter().cloned());
    }
    split_bigint_props(table, live, lowered, &exclusions, opts);
    encode_internal_tags(lowered, &exclusions);

    let mut counter = 0usize;
    let mut fn_counter = 0usize;
    let mut synthesized: Vec<LinkItem> = Vec::new();
    let mut table_dedup: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    let mut used_rt_helper = false;
    let allow_bigint = opts.ecma_target().supports_bigint_literals();
    let bstr_strings = !fat_str;
    let mut const_items = collect_immutable_const_items(table, defined, live, opts, fat_str);
    let mut mutated_idents = collect_mutated_idents(lowered);
    if let Some(skipped) = skipped {
        mutated_idents.extend(skipped.mutated_idents.iter().cloned());
    }

    // Deduplicate identical pure immutable `ItemKind::Const` items (`$cr$h*`, `$ms$h*`, `$msb$h*`,
    // `$fs$h*`) against each other, pool small immutable slice-backing arrays into shared `$sp_b` /
    // `$sp_i` buffers before Pass 1 so nested hoisted tables reference the shared pool directly,
    // and then seed `table_dedup` from all surviving pure immutable const items.
    let (mut added_any, surviving_consts, pool_outcome) = {
        let mut prog = HoistProgramState {
            table,
            defined,
            live,
            const_items: &mut const_items,
            exclusions: &exclusions,
            mutated_idents: &mutated_idents,
        };
        let (deduped_any, surviving) = deduplicate_const_items(lowered, &mut prog, allow_bigint);
        let pool_outcome = pool_small_slice_consts(lowered, &mut prog, opts, skipped);
        (deduped_any, surviving, pool_outcome)
    };
    added_any |= pool_outcome.added_any;
    used_rt_helper |= pool_outcome.used_rt_helper;
    seed_table_dedup(
        lowered,
        live,
        surviving_consts,
        allow_bigint,
        bstr_strings,
        &mut table_dedup,
    );

    added_any |= hoist_local_tables(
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
            used_rt_helper: &mut used_rt_helper,
        },
    );

    // Pass 2: Expression constants (`Location` objects, inline `[...][i]`, inline `new Uint8Array([...])[i]`
    // LUTs, capture-free `() => <const>`) and shared unreachable-abort outlining. ES2018 BigInt
    // constants are hoisted afterwards by `lower::bigint::hoist` with load-safe `$BI_ok` / `$BI_no()` guards.
    let pass2 = collect_pass2_counts(lowered, allow_bigint, bstr_strings);
    let counts = pass2.counts;
    let unreachable_throws = pass2.unreachable_throws;

    let mut const_map: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    let mut pending_const_synth: Vec<PendingSynthConst> = Vec::new();

    // Count normalized `Location.filename` expressions across distinct qualifying `Location`
    // records so any filename shared by `>= 2` hoisted locations is emitted once as
    // `const $fn_N = ...;`.
    let mut norm_loc_files: HashMap<(Option<&str>, &str), (Expr, String)> = HashMap::new();
    let loc_file_counts = count_shareable_location_filenames(
        &counts,
        &table_dedup,
        bstr_strings,
        opts,
        &mut norm_loc_files,
    );
    let mut loc_file_consts: BTreeMap<String, JsName> = BTreeMap::new();
    for (norm_key, (norm_expr, count)) in loc_file_counts {
        if count < 2 {
            continue;
        }
        let fn_name = fresh_item_name("$fn", &mut fn_counter, table, defined);
        defined.insert(fn_name.clone());
        live.insert(fn_name.clone());
        pending_const_synth.push(PendingSynthConst {
            name: fn_name.clone(),
            decl: jsast::const_(fn_name.as_str(), norm_expr),
            needs_bstr_rewrite: false,
        });
        loc_file_consts.insert(norm_key, fn_name);
        added_any = true;
    }

    for (key, (expr, usage)) in &counts {
        if !key.qualifies(expr, *usage) {
            continue;
        }
        if matches!(key, HoistKey::Loc(_)) {
            let mut loc_expr = expr.clone();
            if let (Expr::Object(orig_entries), Expr::Object(entries)) = (expr, &mut loc_expr) {
                if let (Some((_, orig_file_expr)), Some((_, file_expr))) =
                    (orig_entries.first(), entries.first_mut())
                {
                    let (norm, norm_key) = normalize_location_filename_cached(
                        orig_file_expr,
                        bstr_strings,
                        opts,
                        &mut norm_loc_files,
                    );
                    *file_expr = if let Some(fn_name) = loc_file_consts.get(&norm_key) {
                        Expr::Ident(fn_name.as_str().to_owned())
                    } else {
                        norm
                    };
                }
            }
            let dedup_key = HoistKey::Loc(loc_expr.to_string());
            let hc_name = if let Some(existing) = table_dedup.get(&dedup_key) {
                existing.clone()
            } else {
                let new_name = fresh_item_name("$hc", &mut counter, table, defined);
                defined.insert(new_name.clone());
                live.insert(new_name.clone());
                let decl = jsast::const_(new_name.as_str(), loc_expr);
                pending_const_synth.push(PendingSynthConst {
                    name: new_name.clone(),
                    decl,
                    needs_bstr_rewrite: false,
                });
                table_dedup.insert(dedup_key, new_name.clone());
                added_any = true;
                new_name
            };
            const_map.insert(key.clone(), hc_name);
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
        let raw_dedup_key = matches!(key, HoistKey::ScalarArr(_))
            .then(|| (init_expr != *expr).then(|| HoistKey::ScalarArr(expr.to_string())))
            .flatten();
        let existing = table_dedup
            .get(&dedup_key)
            .or_else(|| raw_dedup_key.as_ref().and_then(|rk| table_dedup.get(rk)));
        let hc_name = if let Some(existing) = existing {
            existing.clone()
        } else {
            let new_name = fresh_item_name("$hc", &mut counter, table, defined);
            defined.insert(new_name.clone());
            live.insert(new_name.clone());
            if matches!(key, HoistKey::EmptySlice(_)) {
                used_rt_helper = true;
            }
            pending_const_synth.push(PendingSynthConst {
                name: new_name.clone(),
                decl: jsast::const_(new_name.as_str(), init_expr),
                needs_bstr_rewrite: key.needs_bstr_rewrite(bstr_strings),
            });
            table_dedup.insert(dedup_key, new_name.clone());
            added_any = true;
            new_name
        };
        const_map.insert(key.clone(), hc_name);
    }

    let allow_hex_u8 = !defined.contains("Uint8Array");
    let (built_consts, const_used_rt) = compact_and_build_synthesized_consts(
        pending_const_synth,
        "hoisted constant",
        allow_hex_u8,
        opts,
    );
    used_rt_helper |= const_used_rt;
    synthesized.extend(built_consts);

    let unreachable_fn = if unreachable_throws >= 2 {
        let ur_name = fresh_item_name("$ur", &mut counter, table, defined);
        defined.insert(ur_name.clone());
        live.insert(ur_name.clone());
        let decl = unreachable_abort_helper_decl(ur_name.as_str());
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

    rewrite_pass2_items(
        lowered,
        pass2.item_hits,
        &Pass2RewriteCfg {
            allow_bigint,
            bstr_strings,
            const_map: &const_map,
            unreachable_fn: unreachable_fn.as_ref(),
        },
    );

    // Install synthesized items before Pass 3 so `upgrade_readonly_static_int_arrays` sees any
    // module-level backing arrays referenced by hoisted `$hc_*` tables (e.g. `$ms$h*` inside
    // `{ $b: $ms$h..., $o: 0, $l: 5 }`) and does not re-wrap them into mismatched TypedArrays.
    for item in synthesized {
        table.insert(item.name.clone(), item);
    }

    // Pass 3: Upgrade internal read-only top-level integer static array items (`CRCT`, `DEO`, etc.)
    // to `const NAME = new <TypedArray>([...])`, and fold constant-indexed reads of read-only
    // `BigInt` lookup tables (e.g. SHA-512 `K64`) directly into signed-`Int32` `(lo, hi)` literals.
    upgrade_readonly_static_int_arrays(table, lowered, live, &exclusions, skipped);
    fold_readonly_bigint_tables(table, lowered, live, &exclusions, skipped);

    // Pass 4: Compact immutable constant tables (`hex_u8`, `hex_u8_tuples`, `hex_u64`,
    // `av46_pairs`) across lowered `const` / immutable `static` initializers and large unpooled
    // proven-`u8` slice backing arrays.
    // Pass 5: Fold redundant `ArrayBuffer.isView` / constructor / length guards over immutable
    // exact-length top-level `TypedArray` tables (e.g. static `Uint8Array` LUTs) and their local
    // aliases, refreshing item refs so dead `__rt.array_ref` fallbacks can tree-shake away.
    {
        let prog = HoistProgramState {
            table,
            defined,
            live,
            const_items: &mut const_items,
            exclusions: &exclusions,
            mutated_idents: &mutated_idents,
        };
        used_rt_helper |= compact_const_tables(lowered, &prog, opts, skipped);
        fold_known_typed_array_guards(lowered, &prog);
    }

    // In external-ESM-shim mode, `__rt` is a linkable import item in `defined`; if compact
    // decoding introduced the first `__rt.*` call in the program, mark `__rt` live and signal
    // reachability recomputation.
    if used_rt_helper {
        let rt_name = JsName::new("__rt".to_owned());
        if defined.contains(&rt_name) && live.insert(rt_name) {
            added_any = true;
        }
    }

    added_any
}

fn unreachable_abort_helper_decl(name: &str) -> Stmt {
    let abort_expr = jsast::rt_call(
        "abort_error",
        vec![jsast::new(
            jsast::id("Error"),
            vec![jsast::string("mires: entered unreachable code")],
        )],
    );
    jsast::function(name, Vec::new(), vec![Stmt::Return(Some(abort_expr))])
}

fn render_canonical_body(decl: &Stmt, kind: ItemKind, debug_path: &str, opts: &Opts) -> String {
    let mut preview = decl.clone();
    let mut names = Vec::new();
    crate::minify::shorten_locals_decl(&mut preview, &mut names, opts.minify());
    let (js, _) = jsast::render_item_mapped(
        &preview,
        kind,
        debug_path,
        None,
        &names,
        opts.comments(),
        opts,
    );
    js
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum PartitionSynthKind {
    Const,
    Fn,
}

impl PartitionSynthKind {
    const fn item_kind(self) -> ItemKind {
        match self {
            Self::Const => ItemKind::Const,
            Self::Fn => ItemKind::Fn,
        }
    }

    const fn hash_tag(self) -> u8 {
        match self {
            Self::Const => 1,
            Self::Fn => 2,
        }
    }
}

fn content_hash_body(prefix: &str, kind: PartitionSynthKind, canonical_js: &str) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.hoist_consts.partition.v1\0");
    hasher.write(prefix.as_bytes());
    hasher.write(b"\0");
    hasher.write(&[kind.hash_tag()]);
    hasher.write(b"\0");
    hasher.write(canonical_js.as_bytes());
    hasher.finish()
}

fn set_decl_name(decl: &mut Stmt, name: &JsName) {
    match decl {
        Stmt::Const(binding, _) => *binding = name.as_str().to_owned(),
        Stmt::FunctionDecl { name: fn_name, .. } => *fn_name = name.as_str().to_owned(),
        _ => unreachable!("invariant: partition hoist synthesizes only const or function decls"),
    }
}

enum PreparedPartitionItem {
    Existing(JsName),
    Fresh {
        name: JsName,
        prefix: &'static str,
        kind: PartitionSynthKind,
        canonical_js: String,
        decl: Stmt,
        debug_path: &'static str,
    },
}

impl PreparedPartitionItem {
    fn name(&self) -> &JsName {
        match self {
            Self::Existing(name) | Self::Fresh { name, .. } => name,
        }
    }
}

/// Content-addressed synthesizer for partition-scoped hoisted constants and helpers.
///
/// Hashing the finalized printed JS body guarantees identical constants hoisted independently by
/// separate partitions receive the exact same `JsName` and byte-identical JS for zero-collision
/// deduplication in Stage 3.
struct PartitionSynthPool<'a> {
    reserved_names: &'a BTreeSet<JsName>,
    lowered_names: BTreeSet<JsName>,
    by_body: BTreeMap<(&'static str, PartitionSynthKind, String), JsName>,
    by_name: BTreeMap<JsName, (&'static str, PartitionSynthKind, String)>,
    items: BTreeMap<JsName, LinkItem>,
}

impl<'a> PartitionSynthPool<'a> {
    fn new(reserved_names: &'a BTreeSet<JsName>, lowered: &[LoweredRow]) -> Self {
        let lowered_names = lowered.iter().map(|row| row.0.clone()).collect();
        Self {
            reserved_names,
            lowered_names,
            by_body: BTreeMap::new(),
            by_name: BTreeMap::new(),
            items: BTreeMap::new(),
        }
    }

    fn is_taken(&self, name: &JsName) -> bool {
        self.reserved_names.contains(name)
            || self.lowered_names.contains(name)
            || self.by_name.contains_key(name)
    }

    fn alloc_hashed_name(&self, prefix: &str, digest: Hash128) -> JsName {
        let folded = digest.fold();
        let first = JsName::new(format!("{prefix}_h{folded:016x}"));
        if !self.is_taken(&first) {
            return first;
        }
        let mut attempt = 1u32;
        loop {
            let cand = JsName::new(format!("{prefix}_h{folded:016x}_{attempt}"));
            if !self.is_taken(&cand) {
                return cand;
            }
            attempt += 1;
        }
    }

    fn prepare_const(
        &self,
        prefix: &'static str,
        init_expr: Expr,
        needs_bstr_rewrite: bool,
        allow_hex_u8: bool,
        debug_path: &'static str,
        opts: &Opts,
    ) -> PreparedPartitionItem {
        let mut decl = jsast::const_("_", init_expr);
        if needs_bstr_rewrite {
            crate::lower::bstr::rewrite(&mut decl, opts);
        }
        let _ = compact_const_stmt(&mut decl, opts.ecma_target(), allow_hex_u8);
        let canonical_js = render_canonical_body(&decl, ItemKind::Const, debug_path, opts);
        if let Some(existing) =
            self.by_body
                .get(&(prefix, PartitionSynthKind::Const, canonical_js.clone()))
        {
            return PreparedPartitionItem::Existing(existing.clone());
        }
        let digest = content_hash_body(prefix, PartitionSynthKind::Const, &canonical_js);
        let name = self.alloc_hashed_name(prefix, digest);
        PreparedPartitionItem::Fresh {
            name,
            prefix,
            kind: PartitionSynthKind::Const,
            canonical_js,
            decl,
            debug_path,
        }
    }

    fn commit(&mut self, prepared: PreparedPartitionItem, opts: &Opts) -> JsName {
        match prepared {
            PreparedPartitionItem::Existing(name) => name,
            PreparedPartitionItem::Fresh {
                name,
                prefix,
                kind,
                canonical_js,
                mut decl,
                debug_path,
            } => {
                set_decl_name(&mut decl, &name);
                let item = build_synthesized_link_item_for(
                    name.clone(),
                    kind.item_kind(),
                    decl,
                    debug_path,
                    opts,
                );
                self.by_body
                    .insert((prefix, kind, canonical_js.clone()), name.clone());
                self.by_name
                    .insert(name.clone(), (prefix, kind, canonical_js));
                self.items.insert(name.clone(), item);
                name
            }
        }
    }

    fn synth_const(
        &mut self,
        prefix: &'static str,
        init_expr: Expr,
        needs_bstr_rewrite: bool,
        allow_hex_u8: bool,
        debug_path: &'static str,
        opts: &Opts,
    ) -> JsName {
        let prepared = self.prepare_const(
            prefix,
            init_expr,
            needs_bstr_rewrite,
            allow_hex_u8,
            debug_path,
            opts,
        );
        self.commit(prepared, opts)
    }

    fn synth_unreachable_fn(&mut self, opts: &Opts) -> JsName {
        let prefix = "$hu";
        let debug_path = "shared unreachable error helper";
        let decl = unreachable_abort_helper_decl("_");
        let canonical_js = render_canonical_body(&decl, ItemKind::Fn, debug_path, opts);
        if let Some(existing) =
            self.by_body
                .get(&(prefix, PartitionSynthKind::Fn, canonical_js.clone()))
        {
            return existing.clone();
        }
        let digest = content_hash_body(prefix, PartitionSynthKind::Fn, &canonical_js);
        let name = self.alloc_hashed_name(prefix, digest);
        self.commit(
            PreparedPartitionItem::Fresh {
                name,
                prefix,
                kind: PartitionSynthKind::Fn,
                canonical_js,
                decl,
                debug_path,
            },
            opts,
        )
    }

    fn into_items(self) -> Vec<LinkItem> {
        self.items.into_values().collect()
    }
}

/// Runs partition-isolated constant hoisting and unreachable-throw outlining on one ThinLTO
/// partition's `lowered` items, returning content-addressed synthesized [`LinkItem`]s.
///
/// Unlike whole-program [`run`], this never reads or mutates `table`, never performs whole-program
/// `split_bigint_props` or `encode_internal_tags`, and names every synthesized constant/helper
/// deterministically from the [`Hash128`] of its finalized JS body so independent partitions
/// hoisting identical constants emit identical `JsName`s and byte-identical JS for Stage 3 dedup.
pub(crate) fn run_partition_scoped(
    lowered: &mut [LoweredRow],
    opts: &Opts,
    fat_str: bool,
    reserved_names: &BTreeSet<JsName>,
) -> Vec<LinkItem> {
    if !opts.is_optimized() || lowered.is_empty() {
        return Vec::new();
    }

    let allow_bigint = opts.ecma_target().supports_bigint_literals();
    let bstr_strings = !fat_str;
    let empty_const_items: BTreeSet<String> = BTreeSet::new();
    let mut pool = PartitionSynthPool::new(reserved_names, lowered);
    let allow_hex_u8 =
        !reserved_names.contains("Uint8Array") && !pool.lowered_names.contains("Uint8Array");
    let mut table_dedup: BTreeMap<HoistKey, JsName> = BTreeMap::new();

    // Pass 1: Read-only local scalar array tables (`const $ht_h<hash> = ...`).
    let discovered_chunks = discover_fn_tables(lowered, &empty_const_items, allow_bigint);
    let mut table_rewrites: Vec<(usize, FnTableRewrite)> = Vec::new();
    for chunk in discovered_chunks {
        for fn_tables in chunk {
            let mut hoisted_set: BTreeSet<String> = BTreeSet::new();
            let mut replacements: Vec<(String, JsName)> = Vec::new();
            for (local, key, raw_key, arr_expr) in fn_tables.candidates {
                let existing = table_dedup
                    .get(&key)
                    .or_else(|| raw_key.as_ref().and_then(|rk| table_dedup.get(rk)))
                    .filter(|name| !fn_tables.shadowed.contains(name.as_str()));
                let hc_name = if let Some(existing) = existing {
                    existing.clone()
                } else {
                    let prepared = pool.prepare_const(
                        "$ht",
                        arr_expr,
                        false,
                        allow_hex_u8,
                        "hoisted constant table",
                        opts,
                    );
                    if fn_tables.shadowed.contains(prepared.name().as_str()) {
                        continue;
                    }
                    let new_name = pool.commit(prepared, opts);
                    table_dedup.entry(key).or_insert_with(|| new_name.clone());
                    new_name
                };
                hoisted_set.insert(local.clone());
                replacements.push((local, hc_name));
            }
            if !replacements.is_empty() {
                table_rewrites.push((
                    fn_tables.idx,
                    FnTableRewrite {
                        shadowed: fn_tables.shadowed,
                        hoisted_set,
                        replacements,
                    },
                ));
            }
        }
    }
    apply_local_table_rewrites(lowered, table_rewrites, &empty_const_items);

    // Pass 2: Expression constants (`Location`, shared `Location.filename`, inline LUTs/arrays,
    // pure factories, POD DAGs, hoistable byte strings) and repeated unreachable-abort outlining.
    let pass2 = collect_pass2_counts(lowered, allow_bigint, bstr_strings);
    let counts = pass2.counts;
    let unreachable_throws = pass2.unreachable_throws;

    let mut norm_loc_files: HashMap<(Option<&str>, &str), (Expr, String)> = HashMap::new();
    let loc_file_counts = count_shareable_location_filenames(
        &counts,
        &table_dedup,
        bstr_strings,
        opts,
        &mut norm_loc_files,
    );
    let mut loc_file_consts: BTreeMap<String, JsName> = BTreeMap::new();
    for (norm_key, (norm_expr, count)) in loc_file_counts {
        if count < 2 {
            continue;
        }
        let fn_name = pool.synth_const(
            "$fn",
            norm_expr,
            false,
            allow_hex_u8,
            "hoisted constant",
            opts,
        );
        loc_file_consts.insert(norm_key, fn_name);
    }

    let mut const_map: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    for (key, (expr, usage)) in &counts {
        if !key.qualifies(expr, *usage) {
            continue;
        }
        if matches!(key, HoistKey::Loc(_)) {
            let mut loc_expr = expr.clone();
            if let (Expr::Object(orig_entries), Expr::Object(entries)) = (expr, &mut loc_expr) {
                if let (Some((_, orig_file_expr)), Some((_, file_expr))) =
                    (orig_entries.first(), entries.first_mut())
                {
                    let (norm, norm_key) = normalize_location_filename_cached(
                        orig_file_expr,
                        bstr_strings,
                        opts,
                        &mut norm_loc_files,
                    );
                    *file_expr = if let Some(fn_name) = loc_file_consts.get(&norm_key) {
                        Expr::Ident(fn_name.as_str().to_owned())
                    } else {
                        norm
                    };
                }
            }
            let dedup_key = HoistKey::Loc(loc_expr.to_string());
            let hc_name = if let Some(existing) = table_dedup.get(&dedup_key) {
                existing.clone()
            } else {
                let new_name = pool.synth_const(
                    "$hc",
                    loc_expr,
                    false,
                    allow_hex_u8,
                    "hoisted constant",
                    opts,
                );
                table_dedup.insert(dedup_key, new_name.clone());
                new_name
            };
            const_map.insert(key.clone(), hc_name);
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
        let raw_dedup_key = matches!(key, HoistKey::ScalarArr(_))
            .then(|| (init_expr != *expr).then(|| HoistKey::ScalarArr(expr.to_string())))
            .flatten();
        let existing = table_dedup
            .get(&dedup_key)
            .or_else(|| raw_dedup_key.as_ref().and_then(|rk| table_dedup.get(rk)));
        let hc_name = if let Some(existing) = existing {
            existing.clone()
        } else {
            let new_name = pool.synth_const(
                "$hc",
                init_expr,
                key.needs_bstr_rewrite(bstr_strings),
                allow_hex_u8,
                "hoisted constant",
                opts,
            );
            table_dedup.insert(dedup_key, new_name.clone());
            new_name
        };
        const_map.insert(key.clone(), hc_name);
    }

    let unreachable_fn = (unreachable_throws >= 2).then(|| pool.synth_unreachable_fn(opts));

    rewrite_pass2_items(
        lowered,
        pass2.item_hits,
        &Pass2RewriteCfg {
            allow_bigint,
            bstr_strings,
            const_map: &const_map,
            unreachable_fn: unreachable_fn.as_ref(),
        },
    );

    pool.into_items()
}

#[cfg(test)]
mod par_tests {
    use super::*;

    fn mk_lowered(name: &str, decl: Stmt) -> LoweredRow {
        let js_name = JsName::new(name.to_owned());
        let refs = super::super::compile::refs_of(&decl, &js_name);
        (
            js_name,
            Ok(LoweredItem {
                decl,
                refs,
                zombies: Vec::new(),
                loc: None,
                names: Vec::new(),
                dts: None,
                js_alloc_origins: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
            }),
            OptStats::default(),
            None,
        )
    }

    fn mk_const_link(name: &str, refs: BTreeSet<JsName>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Const,
            js: String::new(),
            refs,
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: item_map(Vec::new()),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn parallel_dedup_local_tables_and_pass2_sparse_rewrite_are_deterministic() {
        let opts = crate::opts::Opts::default().with_optimized();
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut defined: BTreeSet<JsName> = BTreeSet::new();
        let mut live: BTreeSet<JsName> = BTreeSet::new();
        let mut lowered: Vec<LoweredRow> = Vec::new();

        // 24 pairs of duplicate pure const items (`$cr$h_a_*` / `$cr$h_b_*`) to exercise the
        // parallel RHS rendering, parallel shadowing scan, and sparse indexed rewrite.
        for i in 0..24usize {
            let arr = jsast::array(vec![
                Expr::Num(i as f64),
                Expr::Num((i + 100) as f64),
                Expr::Num((i + 200) as f64),
            ]);
            for tag in ['a', 'b'] {
                let name = format!("$cr$h_{tag}_{i:02}");
                let row = mk_lowered(&name, jsast::const_(&name, arr.clone()));
                let refs = row.1.as_ref().unwrap().refs.clone();
                defined.insert(JsName::new(name.clone()));
                live.insert(JsName::new(name.clone()));
                table.insert(JsName::new(name.clone()), mk_const_link(&name, refs));
                lowered.push(row);
            }
        }

        // 40 functions: mix of untouched functions, multi-table functions (exercising
        // `rename_hoisted_locals`), duplicate-const consumers, shared-filename `Location`s, and
        // repeated unreachable throws.
        for i in 0..40usize {
            let fn_name = format!("fn_{i:02}");
            let decl = if i % 4 == 0 {
                let pair = i / 4;
                let dup = format!("$cr$h_b_{pair:02}");
                jsast::function(
                    &fn_name,
                    vec!["k".to_owned()],
                    vec![
                        Stmt::Let(
                            "t1".to_owned(),
                            Some(jsast::array(vec![
                                Expr::Num(10.0),
                                Expr::Num(20.0),
                                Expr::Num((30 + i) as f64),
                            ])),
                        ),
                        Stmt::Let(
                            "t2".to_owned(),
                            Some(jsast::array(vec![
                                Expr::Num(40.0),
                                Expr::Num(50.0),
                                Expr::Num((60 + i) as f64),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Binary(
                            jsast::BinOp::Add,
                            Box::new(Expr::Index(
                                Box::new(Expr::Ident("t1".to_owned())),
                                Box::new(Expr::Ident("k".to_owned())),
                            )),
                            Box::new(Expr::Binary(
                                jsast::BinOp::Add,
                                Box::new(Expr::Index(
                                    Box::new(Expr::Ident("t2".to_owned())),
                                    Box::new(Expr::Ident("k".to_owned())),
                                )),
                                Box::new(Expr::Index(
                                    Box::new(Expr::Ident(dup)),
                                    Box::new(Expr::Num(0.0)),
                                )),
                            )),
                        ))),
                    ],
                )
            } else if i % 4 == 1 {
                let loc = jsast::object(vec![
                    ("filename".to_owned(), Expr::Str("src/shared.rs".to_owned())),
                    ("line".to_owned(), Expr::Num((i + 1) as f64)),
                    ("col".to_owned(), Expr::Num(1.0)),
                ]);
                jsast::function(&fn_name, Vec::new(), vec![Stmt::Return(Some(loc))])
            } else if i % 4 == 2 {
                let abort = jsast::rt_call(
                    "abort_error",
                    vec![jsast::new(
                        jsast::id("Error"),
                        vec![jsast::string("mires: entered unreachable code")],
                    )],
                );
                jsast::function(&fn_name, Vec::new(), vec![Stmt::Throw(abort)])
            } else {
                jsast::function(
                    &fn_name,
                    vec!["x".to_owned()],
                    vec![Stmt::Return(Some(Expr::Ident("x".to_owned())))],
                )
            };
            defined.insert(JsName::new(fn_name.clone()));
            live.insert(JsName::new(fn_name.clone()));
            lowered.push(mk_lowered(&fn_name, decl));
        }

        let added = run(
            &mut table,
            &mut lowered,
            &mut defined,
            &mut live,
            &opts,
            false,
        );
        assert!(added);
        // Shared Location filename hoisted once as `$fn_0`.
        assert!(table.contains_key("$fn_0"));
        assert!(!table.contains_key("$fn_1"));
        // All 10 duplicate-const consumer functions now reference `$cr$h_a_*`, never `$cr$h_b_*`,
        // and hoisted both local tables `t1` and `t2`.
        for i in (0..40usize).step_by(4) {
            let fn_name = format!("fn_{i:02}");
            let pair = i / 4;
            let row = lowered
                .iter()
                .find(|r| r.0.as_str() == fn_name)
                .expect("consumer fn");
            let item = row.1.as_ref().expect("ok item");
            let canon = format!("$cr$h_a_{pair:02}");
            let dup = format!("$cr$h_b_{pair:02}");
            assert!(item.refs.contains(canon.as_str()));
            assert!(!item.refs.contains(dup.as_str()));
            let rendered = item.decl.to_string();
            assert!(!rendered.contains("t1") && !rendered.contains("t2"));
        }
        // Unreachable throw helper outlined once and referenced by all `i % 4 == 2` fns.
        let ur_name = table
            .keys()
            .find(|k| k.as_str().starts_with("$ur_"))
            .expect("unreachable helper")
            .clone();
        for i in (2..40usize).step_by(4) {
            let fn_name = format!("fn_{i:02}");
            let row = lowered
                .iter()
                .find(|r| r.0.as_str() == fn_name)
                .expect("unreachable fn");
            assert!(row.1.as_ref().unwrap().refs.contains(&ur_name));
        }
        // Untouched functions remain untouched.
        for i in (3..40usize).step_by(4) {
            let fn_name = format!("fn_{i:02}");
            let row = lowered
                .iter()
                .find(|r| r.0.as_str() == fn_name)
                .expect("untouched fn");
            assert!(row.1.as_ref().unwrap().refs.is_empty());
        }
    }

    #[test]
    fn sparse_pass2_rewrites_hoisted_bstr_inside_unhoisted_scalar_array() {
        let opts = crate::opts::Opts::default().with_optimized();
        let long_bstr = "α".repeat(crate::lower::js::constant::HOIST_STRING_BYTES + 4);
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut defined: BTreeSet<JsName> = BTreeSet::new();
        let mut live: BTreeSet<JsName> = BTreeSet::new();
        let mut lowered = vec![
            mk_lowered(
                "f1",
                jsast::function(
                    "f1",
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::Str(long_bstr.clone())))],
                ),
            ),
            mk_lowered(
                "f2",
                jsast::function(
                    "f2",
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::Str(long_bstr.clone())))],
                ),
            ),
            // Non-qualifying 2-element scalar array outside a loop (count == 1, len == 2 < 4)
            // whose element is the hoisted `long_bstr`.
            mk_lowered(
                "f3",
                jsast::function(
                    "f3",
                    vec!["i".to_owned()],
                    vec![Stmt::Return(Some(Expr::Index(
                        Box::new(jsast::array(vec![
                            Expr::Str(long_bstr),
                            Expr::Str("x".to_owned()),
                        ])),
                        Box::new(Expr::Ident("i".to_owned())),
                    )))],
                ),
            ),
        ];
        for row in &lowered {
            defined.insert(row.0.clone());
            live.insert(row.0.clone());
        }
        assert!(run(
            &mut table,
            &mut lowered,
            &mut defined,
            &mut live,
            &opts,
            false,
        ));
        let hc_name = table
            .keys()
            .find(|k| k.as_str().starts_with("$hc_"))
            .expect("hoisted bstr const")
            .clone();
        let f3 = lowered[2].1.as_ref().unwrap();
        assert!(
            f3.refs.contains(&hc_name),
            "f3 should rewrite hoisted bstr inside unhoisted 2-elem scalar array"
        );
        assert!(f3.decl.to_string().contains(hc_name.as_str()));
    }

    fn mk_unreachable_abort() -> Stmt {
        Stmt::Throw(jsast::rt_call(
            "abort_error",
            vec![jsast::new(
                jsast::id("Error"),
                vec![jsast::string("mires: entered unreachable code")],
            )],
        ))
    }

    fn mk_u8_lut_expr() -> Expr {
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::array(
                (0..8).map(|n| Expr::Num(f64::from(n))).collect(),
            )],
        )
    }

    fn mk_shared_partition_rows(prefix: &str) -> Vec<LoweredRow> {
        let loc1 = jsast::object(vec![
            ("filename".to_owned(), Expr::Str("src/shared.rs".to_owned())),
            ("line".to_owned(), Expr::Num(10.0)),
            ("col".to_owned(), Expr::Num(2.0)),
        ]);
        let loc2 = jsast::object(vec![
            ("filename".to_owned(), Expr::Str("src/shared.rs".to_owned())),
            ("line".to_owned(), Expr::Num(25.0)),
            ("col".to_owned(), Expr::Num(4.0)),
        ]);
        vec![
            mk_lowered(
                &format!("{prefix}_table"),
                jsast::function(
                    format!("{prefix}_table"),
                    vec!["k".to_owned()],
                    vec![
                        Stmt::Let(
                            format!("{prefix}_tbl"),
                            Some(jsast::array(vec![
                                Expr::Num(10.0),
                                Expr::Num(20.0),
                                Expr::Num(30.0),
                                Expr::Num(40.0),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Index(
                            Box::new(Expr::Ident(format!("{prefix}_tbl"))),
                            Box::new(Expr::Ident("k".to_owned())),
                        ))),
                    ],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_loc1"),
                jsast::function(
                    format!("{prefix}_loc1"),
                    Vec::new(),
                    vec![Stmt::Return(Some(loc1))],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_loc2"),
                jsast::function(
                    format!("{prefix}_loc2"),
                    Vec::new(),
                    vec![Stmt::Return(Some(loc2))],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_luts"),
                jsast::function(
                    format!("{prefix}_luts"),
                    vec!["i".to_owned()],
                    vec![Stmt::Return(Some(Expr::Binary(
                        jsast::BinOp::Add,
                        Box::new(Expr::Index(
                            Box::new(jsast::array(vec![
                                Expr::Num(1.0),
                                Expr::Num(2.0),
                                Expr::Num(3.0),
                                Expr::Num(4.0),
                            ])),
                            Box::new(Expr::Ident("i".to_owned())),
                        )),
                        Box::new(Expr::Index(
                            Box::new(mk_u8_lut_expr()),
                            Box::new(Expr::Ident("i".to_owned())),
                        )),
                    )))],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_factory"),
                jsast::function(
                    format!("{prefix}_factory"),
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::Arrow(
                        Vec::new(),
                        ArrowBody::Expr(Box::new(jsast::array(vec![
                            Expr::Num(7.0),
                            Expr::Num(8.0),
                        ]))),
                    )))],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_ur1"),
                jsast::function(
                    format!("{prefix}_ur1"),
                    Vec::new(),
                    vec![mk_unreachable_abort()],
                ),
            ),
            mk_lowered(
                &format!("{prefix}_ur2"),
                jsast::function(
                    format!("{prefix}_ur2"),
                    Vec::new(),
                    vec![mk_unreachable_abort()],
                ),
            ),
        ]
    }

    #[test]
    fn partition_scoped_hoists_tables_locations_luts_factories_and_unreachable_deterministically() {
        let off_opts = Opts::default();
        let mut off_rows = mk_shared_partition_rows("off");
        assert!(run_partition_scoped(&mut off_rows, &off_opts, false, &BTreeSet::new()).is_empty());

        let opts = crate::opts::Opts::default().with_optimized();
        let mut rows = mk_shared_partition_rows("p");
        let synth = run_partition_scoped(&mut rows, &opts, false, &BTreeSet::new());

        let by_name: BTreeMap<&str, &LinkItem> =
            synth.iter().map(|it| (it.name.as_str(), it)).collect();

        // Pass 1 local read-only table hoisted with `$ht_h*` and wrapped in `Uint8Array`.
        let ht = synth
            .iter()
            .find(|it| it.name.as_str().starts_with("$ht_h"))
            .expect("hoisted local table");
        assert!(ht.js.contains("new Uint8Array([10, 20, 30, 40])"));
        let table_item = rows[0].1.as_ref().unwrap();
        assert!(table_item.refs.contains(&ht.name));
        assert!(!table_item.decl.to_string().contains("p_tbl"));

        // Shared Location filename hoisted with `$fn_h*` and referenced by both hoisted Locations.
        let fn_item = synth
            .iter()
            .find(|it| it.name.as_str().starts_with("$fn_h"))
            .expect("shared filename const");
        assert!(fn_item.js.contains("\"src/shared.rs\""));
        for idx in [1usize, 2] {
            let loc_fn = rows[idx].1.as_ref().unwrap();
            let loc_ref = loc_fn
                .refs
                .iter()
                .find(|r| r.as_str().starts_with("$hc_h"))
                .expect("hoisted location ref");
            let loc_synth = by_name
                .get(loc_ref.as_str())
                .expect("synthesized location item");
            assert!(loc_synth.refs.contains(&fn_item.name));
        }

        // Inline `[1,2,3,4][i]` and `new Uint8Array([0..8])[i]` LUTs hoisted and referenced.
        let luts_item = rows[3].1.as_ref().unwrap();
        let lut_refs: Vec<&JsName> = luts_item
            .refs
            .iter()
            .filter(|r| r.as_str().starts_with("$hc_h"))
            .collect();
        assert_eq!(lut_refs.len(), 2);

        // Capture-free pure factory hoisted and referenced.
        let factory_item = rows[4].1.as_ref().unwrap();
        assert!(factory_item
            .refs
            .iter()
            .any(|r| r.as_str().starts_with("$hc_h")));

        // Repeated unreachable throws outlined to `$hu_h*` and referenced by both functions.
        let hu = synth
            .iter()
            .find(|it| it.name.as_str().starts_with("$hu_h"))
            .expect("outlined unreachable helper");
        assert_eq!(hu.kind, ItemKind::Fn);
        assert!(hu.js.contains("entered unreachable code"));
        assert!(rows[5].1.as_ref().unwrap().refs.contains(&hu.name));
        assert!(rows[6].1.as_ref().unwrap().refs.contains(&hu.name));
    }

    #[test]
    fn partition_scoped_independent_partitions_produce_identical_names_and_js() {
        let opts = crate::opts::Opts::default().with_optimized();

        let mut part_a = mk_shared_partition_rows("a");
        part_a.push(mk_lowered(
            "only_in_a",
            jsast::function(
                "only_in_a",
                vec!["x".to_owned()],
                vec![Stmt::Return(Some(Expr::Index(
                    Box::new(jsast::array(vec![
                        Expr::Num(91.0),
                        Expr::Num(92.0),
                        Expr::Num(93.0),
                        Expr::Num(94.0),
                    ])),
                    Box::new(Expr::Ident("x".to_owned())),
                )))],
            ),
        ));

        let mut part_b = vec![mk_lowered(
            "only_in_b",
            jsast::function(
                "only_in_b",
                vec!["y".to_owned()],
                vec![Stmt::Return(Some(Expr::Ident("y".to_owned())))],
            ),
        )];
        part_b.extend(mk_shared_partition_rows("b"));

        let reserved = BTreeSet::new();
        let synth_a = run_partition_scoped(&mut part_a, &opts, false, &reserved);
        let synth_b = run_partition_scoped(&mut part_b, &opts, false, &reserved);

        let map_a: BTreeMap<JsName, (ItemKind, String, BTreeSet<JsName>)> = synth_a
            .into_iter()
            .map(|it| (it.name, (it.kind, it.js, it.refs)))
            .collect();
        let map_b: BTreeMap<JsName, (ItemKind, String, BTreeSet<JsName>)> = synth_b
            .into_iter()
            .map(|it| (it.name, (it.kind, it.js, it.refs)))
            .collect();

        // Every synthesized item in Partition B exists in Partition A with identical name, kind,
        // byte-identical JS, and identical refs (collision-free Stage 3 deduplication).
        assert!(!map_b.is_empty());
        assert_eq!(map_a.len(), map_b.len() + 1);
        for (name, b_val) in &map_b {
            let a_val = map_a.get(name).unwrap_or_else(|| {
                panic!("shared const `{}` missing from Partition A", name.as_str())
            });
            assert_eq!(a_val, b_val, "mismatched JS for `{}`", name.as_str());
        }

        // Reserving a generated name shifts BOTH partitions identically to the `_1` suffix.
        let colliding = map_b
            .keys()
            .find(|k| k.as_str().starts_with("$ht_h"))
            .expect("table name")
            .clone();
        let reserved_with_collision = BTreeSet::from([colliding.clone()]);
        let mut part_a2 = mk_shared_partition_rows("a");
        let mut part_b2 = mk_shared_partition_rows("b");
        let synth_a2 = run_partition_scoped(&mut part_a2, &opts, false, &reserved_with_collision);
        let synth_b2 = run_partition_scoped(&mut part_b2, &opts, false, &reserved_with_collision);
        let expected_suffixed = JsName::new(format!("{}_1", colliding.as_str()));
        let item_a2 = synth_a2
            .iter()
            .find(|it| it.name == expected_suffixed)
            .expect("Partition A avoided reserved name");
        let item_b2 = synth_b2
            .iter()
            .find(|it| it.name == expected_suffixed)
            .expect("Partition B avoided reserved name");
        assert!(!synth_a2.iter().any(|it| it.name == colliding));
        assert_eq!(item_a2.js, item_b2.js);
    }

    #[test]
    fn partition_scoped_respects_ecma_target_and_fat_str() {
        let mk_bigint_rows = || {
            vec![
                mk_lowered(
                    "bi_table",
                    jsast::function(
                        "bi_table",
                        vec!["i".to_owned()],
                        vec![
                            Stmt::Let(
                                "t".to_owned(),
                                Some(jsast::array(vec![
                                    Expr::BigInt("1".to_owned()),
                                    Expr::BigInt("2".to_owned()),
                                    Expr::BigInt("3".to_owned()),
                                    Expr::BigInt("4".to_owned()),
                                ])),
                            ),
                            Stmt::Return(Some(Expr::Index(
                                Box::new(Expr::Ident("t".to_owned())),
                                Box::new(Expr::Ident("i".to_owned())),
                            ))),
                        ],
                    ),
                ),
                mk_lowered(
                    "bi_factory",
                    jsast::function(
                        "bi_factory",
                        Vec::new(),
                        vec![Stmt::Return(Some(Expr::Arrow(
                            Vec::new(),
                            ArrowBody::Expr(Box::new(Expr::BigInt("42".to_owned()))),
                        )))],
                    ),
                ),
            ]
        };

        let es2018_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_ecma_target(crate::opts::EcmaTarget::Es2018);
        let es2020_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_ecma_target(crate::opts::EcmaTarget::Es2020);
        let latest_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_ecma_target(crate::opts::EcmaTarget::Latest);

        let mut rows_2018 = mk_bigint_rows();
        assert!(
            run_partition_scoped(&mut rows_2018, &es2018_opts, false, &BTreeSet::new()).is_empty(),
            "ES2018 must not hoist raw BigInt literals"
        );

        let mut rows_2020 = mk_bigint_rows();
        let synth_2020 =
            run_partition_scoped(&mut rows_2020, &es2020_opts, false, &BTreeSet::new());
        let mut rows_latest = mk_bigint_rows();
        let synth_latest =
            run_partition_scoped(&mut rows_latest, &latest_opts, false, &BTreeSet::new());
        assert_eq!(synth_2020.len(), 2);
        assert_eq!(synth_latest.len(), 2);
        for (a, b) in synth_2020.iter().zip(&synth_latest) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.js, b.js);
        }

        // `fat_str = false` hoists repeated long non-ASCII byte strings and normalizes
        // `__rt.bstr_bytes` -> `__rt.bstr_bytes_const`; `fat_str = true` does neither.
        let long_bstr = "α".repeat(crate::lower::js::constant::HOIST_STRING_BYTES + 4);
        let mk_str_rows = || {
            let loc = jsast::object(vec![
                (
                    "filename".to_owned(),
                    jsast::rt_call("bstr_bytes", vec![Expr::Str("src/mod.rs".to_owned())]),
                ),
                ("line".to_owned(), Expr::Num(5.0)),
                ("col".to_owned(), Expr::Num(1.0)),
            ]);
            vec![
                mk_lowered(
                    "s1",
                    jsast::function(
                        "s1",
                        Vec::new(),
                        vec![Stmt::Return(Some(Expr::Str(long_bstr.clone())))],
                    ),
                ),
                mk_lowered(
                    "s2",
                    jsast::function(
                        "s2",
                        Vec::new(),
                        vec![Stmt::Return(Some(Expr::Str(long_bstr.clone())))],
                    ),
                ),
                mk_lowered(
                    "loc_fn",
                    jsast::function("loc_fn", Vec::new(), vec![Stmt::Return(Some(loc))]),
                ),
            ]
        };

        let mut bstr_rows = mk_str_rows();
        let synth_bstr =
            run_partition_scoped(&mut bstr_rows, &latest_opts, false, &BTreeSet::new());
        assert_eq!(synth_bstr.len(), 2, "expected hoisted bstr + Location");
        assert!(synth_bstr
            .iter()
            .any(|it| it.js.contains("bstr_bytes_const")));
        assert!(!bstr_rows[0].1.as_ref().unwrap().refs.is_empty());

        let mut fat_rows = mk_str_rows();
        let synth_fat = run_partition_scoped(&mut fat_rows, &latest_opts, true, &BTreeSet::new());
        assert_eq!(synth_fat.len(), 1, "fat_str must not hoist bstr strings");
        assert!(!synth_fat[0].js.contains("bstr_bytes_const"));
        assert!(synth_fat[0].js.contains("bstr_bytes"));
        assert!(fat_rows[0].1.as_ref().unwrap().refs.is_empty());
    }
}
