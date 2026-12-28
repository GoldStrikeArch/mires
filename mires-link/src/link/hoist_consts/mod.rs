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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use mires_object::jir::hash::{Hash128, Hasher128};
use mires_runtime::rt_helper::ShimHelper;

use crate::fast_hash::{LookupMap, LookupSet};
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

use self::bigint_props::{fold_readonly_bigint_tables, split_bigint_props_cached};
use self::exclusions::{collect_program_exclusions_cached, ProgramExclusions};
pub(crate) use self::tables::SLICE_POOL_MAX_ELEMS;
use super::compile::phase_c_cache::PhaseCAnalysesMemCache;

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
    pub(super) cached_ast: Option<&'a super::compile::phase_c_cache::CachedRetainedAst>,
}

impl<'a> HoistItemRef<'a> {
    #[inline]
    pub(super) fn cached_scan(self) -> Option<&'a HoistAstScan> {
        self.cached_ast.and_then(|c| c.hoist_scan.as_ref())
    }

    #[inline]
    pub(super) fn cached_stmt_hash(self) -> Option<Hash128> {
        self.cached_ast.map(|c| c.stmt_canonical_hash)
    }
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

    pub(super) fn as_stmt_arc(&self) -> Option<&Arc<Stmt>> {
        match self {
            Self::Stmt(_) => None,
            Self::Tracked(d) => Some(d.as_stmt_arc()),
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

    pub(super) fn replace_with_cached_arc(
        &mut self,
        cached: Arc<super::compile::phase_c_cache::CachedRetainedAst>,
        demote_verified: bool,
    ) {
        match self {
            Self::Stmt(s) => **s = (*cached.stmt).clone(),
            Self::Tracked(d) => d.replace_with_cached_arc(cached, demote_verified),
        }
    }

    pub(super) fn attach_cached_ast(
        &mut self,
        cached: Arc<super::compile::phase_c_cache::CachedRetainedAst>,
    ) {
        if let Self::Tracked(d) = self {
            d.attach_cached_ast(cached);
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
    fn cached_ast_arc(&self) -> Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>> {
        None
    }
}

/// Fallback read-only scan computed during `hoist.const_mut` for rows lacking a cached
/// [`HoistAstScan`] (e.g. `Const`/`Static`/`Vtable` rows, `Fn` cache misses, or rows mutated by
/// `split_bigint_props`), giving downstream read-only passes O(1) binding/raw-token coverage on
/// 100% of rows.
struct FallbackRowScan {
    bound_idents: Vec<String>,
    bound_first_bytes: tables::FirstByteMask,
    raw_tokens: Vec<String>,
}

/// Borrowed view over either a cached [`HoistAstScan`] or a post-Pass-0 [`FallbackRowScan`].
#[derive(Clone, Copy)]
struct BoundScanRef<'a> {
    bound_idents: &'a [String],
    bound_first_bytes: tables::FirstByteMask,
    raw_tokens: &'a [String],
}

impl<'a> BoundScanRef<'a> {
    #[inline]
    fn from_cached(scan: &'a HoistAstScan) -> Self {
        Self {
            bound_idents: &scan.bound_idents,
            bound_first_bytes: scan.bound_first_bytes,
            raw_tokens: &scan.raw_tokens,
        }
    }
}

/// Preserved read-only `HoistAstScan` snapshots taken before Pass 0 (`split_bigint_props` /
/// `encode_internal_tags`), paired with post-Pass-0 [`FallbackRowScan`]s and explicit invalidation
/// masks tracking which rows had bindings mutated afterwards (e.g. by `hoist_local_tables`).
///
/// Allows downstream read-only passes (`find_unsafe_const_redirects`,
/// `verify_slice_only_const_uses`, `pick_fresh_pool_name`, `filter_readonly_array_items`,
/// `filter_readonly_bigint_tables`, `fold_known_typed_array_guards`) to skip AST walks on every
/// row whose `refs` do not mention a candidate.
struct BindingScanHints<'a> {
    initial_asts: &'a [Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>],
    fallback_scans: &'a [Option<FallbackRowScan>],
    bindings_changed: &'a [bool],
}

impl<'a> BindingScanHints<'a> {
    #[inline]
    fn bound_scan_for(&self, idx: usize) -> Option<BoundScanRef<'a>> {
        if *self.bindings_changed.get(idx)? {
            return None;
        }
        if let Some(fb) = self.fallback_scans.get(idx).and_then(Option::as_ref) {
            return Some(BoundScanRef {
                bound_idents: &fb.bound_idents,
                bound_first_bytes: fb.bound_first_bytes,
                raw_tokens: &fb.raw_tokens,
            });
        }
        self.initial_asts
            .get(idx)?
            .as_deref()?
            .hoist_scan
            .as_ref()
            .map(BoundScanRef::from_cached)
    }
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
                    cached_ast: None,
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
                        cached_ast: body.decl.cached_ast(),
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

    fn cached_ast_arc(&self) -> Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>> {
        match self {
            Self::Retained(row) => row.result.as_ref().ok()?.decl.cached_ast_arc(),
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
pub(super) fn par_for_each_indexed_mut<R: HoistRow, P: Send>(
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

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum FastHoistTag {
    ScalarArr,
    PureFactory,
    Loc,
    Bstr,
    U8Lut,
    PodDag,
    BstrBytesConst,
    BstrConstSlot,
    EmptySlice,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct FastHoistKey {
    tag: FastHoistTag,
    hash: Hash128,
}

#[inline]
fn fast_expr_hoist_key(tag: FastHoistTag, expr: &Expr) -> FastHoistKey {
    let mut hasher = Hasher128::new();
    super::compile::fn_cache::hash_expr_canonical(expr, &mut hasher);
    FastHoistKey {
        tag,
        hash: hasher.finish(),
    }
}

#[inline]
fn fast_str_hoist_key(tag: FastHoistTag, s: &str) -> FastHoistKey {
    let mut hasher = Hasher128::new();
    hasher.write(s.as_bytes());
    FastHoistKey {
        tag,
        hash: hasher.finish(),
    }
}

#[inline]
fn fast_u32_hoist_key(tag: FastHoistTag, value: u32) -> FastHoistKey {
    let mut hasher = Hasher128::new();
    hasher.write(&value.to_le_bytes());
    FastHoistKey {
        tag,
        hash: hasher.finish(),
    }
}

fn fast_tag_qualifies(tag: FastHoistTag, expr: &Expr, usage: ConstUsage) -> bool {
    match tag {
        FastHoistTag::U8Lut
        | FastHoistTag::Loc
        | FastHoistTag::PureFactory
        | FastHoistTag::PodDag
        | FastHoistTag::EmptySlice => true,
        FastHoistTag::Bstr | FastHoistTag::BstrBytesConst | FastHoistTag::BstrConstSlot => {
            usage.in_loop || usage.count >= 2
        }
        FastHoistTag::ScalarArr => {
            let len = match expr {
                Expr::Array(elems) => elems.len(),
                _ => 0,
            };
            usage.in_loop || usage.count >= 2 || len >= 4
        }
    }
}

fn to_canonical_hoist_key(tag: FastHoistTag, expr: &Expr) -> HoistKey {
    match tag {
        FastHoistTag::ScalarArr => HoistKey::ScalarArr(expr.to_string()),
        FastHoistTag::PureFactory => HoistKey::PureFactory(expr.to_string()),
        FastHoistTag::Loc => HoistKey::Loc(expr.to_string()),
        FastHoistTag::U8Lut => HoistKey::U8Lut(expr.to_string()),
        FastHoistTag::PodDag => HoistKey::PodDag(expr.to_string()),
        FastHoistTag::Bstr => match expr {
            Expr::Str(s) => HoistKey::Bstr(s.clone()),
            _ => unreachable!("invariant: FastHoistTag::Bstr only created from Expr::Str"),
        },
        FastHoistTag::BstrBytesConst => HoistKey::BstrBytesConst(
            bstr_bytes_const_lit(expr)
                .expect("invariant: BstrBytesConst expr")
                .to_owned(),
        ),
        FastHoistTag::BstrConstSlot => HoistKey::BstrConstSlot(
            bstr_const_slot_lit(expr)
                .expect("invariant: BstrConstSlot expr")
                .to_owned(),
        ),
        FastHoistTag::EmptySlice => HoistKey::EmptySlice(
            empty_dangling_slice_align(expr).expect("invariant: EmptySlice expr"),
        ),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ConstUsage {
    count: usize,
    in_loop: bool,
}

/// Returns `true` if `stmt` contains any `Expr::BigInt` literal (used to fast-skip ES2018
/// `lower::bigint::hoist` without cloning CoW `Arc<Stmt>` declarations).
pub(crate) fn stmt_has_bigint_literal(stmt: &Stmt) -> bool {
    struct BiScan(bool);
    impl Visit for BiScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.0 {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            if matches!(expr, Expr::BigInt(_)) {
                self.0 = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = BiScan(false);
    scan.visit_stmt(stmt);
    scan.0
}

fn collect_all_mutated_and_bound_idents(
    stmt: &Stmt,
) -> (Vec<String>, Vec<String>, tables::FirstByteMask) {
    struct Scan {
        mutated: LookupSet<String>,
        bound: LookupSet<String>,
    }
    impl Scan {
        #[inline]
        fn record_mut(&mut self, id: &str) {
            if !self.mutated.contains(id) {
                self.mutated.insert(id.to_owned());
            }
        }
        #[inline]
        fn record_bound(&mut self, id: &str) {
            if !self.bound.contains(id) {
                self.bound.insert(id.to_owned());
            }
        }
        fn record_root(&mut self, mut expr: &Expr) {
            loop {
                match expr {
                    Expr::Ident(id) => {
                        self.record_mut(id);
                        return;
                    }
                    Expr::Member(inner, _) | Expr::Index(inner, _) => expr = inner,
                    _ => return,
                }
            }
        }
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.record_bound(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.record_bound(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.record_bound(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.record_bound(name);
                    for p in params {
                        self.record_bound(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(id) => self.record_mut(id),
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
            match expr {
                Expr::Call(callee, _) => {
                    if let Expr::Member(obj, method) = callee.as_ref() {
                        if is_mutating_method_name(method.as_str()) {
                            self.record_root(obj);
                        }
                    }
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.record_bound(p);
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Scan {
        mutated: LookupSet::new(),
        bound: LookupSet::new(),
    };
    scan.visit_stmt(stmt);
    let mutated = scan.mutated.into_sorted_vec();
    let bound = scan.bound.into_sorted_vec();
    let mut bound_first_bytes = tables::FirstByteMask::default();
    for b in &bound {
        bound_first_bytes.insert(b.as_str());
    }
    (mutated, bound, bound_first_bytes)
}

/// Precomputed immutable AST scan for one retained declaration, stored inside
/// [`super::compile::phase_c_cache::CachedRetainedAst`] and automatically invalidated by
/// [`super::compile::Decl`] whenever any pass mutates the declaration.
#[derive(Debug)]
pub(crate) struct HoistAstScan {
    raw_tokens: Vec<String>,
    raw_strings: Vec<String>,
    bigint: bigint_props::CachedBigIntPropScan,
    tag_candidates: Vec<String>,
    tag_bad: Vec<String>,
    mutated_root_idents: Vec<String>,
    bound_idents: Vec<String>,
    bound_first_bytes: tables::FirstByteMask,
    has_potential_table_locals: bool,
    const_rhs_hash: Option<Hash128>,
    const_rhs_str: Option<String>,
    pass2_policy: HoistPolicy,
    pass2_entries: Vec<(FastHoistKey, Expr, HoistKey, ConstUsage)>,
    pass2_unreachable_throws: usize,
    pass2_has_u8_lut: bool,
    pass2_has_scalar_arr_bstr: bool,
    pass2_keys: Vec<FastHoistKey>,
}

fn scalar_arr_has_hoistable_bstr(expr: &Expr) -> bool {
    let Expr::Array(elems) = expr else {
        return false;
    };
    elems.iter().any(|elem| {
        matches!(
            elem.as_value(),
            Some(Expr::Str(s)) if is_hoistable_bstr(s)
        )
    })
}

impl HoistAstScan {
    pub(crate) fn compute(stmt: &Stmt, allow_bigint: bool, bstr_strings: bool) -> Self {
        let (raw_tokens, raw_strings) = exclusions::scan_raw_from_stmt(stmt);
        let bigint = bigint_props::scan_bigint_props_for_cache(stmt);
        let (tag_candidates, tag_bad) = tag_encode::scan_tags_for_cache(stmt);
        let (mutated_root_idents, bound_idents, bound_first_bytes) =
            collect_all_mutated_and_bound_idents(stmt);
        let has_potential_table_locals = match stmt {
            Stmt::FunctionDecl { body, .. } => !collect_potential_table_locals(body).is_empty(),
            _ => false,
        };
        let (const_rhs_hash, const_rhs_str) = match stmt {
            Stmt::Const(_, init_expr) => {
                let mut h = Hasher128::new();
                super::compile::fn_cache::hash_expr_canonical(init_expr, &mut h);
                (Some(h.finish()), Some(init_expr.to_string()))
            }
            _ => (None, None),
        };
        let pass2_policy = HoistPolicy {
            allow_bigint,
            bstr_strings,
        };
        let mut collector = HoistCollector {
            policy: pass2_policy,
            in_loop: false,
            entries: Vec::new(),
            index: LookupMap::new(),
            unreachable_throws: 0,
            item: CollectorItemState::default(),
        };
        collector.reset_item(stmt);
        collector.visit_stmt(stmt);
        let pass2_has_u8_lut = collector.item.u8_lut;
        let pass2_has_scalar_arr_bstr = collector.item.scalar_arr_bstr;
        let mut pass2_keys = std::mem::take(&mut collector.item.keys);
        pass2_keys.sort_unstable();
        pass2_keys.dedup();
        let pass2_entries: Vec<(FastHoistKey, Expr, HoistKey, ConstUsage)> = collector
            .entries
            .into_iter()
            .map(|(fk, expr, usage)| {
                let canonical = to_canonical_hoist_key(fk.tag, &expr);
                (fk, expr, canonical, usage)
            })
            .collect();
        Self {
            raw_tokens,
            raw_strings,
            bigint,
            tag_candidates,
            tag_bad,
            mutated_root_idents,
            bound_idents,
            bound_first_bytes,
            has_potential_table_locals,
            const_rhs_hash,
            const_rhs_str,
            pass2_policy,
            pass2_entries,
            pass2_unreachable_throws: collector.unreachable_throws,
            pass2_has_u8_lut,
            pass2_has_scalar_arr_bstr,
            pass2_keys,
        }
    }

    pub(crate) fn estimate_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.bigint.stats.len().saturating_mul(96))
            .saturating_add(self.pass2_entries.len().saturating_mul(224))
            .saturating_add(self.pass2_keys.len().saturating_mul(24))
            .saturating_add(self.const_rhs_str.as_ref().map_or(0, String::len));
        for s in self
            .raw_tokens
            .iter()
            .chain(self.raw_strings.iter())
            .chain(self.bigint.hard_excluded.iter())
            .chain(self.bigint.candidate_props.iter())
            .chain(self.tag_candidates.iter())
            .chain(self.tag_bad.iter())
            .chain(self.mutated_root_idents.iter())
            .chain(self.bound_idents.iter())
        {
            total = total.saturating_add(s.len() + std::mem::size_of::<String>());
        }
        for (outer, inner) in &self.bigint.conditional_exclusions {
            total = total
                .saturating_add(std::mem::size_of::<(String, String)>())
                .saturating_add(outer.len())
                .saturating_add(inner.len());
        }
        total.max(64)
    }
}

struct Pass2ItemHit {
    idx: usize,
    has_unreachable: bool,
    has_u8_lut: bool,
    has_scalar_arr_bstr: bool,
    keys: Vec<FastHoistKey>,
}

enum Pass2Expr<'a> {
    Cached(&'a Expr, &'a HoistKey),
    Owned(Expr),
}

impl Pass2Expr<'_> {
    #[inline]
    fn as_expr(&self) -> &Expr {
        match self {
            Self::Cached(e, _) => e,
            Self::Owned(e) => e,
        }
    }
}

struct Pass2Chunk<'a> {
    entries: Vec<(FastHoistKey, Pass2Expr<'a>, ConstUsage)>,
    unreachable_throws: usize,
    item_hits: Vec<Pass2ItemHit>,
}

struct Pass2Collection {
    counts: BTreeMap<HoistKey, (FastHoistKey, Expr, ConstUsage)>,
    unreachable_throws: usize,
    item_hits: Vec<Pass2ItemHit>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HoistPolicy {
    allow_bigint: bool,
    bstr_strings: bool,
}

#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-item AST scan flags cached across Pass 1 collection"
)]
struct CollectorItemState<'a> {
    current_decl: Option<&'a Stmt>,
    allow_u8_lut_cache: Option<bool>,
    mutated_slice_locals_cache: Option<BTreeSet<String>>,
    in_fn_body: bool,
    unreachable: bool,
    u8_lut: bool,
    scalar_arr_bstr: bool,
    keys: Vec<FastHoistKey>,
}

struct HoistCollector<'a> {
    policy: HoistPolicy,
    in_loop: bool,
    entries: Vec<(FastHoistKey, Expr, ConstUsage)>,
    index: LookupMap<FastHoistKey, Vec<usize>>,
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
        self.item.scalar_arr_bstr = false;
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
        if !self.item.unreachable && self.item.keys.is_empty() {
            return None;
        }
        let mut keys = std::mem::take(&mut self.item.keys);
        keys.sort_unstable();
        keys.dedup();
        Some(Pass2ItemHit {
            idx,
            has_unreachable: self.item.unreachable,
            has_u8_lut: self.item.u8_lut,
            has_scalar_arr_bstr: self.item.scalar_arr_bstr,
            keys,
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

    fn record(&mut self, key: FastHoistKey, expr: &Expr) {
        let bucket = self.index.entry(key).or_default();
        for &slot in bucket.iter() {
            if self.entries[slot].1 == *expr {
                self.entries[slot].2.count += 1;
                self.entries[slot].2.in_loop |= self.in_loop;
                self.item.keys.push(key);
                return;
            }
        }
        let slot = self.entries.len();
        self.entries.push((
            key,
            expr.clone(),
            ConstUsage {
                count: 1,
                in_loop: self.in_loop,
            },
        ));
        bucket.push(slot);
        self.item.keys.push(key);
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
                self.record(fast_expr_hoist_key(FastHoistTag::Loc, expr), expr);
                return;
            }
            Expr::Object(_) => {
                if let Some(lit) = bstr_const_slot_lit(expr) {
                    self.record(fast_str_hoist_key(FastHoistTag::BstrConstSlot, lit), expr);
                    return;
                }
            }
            Expr::Index(obj, idx) => {
                if is_u8_lut_lit(obj) && self.allow_u8_lut() {
                    self.item.u8_lut = true;
                    self.record(fast_expr_hoist_key(FastHoistTag::U8Lut, obj), obj);
                    self.visit_expr(idx);
                    return;
                }
                if is_scalar_array_lit(obj, 2, self.policy.allow_bigint) {
                    if self.policy.bstr_strings && scalar_arr_has_hoistable_bstr(obj) {
                        self.item.scalar_arr_bstr = true;
                    }
                    self.record(fast_expr_hoist_key(FastHoistTag::ScalarArr, obj), obj);
                    self.visit_expr(idx);
                    return;
                }
            }
            Expr::Arrow(params, ArrowBody::Expr(inner))
                if params.is_empty() && is_pure_factory_expr(inner, self.policy.allow_bigint) =>
            {
                self.record(fast_expr_hoist_key(FastHoistTag::PureFactory, expr), expr);
                return;
            }
            Expr::Call(..) => {
                if let Some(lit) = bstr_bytes_const_lit(expr) {
                    self.record(fast_str_hoist_key(FastHoistTag::BstrBytesConst, lit), expr);
                    return;
                }
                if self.item.in_fn_body {
                    if let Some(align) = empty_dangling_slice_align(expr) {
                        self.record(
                            fast_u32_hoist_key(FastHoistTag::EmptySlice, align),
                            &canonical_empty_slice_init(align),
                        );
                        return;
                    }
                }
                if let Some((helper, args)) = ast_util::rt_call(expr) {
                    if let Some(dag_idx) = pod_dag_arg_index(helper) {
                        if let Some(ArgOrElem::Value(dag_expr)) = args.get(dag_idx) {
                            if is_pod_dag_lit(dag_expr) {
                                self.record(
                                    fast_expr_hoist_key(FastHoistTag::PodDag, dag_expr),
                                    dag_expr,
                                );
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
                self.record(fast_str_hoist_key(FastHoistTag::Bstr, s), expr);
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Returns `true` if a hoistable constant expression contains any identifier (e.g. `BigInt`,
/// `Uint8Array`, `__rt`, `Error`, `Infinity`, `NaN`). Pure literals (`Num`, `Str`, `Bool`, `Null`,
/// `Undefined`, `BigInt` literal, and arrays/objects/arrows built solely from them) return `false`.
fn expr_may_reference_ident(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::BigInt(_) => false,
        Expr::Unary(_, inner) => expr_may_reference_ident(inner),
        Expr::Array(elems) => elems.iter().any(|elem| match elem {
            ArgOrElem::Value(e) | ArgOrElem::Spread(e) => expr_may_reference_ident(e),
        }),
        Expr::Object(entries) => entries.iter().any(|(_, v)| expr_may_reference_ident(v)),
        Expr::Arrow(_, ArrowBody::Expr(inner)) => expr_may_reference_ident(inner),
        _ => true,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum EmptySliceHoistMode {
    None,
    TrackMutatedLocals,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-item AST rewrite mode and mutation-tracking flags"
)]
struct HoistRewriter<'a> {
    policy: HoistPolicy,
    allow_u8_lut: bool,
    in_fn_body: bool,
    empty_slice_mode: EmptySliceHoistMode,
    mutated_slice_locals: Option<BTreeSet<String>>,
    current_item: &'a str,
    shadowed: BTreeSet<String>,
    const_map: &'a LookupMap<FastHoistKey, Vec<(Expr, JsName)>>,
    unreachable_fn: Option<&'a JsName>,
    changed: bool,
    removed_any_ident: bool,
    added_idents: Vec<JsName>,
}

impl HoistRewriter<'_> {
    fn rewrite_stmt(&mut self, stmt: &mut Stmt) {
        jsast::VisitMut::visit_stmt_mut(self, stmt);
    }

    fn resolve(&self, key: FastHoistKey, expr: &Expr) -> Option<&JsName> {
        let bucket = self.const_map.get(&key)?;
        bucket.iter().find_map(|(stored, hoisted)| {
            (*stored == *expr
                && hoisted.as_str() != self.current_item
                && !self.shadowed.contains(hoisted.as_str()))
            .then_some(hoisted)
        })
    }

    fn is_mutated_slice_local(&self, ident: &str) -> bool {
        self.mutated_slice_locals
            .as_ref()
            .is_some_and(|s| s.contains(ident))
    }

    #[inline]
    fn record_rewrite(&mut self, hoisted: &JsName, may_remove_ident: bool) {
        self.changed = true;
        self.removed_any_ident |= may_remove_ident;
        if !self.removed_any_ident {
            self.added_idents.push(hoisted.clone());
        }
    }
}

impl jsast::VisitMut for HoistRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { body, .. } => {
                let prev_in_fn = self.in_fn_body;
                let prev_mut = self.mutated_slice_locals.take();
                self.in_fn_body = true;
                if self.empty_slice_mode == EmptySliceHoistMode::TrackMutatedLocals {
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
                        self.record_rewrite(ur_name, true);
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
                    let key = fast_expr_hoist_key(FastHoistTag::Loc, expr);
                    if let Some(hoisted) = self.resolve(key, expr).cloned() {
                        let may_remove = expr_may_reference_ident(expr);
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.record_rewrite(&hoisted, may_remove);
                        return;
                    }
                } else if let Some(lit) = bstr_const_slot_lit(expr) {
                    let key = fast_str_hoist_key(FastHoistTag::BstrConstSlot, lit);
                    if let Some(hoisted) = self.resolve(key, expr).cloned() {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.record_rewrite(&hoisted, true);
                    }
                    return;
                }
            }
            Expr::Index(obj, idx) => {
                if self.allow_u8_lut && is_u8_lut_lit(obj) {
                    let key = fast_expr_hoist_key(FastHoistTag::U8Lut, obj);
                    if let Some(hoisted) = self.resolve(key, obj).cloned() {
                        **obj = Expr::Ident(hoisted.as_str().to_owned());
                        self.record_rewrite(&hoisted, true);
                        self.visit_expr_mut(idx);
                        return;
                    }
                }
                if is_scalar_array_lit(obj, 2, self.policy.allow_bigint) {
                    let key = fast_expr_hoist_key(FastHoistTag::ScalarArr, obj);
                    if let Some(hoisted) = self.resolve(key, obj).cloned() {
                        let may_remove = expr_may_reference_ident(obj);
                        **obj = Expr::Ident(hoisted.as_str().to_owned());
                        self.record_rewrite(&hoisted, may_remove);
                        self.visit_expr_mut(idx);
                        return;
                    }
                }
            }
            Expr::Arrow(params, ArrowBody::Expr(inner))
                if params.is_empty() && is_pure_factory_expr(inner, self.policy.allow_bigint) =>
            {
                let key = fast_expr_hoist_key(FastHoistTag::PureFactory, expr);
                if let Some(hoisted) = self.resolve(key, expr).cloned() {
                    let may_remove = expr_may_reference_ident(expr);
                    *expr = Expr::Ident(hoisted.as_str().to_owned());
                    self.record_rewrite(&hoisted, may_remove);
                    return;
                }
            }
            Expr::Call(callee, args) => {
                if let Some(lit) = bstr_bytes_const_call_lit(callee, args) {
                    let key = fast_str_hoist_key(FastHoistTag::BstrBytesConst, lit);
                    if let Some(hoisted) = self.resolve(key, expr).cloned() {
                        *expr = Expr::Ident(hoisted.as_str().to_owned());
                        self.record_rewrite(&hoisted, true);
                    }
                    return;
                }
                if self.in_fn_body {
                    if let Some(align) = empty_dangling_slice_call_align(callee, args) {
                        let key = fast_u32_hoist_key(FastHoistTag::EmptySlice, align);
                        let canonical = canonical_empty_slice_init(align);
                        if let Some(hoisted) = self.resolve(key, &canonical).cloned() {
                            *expr = Expr::Ident(hoisted.as_str().to_owned());
                            self.record_rewrite(&hoisted, true);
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
                            let key = fast_expr_hoist_key(FastHoistTag::PodDag, dag_expr);
                            if let Some(hoisted) = self.resolve(key, dag_expr).cloned() {
                                *dag_expr = Expr::Ident(hoisted.as_str().to_owned());
                                self.record_rewrite(&hoisted, false);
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
                let key = fast_str_hoist_key(FastHoistTag::Bstr, s);
                if let Some(hoisted) = self.resolve(key, expr).cloned() {
                    *expr = Expr::Ident(hoisted.as_str().to_owned());
                    self.record_rewrite(&hoisted, false);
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
fn is_pure_const_item_expr(
    expr: &Expr,
    pure_idents: &LookupSet<&str>,
    self_name: &str,
    allow_bigint: bool,
) -> bool {
    if is_pure_scalar_lit(expr, allow_bigint) {
        return true;
    }
    match expr {
        Expr::Ident(id) => id != self_name && pure_idents.contains(id.as_str()),
        Expr::Array(elems) => elems.iter().all(|e| {
            e.as_value()
                .is_some_and(|v| is_pure_const_item_expr(v, pure_idents, self_name, allow_bigint))
        }),
        Expr::Object(_) if bstr_const_slot_lit(expr).is_some() => self_name != "__rt",
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| is_pure_const_item_expr(v, pure_idents, self_name, allow_bigint)),
        Expr::New(ctor, args) => {
            matches!(
                ctor.as_ref(),
                Expr::Ident(id)
                    if id != self_name
                        && matches!(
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
        Expr::Call(..) => {
            self_name != "__rt"
                && matches!(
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
                )
        }
        Expr::Arrow(params, ArrowBody::Expr(inner)) => {
            if params.is_empty() {
                self_name != "BigInt" && is_pure_factory_expr(inner, allow_bigint)
            } else if let Expr::Call(callee, args) = inner.as_ref() {
                matches!(
                    callee.as_ref(),
                    Expr::Ident(id) if id != self_name && pure_idents.contains(id.as_str())
                ) && !params.iter().any(|p| p == self_name)
                    && args.iter().all(|arg| {
                        arg.as_value().is_some_and(|v| match v {
                            Expr::Undefined => true,
                            Expr::Ident(p) => p != self_name && params.contains(p),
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

fn is_pure_literal_const_array_stmt(stmt: &Stmt) -> Option<&str> {
    let Stmt::Const(name, Expr::Array(elems)) = stmt else {
        return None;
    };
    elems
        .iter()
        .all(|e| {
            matches!(
                e,
                ArgOrElem::Value(
                    Expr::Num(_)
                        | Expr::Str(_)
                        | Expr::Bool(_)
                        | Expr::Null
                        | Expr::Undefined
                        | Expr::BigInt(_)
                )
            )
        })
        .then_some(name.as_str())
}

/// Collects every top-level `const`/`let` item name rooted in an assignment target or mutating
/// method call across `lowered` AND builds [`FallbackRowScan`] binding/raw-token summaries in the
/// same parallel pass for rows lacking a valid cached [`HoistAstScan`].
fn collect_mutated_and_fallback_scans<R: HoistRow>(
    lowered: &[R],
    initial_asts: Option<&[Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>]>,
    bigint_mutated: Option<&[bool]>,
) -> (BTreeSet<String>, Vec<Option<FallbackRowScan>>) {
    let mut candidates: LookupSet<&str> = LookupSet::new();
    let mut first_byte_mask = [0u64; 4];
    for row in lowered {
        let entry = row.entry();
        let Some(item) = entry.item() else { continue };
        match item.decl {
            Stmt::Const(n, _) | Stmt::Let(n, Some(_)) if n == entry.name().as_str() => {
                let s = entry.name().as_str();
                candidates.insert(s);
                if let Some(&b) = s.as_bytes().first() {
                    first_byte_mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
            }
            _ => {}
        }
    }
    let check_mut = !candidates.is_empty();

    struct MutAndBoundScan<'a> {
        candidates: &'a LookupSet<&'a str>,
        first_byte_mask: [u64; 4],
        check_mut: bool,
        mutated: LookupSet<String>,
        bound: LookupSet<String>,
        raw_tokens: BTreeSet<String>,
        raw_strings_scratch: BTreeSet<String>,
    }
    impl MutAndBoundScan<'_> {
        #[inline]
        fn record_ident(&mut self, id: &str) {
            if !self.check_mut {
                return;
            }
            let Some(&b) = id.as_bytes().first() else {
                return;
            };
            if (self.first_byte_mask[(b >> 6) as usize] & (1u64 << (b & 63))) == 0 {
                return;
            }
            if self.candidates.contains(id) && !self.mutated.contains(id) {
                self.mutated.insert(id.to_owned());
            }
        }

        #[inline]
        fn record_bound(&mut self, id: &str) {
            if !self.bound.contains(id) {
                self.bound.insert(id.to_owned());
            }
        }

        fn record_root(&mut self, mut expr: &Expr) {
            if !self.check_mut {
                return;
            }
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
    impl Visit for MutAndBoundScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => self.record_bound(n),
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.record_bound(n);
                    }
                }
                Stmt::TryCatch { binding, .. } => self.record_bound(binding),
                Stmt::FunctionDecl { name, params, .. } => {
                    self.record_bound(name);
                    for p in params {
                        self.record_bound(p);
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }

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
            match expr {
                Expr::Call(callee, _) => {
                    if self.check_mut {
                        if let Expr::Member(obj, method) = callee.as_ref() {
                            if is_mutating_method_name(method.as_str()) {
                                self.record_root(obj);
                            }
                        }
                    }
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        self.record_bound(p);
                    }
                }
                Expr::Raw(text) => {
                    exclusions::collect_js_text_tokens_and_strings(
                        text,
                        &mut self.raw_tokens,
                        &mut self.raw_strings_scratch,
                    );
                    self.raw_strings_scratch.clear();
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    type MutScanChunk = (Vec<String>, Vec<(usize, FallbackRowScan)>);
    let chunks = par_chunks(lowered.len());
    let partials: Vec<MutScanChunk> = crate::par::map(&chunks, |range| {
        let mut scan = MutAndBoundScan {
            candidates: &candidates,
            first_byte_mask,
            check_mut,
            mutated: LookupSet::new(),
            bound: LookupSet::new(),
            raw_tokens: BTreeSet::new(),
            raw_strings_scratch: BTreeSet::new(),
        };
        let mut local_fallbacks: Vec<(usize, FallbackRowScan)> = Vec::new();
        for idx in range.clone() {
            if let Some(item) = lowered[idx].entry().item() {
                let scan_opt = item.cached_scan().or_else(|| {
                    if bigint_mutated.is_some_and(|m| m[idx]) {
                        return None;
                    }
                    initial_asts?.get(idx)?.as_deref()?.hoist_scan.as_ref()
                });
                if let Some(cached) = scan_opt {
                    if check_mut {
                        for id in &cached.mutated_root_idents {
                            scan.record_ident(id);
                        }
                    }
                } else if let Some(const_name) = is_pure_literal_const_array_stmt(item.decl) {
                    let mut bound_first_bytes = tables::FirstByteMask::default();
                    bound_first_bytes.insert(const_name);
                    local_fallbacks.push((
                        idx,
                        FallbackRowScan {
                            bound_idents: vec![const_name.to_owned()],
                            bound_first_bytes,
                            raw_tokens: Vec::new(),
                        },
                    ));
                } else {
                    scan.bound = LookupSet::new();
                    scan.raw_tokens.clear();
                    scan.visit_stmt(item.decl);
                    let bound_idents = std::mem::take(&mut scan.bound).into_sorted_vec();
                    let mut bound_first_bytes = tables::FirstByteMask::default();
                    for b in &bound_idents {
                        bound_first_bytes.insert(b.as_str());
                    }
                    let raw_tokens: Vec<String> =
                        std::mem::take(&mut scan.raw_tokens).into_iter().collect();
                    local_fallbacks.push((
                        idx,
                        FallbackRowScan {
                            bound_idents,
                            bound_first_bytes,
                            raw_tokens,
                        },
                    ));
                }
            }
        }
        (scan.mutated.into_sorted_vec(), local_fallbacks)
    });
    let mut out = BTreeSet::new();
    let mut fallback_scans: Vec<Option<FallbackRowScan>> =
        (0..lowered.len()).map(|_| None).collect();
    for (part_mut, part_fb) in partials {
        out.extend(part_mut);
        for (idx, fb) in part_fb {
            fallback_scans[idx] = Some(fb);
        }
    }
    (out, fallback_scans)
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
    if let Some(cached) = item.cached_scan().and_then(|c| c.const_rhs_str.as_ref()) {
        return Some((is_u8_slot, cached.clone()));
    }
    Some((is_u8_slot, init_expr.to_string()))
}

fn hash_const_rhs_key<R: HoistRow>(row: &R) -> Option<(bool, Hash128)> {
    let entry = row.entry();
    let item = entry.item()?;
    let Stmt::Const(_, init_expr) = item.decl else {
        return None;
    };
    let is_u8_slot = entry
        .name()
        .as_str()
        .starts_with(crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX);
    if let Some(cached_hash) = item.cached_scan().and_then(|c| c.const_rhs_hash) {
        return Some((is_u8_slot, cached_hash));
    }
    let mut h = Hasher128::new();
    super::compile::fn_cache::hash_expr_canonical(init_expr, &mut h);
    Some((is_u8_slot, h.finish()))
}

fn find_unsafe_const_redirects<R: HoistRow>(
    lowered: &[R],
    redirects: &BTreeMap<String, String>,
    binding_hints: Option<&BindingScanHints<'_>>,
) -> (BTreeSet<String>, Vec<usize>) {
    let mut redir_map: LookupMap<&str, &str> = LookupMap::with_capacity(redirects.len());
    let mut first_bytes = tables::FirstByteMask::default();
    for (k, v) in redirects {
        redir_map.insert(k.as_str(), v.as_str());
        first_bytes.insert(k.as_str());
    }
    let chunks = par_chunks(lowered.len());
    let partials: Vec<(BTreeSet<String>, Vec<usize>)> = crate::par::map(&chunks, |range| {
        let mut local_unsafe = BTreeSet::new();
        let mut local_matches = Vec::new();
        for idx in range.clone() {
            let entry = lowered[idx].entry();
            if first_bytes.may_contain(entry.name().as_str())
                && redir_map.contains_key(entry.name().as_str())
            {
                continue;
            }
            let Some(item) = entry.item() else { continue };
            let any_hit = item
                .refs
                .iter()
                .any(|r| first_bytes.may_contain(r.as_str()) && redir_map.contains_key(r.as_str()));
            if !any_hit {
                continue;
            }
            local_matches.push(idx);
            let bound_scan = item
                .cached_scan()
                .map(BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(idx)));
            if let Some(scan) = bound_scan {
                for r in item.refs {
                    if !first_bytes.may_contain(r.as_str()) {
                        continue;
                    }
                    if let Some(&canon) = redir_map.get(r.as_str()) {
                        let hit = (scan.bound_first_bytes.may_contain(r.as_str())
                            && scan
                                .bound_idents
                                .binary_search_by(|b| b.as_str().cmp(r.as_str()))
                                .is_ok())
                            || (scan.bound_first_bytes.may_contain(canon)
                                && scan
                                    .bound_idents
                                    .binary_search_by(|b| b.as_str().cmp(canon))
                                    .is_ok());
                        if hit {
                            local_unsafe.insert(r.as_str().to_owned());
                        }
                    }
                }
            } else {
                let mut local_involved = BTreeSet::new();
                for r in item.refs {
                    if first_bytes.may_contain(r.as_str()) {
                        if let Some(&canon) = redir_map.get(r.as_str()) {
                            local_involved.insert(r.as_str().to_owned());
                            local_involved.insert(canon.to_owned());
                        }
                    }
                }
                let bound = collect_bound_idents_in_set(item.decl, &local_involved);
                if !bound.is_empty() {
                    for r in item.refs {
                        if first_bytes.may_contain(r.as_str()) {
                            if let Some(&canon) = redir_map.get(r.as_str()) {
                                if bound.contains(r.as_str()) || bound.contains(canon) {
                                    local_unsafe.insert(r.as_str().to_owned());
                                }
                            }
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
/// lexical shadowing. Returns `(deduped_any, surviving)` with precomputed RHS hashes for lazy
/// [`seed_table_dedup`].
/// Surviving pure `ItemKind::Const` entry passed from [`deduplicate_const_items`] to
/// [`seed_table_dedup`] with its precomputed canonical RHS hash and any already-rendered RHS string.
struct SurvivingPureConst {
    idx: usize,
    rhs_hash: Option<Hash128>,
    rhs_str: Option<String>,
}

#[expect(
    clippy::too_many_lines,
    reason = "fixed-point const deduplicator with hash-first bucket rendering and binding-safe redirects"
)]
fn deduplicate_const_items<R: HoistRow>(
    lowered: &mut [R],
    state: &mut HoistProgramState<'_>,
    allow_bigint: bool,
    binding_hints: Option<&BindingScanHints<'_>>,
    pass2_invalidated: &mut [bool],
) -> (bool, Vec<SurvivingPureConst>) {
    let table = &*state.table;
    let defined = &*state.defined;
    let live = &*state.live;
    let const_items = &mut *state.const_items;
    let exclusions = state.exclusions;
    let mutated_idents = state.mutated_idents;
    let mut pinned: LookupSet<&str> = LookupSet::with_capacity(exclusions.raw_tokens.len());
    for tok in &exclusions.raw_tokens {
        pinned.insert(tok.as_str());
    }
    let (eligible_indices, mut cached_hash): (Vec<usize>, Vec<Option<(bool, Hash128)>>) = {
        let mut pure_idents: LookupSet<&str> =
            LookupSet::with_capacity(const_items.len() + lowered.len());
        for c in const_items.iter() {
            pure_idents.insert(c.as_str());
        }
        let mut lowered_ok: LookupSet<&str> = LookupSet::with_capacity(lowered.len());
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
        for name in live {
            let Some(item) = table.get(name) else {
                continue;
            };
            if matches!(item.kind, ItemKind::Fn | ItemKind::Vtable) {
                pure_idents.insert(item.name.as_str());
            }
            if !lowered_ok.contains(item.name.as_str()) {
                for r in &item.refs {
                    pinned.insert(r.as_str());
                }
            }
        }

        type PureConstPartial = Vec<(usize, Option<(bool, Hash128)>)>;
        let chunks = par_chunks(lowered.len());
        let partials: Vec<PureConstPartial> = crate::par::map(&chunks, |range| {
            let mut out = Vec::new();
            for idx in range.clone() {
                let entry = lowered[idx].entry();
                let name = entry.name();
                let Some(item) = entry.item() else { continue };
                let Stmt::Const(decl_name, init_expr) = item.decl else {
                    continue;
                };
                if decl_name != name.as_str() || !live.contains(name) || !defined.contains(name) {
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
                    || !is_pure_const_item_expr(
                        init_expr,
                        &pure_idents,
                        name.as_str(),
                        allow_bigint,
                    )
                {
                    continue;
                }
                let hkey = hash_const_rhs_key(&lowered[idx]);
                out.push((idx, hkey));
            }
            out
        });
        let total: usize = partials.iter().map(Vec::len).sum();
        let mut indices = Vec::with_capacity(total);
        let mut hashes = Vec::with_capacity(total);
        for part in partials {
            for (idx, hkey) in part {
                indices.push(idx);
                hashes.push(hkey);
            }
        }
        (indices, hashes)
    };
    if eligible_indices.is_empty() {
        return (false, Vec::new());
    }

    let mut cached_rhs: Vec<Option<(bool, String)>> = vec![None; eligible_indices.len()];

    // Up to 4 fixpoint rounds so nested const tables referencing deduplicated inner consts also
    // collapse into identical canonical expressions. Hash first via `hash_expr_canonical` and
    // render `to_string()` lazily ONLY for multi-item hash buckets.
    let mut eliminated: BTreeSet<String> = BTreeSet::new();
    let mut dirty_eligible: Vec<usize> = Vec::new();
    let mut deduped_any = false;
    for round in 0..4 {
        if round > 0 {
            if dirty_eligible.is_empty() {
                break;
            }
            if dirty_eligible.len() >= 16 && crate::par::num_threads() > 1 {
                let updated: Vec<Option<(bool, Hash128)>> =
                    crate::par::map(&dirty_eligible, |&pos| {
                        hash_const_rhs_key(&lowered[eligible_indices[pos]])
                    });
                for (pos, key) in dirty_eligible.drain(..).zip(updated) {
                    cached_hash[pos] = key;
                    cached_rhs[pos] = None;
                }
            } else {
                for pos in dirty_eligible.drain(..) {
                    cached_hash[pos] = hash_const_rhs_key(&lowered[eligible_indices[pos]]);
                    cached_rhs[pos] = None;
                }
            }
        }

        let mut hash_to_bucket: LookupMap<(bool, Hash128), usize> = LookupMap::new();
        let mut buckets: Vec<Vec<usize>> = Vec::new();
        for (pos, &idx) in eligible_indices.iter().enumerate() {
            let entry = lowered[idx].entry();
            if eliminated.contains(entry.name().as_str()) {
                continue;
            }
            let Some(hkey) = cached_hash[pos] else {
                continue;
            };
            if let Some(&bidx) = hash_to_bucket.get(&hkey) {
                buckets[bidx].push(pos);
            } else {
                let bidx = buckets.len();
                hash_to_bucket.insert(hkey, bidx);
                buckets.push(vec![pos]);
            }
        }
        let mut to_render: Vec<usize> = Vec::new();
        for positions in &buckets {
            if positions.len() < 2 {
                continue;
            }
            for &pos in positions {
                if cached_rhs[pos].is_none() {
                    to_render.push(pos);
                }
            }
        }
        if !to_render.is_empty() {
            if to_render.len() >= 16 && crate::par::num_threads() > 1 {
                let rendered: Vec<Option<(bool, String)>> = crate::par::map(&to_render, |&pos| {
                    render_const_rhs_key(&lowered[eligible_indices[pos]])
                });
                for (pos, rhs) in to_render.into_iter().zip(rendered) {
                    cached_rhs[pos] = rhs;
                }
            } else {
                for pos in to_render {
                    cached_rhs[pos] = render_const_rhs_key(&lowered[eligible_indices[pos]]);
                }
            }
        }

        let mut redirects: BTreeMap<String, String> = BTreeMap::new();
        {
            let mut by_rhs: BTreeMap<(bool, &str), Vec<JsName>> = BTreeMap::new();
            for positions in &buckets {
                if positions.len() < 2 {
                    continue;
                }
                for &pos in positions {
                    let Some((is_u8_slot, rhs_str)) = cached_rhs[pos].as_ref() else {
                        continue;
                    };
                    let idx = eligible_indices[pos];
                    by_rhs
                        .entry((*is_u8_slot, rhs_str.as_str()))
                        .or_default()
                        .push(lowered[idx].entry().name().clone());
                }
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
        let (unsafe_dups, matching_indices) =
            find_unsafe_const_redirects(lowered, &redirects, binding_hints);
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

        let rewrite_tasks: Vec<(usize, ())> = matching_indices
            .into_iter()
            .map(|idx| {
                pass2_invalidated[idx] = true;
                (idx, ())
            })
            .collect();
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

    for pos in dirty_eligible {
        cached_hash[pos] = None;
        cached_rhs[pos] = None;
    }
    let surviving: Vec<SurvivingPureConst> = eligible_indices
        .into_iter()
        .zip(cached_hash)
        .zip(cached_rhs)
        .filter(|&((idx, _), _)| !eliminated.contains(lowered[idx].entry().name().as_str()))
        .map(|((idx, h), rhs)| SurvivingPureConst {
            idx,
            rhs_hash: h.map(|(_, digest)| digest),
            rhs_str: rhs.map(|(_, s)| s),
        })
        .collect();
    (deduped_any, surviving)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum LazySeedKind {
    PureFactory,
    ScalarArr,
}

struct LazySeedEntry {
    idx: usize,
    name: JsName,
    rendered: Option<String>,
}

/// Lazy `Hash128`-indexed table of surviving pure `ItemKind::Const` items whose RHS strings are
/// rendered on demand ONLY when a Pass 1 / Pass 2 candidate matches their canonical AST `Hash128`.
/// Avoids eagerly formatting multi-megabyte immutable lookup tables into `table_dedup` when zero
/// local/Pass-2 expressions match them, while preserving exact deterministic `JsName` tie-breaking.
#[derive(Default)]
struct SeededConstIndex {
    buckets: LookupMap<(LazySeedKind, Hash128), Vec<LazySeedEntry>>,
}

impl SeededConstIndex {
    fn resolve<R: HoistRow>(
        &mut self,
        kind: LazySeedKind,
        expr: &Expr,
        key: &HoistKey,
        lowered: &[R],
        table_dedup: &mut BTreeMap<HoistKey, JsName>,
    ) -> Option<JsName> {
        if let Some(existing) = table_dedup.get(key) {
            return Some(existing.clone());
        }
        if self.buckets.is_empty() {
            return None;
        }
        let mut h = Hasher128::new();
        super::compile::fn_cache::hash_expr_canonical(expr, &mut h);
        let digest = h.finish();
        let entries = self.buckets.get_mut(&(kind, digest))?;
        let target_str = match key {
            HoistKey::PureFactory(s) | HoistKey::ScalarArr(s) => s.as_str(),
            _ => return None,
        };
        // Entries are pre-sorted in ascending `JsName` order so the first matching entry matches
        // eager `table_dedup.entry(key).or_insert(name)` bit-for-bit.
        for entry in entries.iter_mut() {
            let rendered = entry.rendered.get_or_insert_with(|| {
                let Some(item) = lowered[entry.idx].entry().item() else {
                    return String::new();
                };
                if let Some(cached) = item.cached_scan().and_then(|c| c.const_rhs_str.as_ref()) {
                    return cached.clone();
                }
                match item.decl {
                    Stmt::Const(_, init_expr) => init_expr.to_string(),
                    _ => String::new(),
                }
            });
            if rendered.as_str() == target_str {
                table_dedup
                    .entry(key.clone())
                    .or_insert_with(|| entry.name.clone());
                return Some(entry.name.clone());
            }
        }
        None
    }
}

/// Seeds `table_dedup` (eagerly for cheap string/bstr keys) and `SeededConstIndex` (lazily by
/// precomputed canonical AST `Hash128` for `ScalarArr` / `PureFactory` consts) in deterministic
/// `JsName` order so Pass 1 and Pass 2 reuse surviving consts without rendering unused giant tables.
fn seed_table_dedup<R: HoistRow>(
    lowered: &[R],
    live: &BTreeSet<JsName>,
    mut surviving: Vec<SurvivingPureConst>,
    allow_bigint: bool,
    bstr_strings: bool,
    table_dedup: &mut BTreeMap<HoistKey, JsName>,
) -> SeededConstIndex {
    surviving.retain(|c| live.contains(lowered[c.idx].entry().name()));
    surviving.sort_by(|a, b| {
        lowered[a.idx]
            .entry()
            .name()
            .cmp(lowered[b.idx].entry().name())
    });

    enum SeedEntry {
        Eager(HoistKey, JsName),
        Lazy(LazySeedKind, Hash128, LazySeedEntry),
    }

    let classify = |entry_in: SurvivingPureConst| -> Option<SeedEntry> {
        let SurvivingPureConst {
            idx,
            rhs_hash: hash_opt,
            rhs_str: rhs_opt,
        } = entry_in;
        let entry = lowered[idx].entry();
        let item = entry.item()?;
        let Stmt::Const(_, init_expr) = item.decl else {
            return None;
        };
        let name = entry.name().clone();
        let expr_hash = || {
            hash_opt
                .or_else(|| item.cached_scan().and_then(|c| c.const_rhs_hash))
                .unwrap_or_else(|| {
                    let mut h = Hasher128::new();
                    super::compile::fn_cache::hash_expr_canonical(init_expr, &mut h);
                    h.finish()
                })
        };
        if matches!(
            init_expr,
            Expr::Arrow(params, ArrowBody::Expr(inner))
                if params.is_empty() && is_pure_factory_expr(inner, allow_bigint)
        ) {
            return Some(SeedEntry::Lazy(
                LazySeedKind::PureFactory,
                expr_hash(),
                LazySeedEntry {
                    idx,
                    name,
                    rendered: rhs_opt,
                },
            ));
        }
        if bstr_strings {
            if let Expr::Str(s) = init_expr {
                return is_hoistable_bstr(s)
                    .then(|| SeedEntry::Eager(HoistKey::Bstr(s.clone()), name));
            }
        }
        if let Some(lit) = bstr_bytes_const_lit(init_expr) {
            return Some(SeedEntry::Eager(
                HoistKey::BstrBytesConst(lit.to_owned()),
                name,
            ));
        }
        if let Some(lit) = bstr_const_slot_lit(init_expr) {
            return Some(SeedEntry::Eager(
                HoistKey::BstrConstSlot(lit.to_owned()),
                name,
            ));
        }
        if let Some(align) = empty_dangling_slice_align(init_expr) {
            return Some(SeedEntry::Eager(HoistKey::EmptySlice(align), name));
        }
        if matches!(init_expr, Expr::Array(_) | Expr::Object(_) | Expr::New(..))
            && !is_location_object(init_expr)
        {
            return Some(SeedEntry::Lazy(
                LazySeedKind::ScalarArr,
                expr_hash(),
                LazySeedEntry {
                    idx,
                    name,
                    rendered: rhs_opt,
                },
            ));
        }
        None
    };

    let entries: Vec<Option<SeedEntry>> = if surviving.len() >= 32 && crate::par::num_threads() > 1
    {
        crate::par::map_owned(surviving, classify)
    } else {
        surviving.into_iter().map(classify).collect()
    };

    let mut seeded = SeededConstIndex::default();
    for entry in entries.into_iter().flatten() {
        match entry {
            SeedEntry::Eager(key, name) => {
                table_dedup.entry(key).or_insert(name);
            }
            SeedEntry::Lazy(kind, hash, seed_entry) => {
                seeded
                    .buckets
                    .entry((kind, hash))
                    .or_default()
                    .push(seed_entry);
            }
        }
    }
    seeded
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
    seeded_consts: &'a mut SeededConstIndex,
    used_rt_helper: &'a mut bool,
}

struct LocalTableCandidate {
    local: String,
    key: HoistKey,
    raw_key: Option<(HoistKey, Expr)>,
    arr_expr: Expr,
}

struct DiscoveredFnTables {
    idx: usize,
    shadowed: BTreeSet<String>,
    candidates: Vec<LocalTableCandidate>,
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
    initial_asts: Option<&[Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>]>,
    bigint_mutated: Option<&[bool]>,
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
            let scan_opt = lowered_item.cached_scan().or_else(|| {
                if bigint_mutated.is_some_and(|m| m[idx]) {
                    return None;
                }
                initial_asts?.get(idx)?.as_deref()?.hoist_scan.as_ref()
            });
            if scan_opt.is_some_and(|c| !c.has_potential_table_locals) {
                continue;
            }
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

            let mut candidates: Vec<LocalTableCandidate> = Vec::new();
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
                        .then(|| (HoistKey::ScalarArr(raw_expr.to_string()), raw_expr));
                    candidates.push(LocalTableCandidate {
                        local: local.clone(),
                        key,
                        raw_key,
                        arr_expr,
                    });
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
fn hoist_local_tables<R: HoistRow>(
    lowered: &mut [R],
    state: &mut TableHoistState<'_>,
    initial_asts: Option<&[Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>]>,
    bigint_mutated: Option<&[bool]>,
    bindings_changed: Option<&mut [bool]>,
    pass2_invalidated: Option<&mut [bool]>,
) -> bool {
    let const_items = state.const_items;
    let discovered_chunks = discover_fn_tables(
        lowered,
        const_items,
        state.allow_bigint,
        initial_asts,
        bigint_mutated,
    );

    let mut added_any = false;
    let mut pending_synth: Vec<PendingSynthConst> = Vec::new();
    let mut rewrites: Vec<(usize, FnTableRewrite)> = Vec::new();
    for chunk in discovered_chunks {
        for fn_tables in chunk {
            let mut hoisted_set: BTreeSet<String> = BTreeSet::new();
            let mut replacements: Vec<(String, JsName)> = Vec::new();
            for LocalTableCandidate {
                local,
                key,
                raw_key,
                arr_expr,
            } in fn_tables.candidates
            {
                let existing = state
                    .seeded_consts
                    .resolve(
                        LazySeedKind::ScalarArr,
                        &arr_expr,
                        &key,
                        lowered,
                        state.table_dedup,
                    )
                    .or_else(|| {
                        raw_key.as_ref().and_then(|(rk, raw_expr)| {
                            state.seeded_consts.resolve(
                                LazySeedKind::ScalarArr,
                                raw_expr,
                                rk,
                                lowered,
                                state.table_dedup,
                            )
                        })
                    })
                    .filter(|name| !fn_tables.shadowed.contains(name.as_str()));
                let hc_name = if let Some(existing) = existing {
                    existing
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

    if let Some(bc) = bindings_changed {
        for &(idx, _) in &rewrites {
            bc[idx] = true;
        }
    }
    if let Some(p2_inv) = pass2_invalidated {
        for &(idx, _) in &rewrites {
            p2_inv[idx] = true;
        }
    }
    apply_local_table_rewrites(lowered, rewrites, const_items);
    added_any
}

fn collect_pass2_counts<'a, R: HoistRow>(
    lowered: &'a [R],
    allow_bigint: bool,
    bstr_strings: bool,
    initial_asts: Option<&'a [Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>]>,
    pass2_invalidated: Option<&[bool]>,
) -> Pass2Collection {
    let policy = HoistPolicy {
        allow_bigint,
        bstr_strings,
    };
    let collect_chunks = par_chunks(lowered.len());
    let collector_partials: Vec<Pass2Chunk<'a>> = crate::par::map(&collect_chunks, |range| {
        let mut entries: Vec<(FastHoistKey, Pass2Expr<'a>, ConstUsage)> = Vec::new();
        let mut index: LookupMap<FastHoistKey, Vec<usize>> = LookupMap::new();
        let mut unreachable_throws = 0usize;
        let mut collector = HoistCollector {
            policy,
            in_loop: false,
            entries: Vec::new(),
            index: LookupMap::new(),
            unreachable_throws: 0,
            item: CollectorItemState::default(),
        };
        let mut item_hits = Vec::new();
        for idx in range.clone() {
            if let Some(lowered_item) = lowered[idx].entry().item() {
                let reused_scan: Option<&'a HoistAstScan> = lowered_item
                    .cached_scan()
                    .or_else(|| {
                        if pass2_invalidated.is_some_and(|flags| flags[idx]) {
                            return None;
                        }
                        initial_asts
                            .and_then(|asts| asts.get(idx))
                            .and_then(|slot| slot.as_deref())
                            .and_then(|c| c.hoist_scan.as_ref())
                    })
                    .filter(|c| c.pass2_policy == policy);
                if let Some(cached) = reused_scan {
                    for (fast_key, expr, canon_key, usage) in &cached.pass2_entries {
                        let bucket = index.entry(*fast_key).or_default();
                        let mut found = false;
                        for &slot in bucket.iter() {
                            if entries[slot].1.as_expr() == expr {
                                entries[slot].2.count += usage.count;
                                entries[slot].2.in_loop |= usage.in_loop;
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            let slot = entries.len();
                            entries.push((*fast_key, Pass2Expr::Cached(expr, canon_key), *usage));
                            bucket.push(slot);
                        }
                    }
                    unreachable_throws += cached.pass2_unreachable_throws;
                    if cached.pass2_unreachable_throws > 0 || !cached.pass2_keys.is_empty() {
                        item_hits.push(Pass2ItemHit {
                            idx,
                            has_unreachable: cached.pass2_unreachable_throws > 0,
                            has_u8_lut: cached.pass2_has_u8_lut,
                            has_scalar_arr_bstr: cached.pass2_has_scalar_arr_bstr,
                            keys: cached.pass2_keys.clone(),
                        });
                    }
                } else {
                    collector.reset_item(lowered_item.decl);
                    collector.visit_stmt(lowered_item.decl);
                    if let Some(hit) = collector.take_item_hit(idx) {
                        item_hits.push(hit);
                    }
                }
            }
        }
        unreachable_throws += collector.unreachable_throws;
        for (fast_key, expr, usage) in collector.entries {
            let bucket = index.entry(fast_key).or_default();
            let mut found = false;
            for &slot in bucket.iter() {
                if entries[slot].1.as_expr() == &expr {
                    entries[slot].2.count += usage.count;
                    entries[slot].2.in_loop |= usage.in_loop;
                    found = true;
                    break;
                }
            }
            if !found {
                let slot = entries.len();
                entries.push((fast_key, Pass2Expr::Owned(expr), usage));
                bucket.push(slot);
            }
        }
        Pass2Chunk {
            entries,
            unreachable_throws,
            item_hits,
        }
    });

    let mut merged: Vec<(FastHoistKey, Pass2Expr<'a>, ConstUsage)> = Vec::new();
    let mut index: LookupMap<FastHoistKey, Vec<usize>> = LookupMap::new();
    let mut unreachable_throws = 0usize;
    let mut item_hits = Vec::new();
    for part in collector_partials {
        unreachable_throws += part.unreachable_throws;
        for (fast_key, expr_ref, usage) in part.entries {
            let bucket = index.entry(fast_key).or_default();
            let mut matched_slot = None;
            for &slot in bucket.iter() {
                if merged[slot].1.as_expr() == expr_ref.as_expr() {
                    matched_slot = Some(slot);
                    break;
                }
            }
            if let Some(slot) = matched_slot {
                // Prefer `Cached` over `Owned` so we retain the precomputed `HoistKey`.
                if matches!(merged[slot].1, Pass2Expr::Owned(_))
                    && matches!(expr_ref, Pass2Expr::Cached(_, _))
                {
                    merged[slot].1 = expr_ref;
                }
                merged[slot].2.count += usage.count;
                merged[slot].2.in_loop |= usage.in_loop;
            } else {
                let slot = merged.len();
                merged.push((fast_key, expr_ref, usage));
                bucket.push(slot);
            }
        }
        item_hits.extend(part.item_hits);
    }

    let qualifying: Vec<(FastHoistKey, Pass2Expr<'a>, ConstUsage)> = merged
        .into_iter()
        .filter(|(fk, expr_ref, usage)| fast_tag_qualifies(fk.tag, expr_ref.as_expr(), *usage))
        .collect();
    let rendered: Vec<(HoistKey, FastHoistKey, Expr, ConstUsage)> =
        if qualifying.len() >= 32 && crate::par::num_threads() > 1 {
            crate::par::map_owned(qualifying, |(fk, expr_ref, usage)| match expr_ref {
                Pass2Expr::Cached(e, hk) => (hk.clone(), fk, e.clone(), usage),
                Pass2Expr::Owned(e) => {
                    let canonical = to_canonical_hoist_key(fk.tag, &e);
                    (canonical, fk, e, usage)
                }
            })
        } else {
            qualifying
                .into_iter()
                .map(|(fk, expr_ref, usage)| match expr_ref {
                    Pass2Expr::Cached(e, hk) => (hk.clone(), fk, e.clone(), usage),
                    Pass2Expr::Owned(e) => {
                        let canonical = to_canonical_hoist_key(fk.tag, &e);
                        (canonical, fk, e, usage)
                    }
                })
                .collect()
        };

    let mut counts: BTreeMap<HoistKey, (FastHoistKey, Expr, ConstUsage)> = BTreeMap::new();
    for (canonical, fk, expr, usage) in rendered {
        let entry = counts
            .entry(canonical)
            .or_insert_with(|| (fk, expr, ConstUsage::default()));
        entry.2.count += usage.count;
        entry.2.in_loop |= usage.in_loop;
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
    counts: &'a BTreeMap<HoistKey, (FastHoistKey, Expr, ConstUsage)>,
    table_dedup: &BTreeMap<HoistKey, JsName>,
    bstr_strings: bool,
    opts: &Opts,
    norm_cache: &mut HashMap<(Option<&'a str>, &'a str), (Expr, String)>,
) -> BTreeMap<String, (Expr, usize)> {
    let mut seen_norm_locs: BTreeSet<String> = BTreeSet::new();
    let mut loc_file_counts: BTreeMap<String, (Expr, usize)> = BTreeMap::new();
    for (key, (_, expr, _)) in counts {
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

#[derive(Clone, Copy, Eq, PartialEq)]
enum BstrConstPresence {
    None,
    HoistedOnly,
    IncludesSeeded,
}

impl BstrConstPresence {
    fn from_flags(has_any: bool, has_seeded: bool) -> Self {
        if has_seeded {
            Self::IncludesSeeded
        } else if has_any {
            Self::HoistedOnly
        } else {
            Self::None
        }
    }

    const fn has_any(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn has_seeded(self) -> bool {
        matches!(self, Self::IncludesSeeded)
    }
}

struct Pass2RewriteCfg<'a> {
    allow_bigint: bool,
    bstr_strings: bool,
    const_map: &'a LookupMap<FastHoistKey, Vec<(Expr, JsName)>>,
    seeded_targets: BTreeSet<String>,
    bstr_consts: BstrConstPresence,
    empty_slice_mode: EmptySliceHoistMode,
    unreachable_fn: Option<&'a JsName>,
}

struct Pass2RewritePayload {
    allow_u8_lut: bool,
    precomputed_shadowed: Option<BTreeSet<String>>,
    cache_key: Option<Hash128>,
    miss_slot: usize,
}

#[expect(
    clippy::too_many_lines,
    reason = "Pass 2 AST rewriter with per-row narrow-keyed hoist_rewrites CoW cache"
)]
fn rewrite_pass2_items<R: HoistRow>(
    lowered: &mut [R],
    item_hits: Vec<Pass2ItemHit>,
    cfg: &Pass2RewriteCfg<'_>,
    binding_hints: Option<&BindingScanHints<'_>>,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) {
    use super::compile::phase_c_cache::{CachedHoistRewrite, CachedRetainedAst};

    if cfg.const_map.is_empty() && cfg.unreachable_fn.is_none() {
        return;
    }

    struct CandidateTask {
        idx: usize,
        allow_u8_lut: bool,
        precomputed_shadowed: Option<BTreeSet<String>>,
        cache_key: Option<Hash128>,
    }

    let mut candidates: Vec<CandidateTask> = Vec::new();
    for hit in item_hits {
        let entry = lowered[hit.idx].entry();
        let item_name = entry.name().as_str();
        let mut needs_rewrite = hit.has_unreachable && cfg.unreachable_fn.is_some();
        let mut needs_shadowed = false;
        let mut has_unhoisted_scalar_arr = false;
        let mut has_self_target = false;
        let mut has_pure_factory = false;
        for key in &hit.keys {
            if key.tag == FastHoistTag::PureFactory {
                has_pure_factory = true;
            }
            if let Some(bucket) = cfg.const_map.get(key) {
                let mut any_non_self = false;
                for (_, target) in bucket {
                    if target.as_str() == item_name {
                        has_self_target = true;
                    } else {
                        any_non_self = true;
                        if !target.as_str().starts_with("$hc_") {
                            needs_shadowed = true;
                        }
                    }
                }
                if any_non_self {
                    needs_rewrite = true;
                }
            } else if key.tag == FastHoistTag::ScalarArr {
                has_unhoisted_scalar_arr = true;
            }
        }
        if hit.has_scalar_arr_bstr && has_unhoisted_scalar_arr && cfg.bstr_consts.has_any() {
            needs_rewrite = true;
            if cfg.bstr_consts.has_seeded() {
                needs_shadowed = true;
            }
        }
        if has_self_target && hit.has_scalar_arr_bstr && cfg.bstr_consts.has_any() {
            needs_rewrite = true;
            if cfg.bstr_consts.has_seeded() {
                needs_shadowed = true;
            }
        }
        if has_self_target && has_pure_factory && !cfg.const_map.is_empty() {
            needs_rewrite = true;
            if !cfg.seeded_targets.is_empty() {
                needs_shadowed = true;
            }
        }
        if needs_rewrite {
            let precomputed_shadowed = if !needs_shadowed {
                Some(BTreeSet::new())
            } else if let Some(scan) = entry
                .item()
                .and_then(HoistItemRef::cached_scan)
                .map(BoundScanRef::from_cached)
                .or_else(|| binding_hints.and_then(|h| h.bound_scan_for(hit.idx)))
            {
                let mut shadowed = BTreeSet::new();
                for target in &cfg.seeded_targets {
                    if scan.bound_first_bytes.may_contain(target)
                        && scan
                            .bound_idents
                            .binary_search_by(|b| b.as_str().cmp(target.as_str()))
                            .is_ok()
                    {
                        shadowed.insert(target.clone());
                    }
                }
                Some(shadowed)
            } else {
                None
            };
            // Fail closed on `has_scalar_arr_bstr` and `has_pure_factory`:
            // - nested `Bstr` inside an unhoisted/self-targeted `ScalarArr`, or
            // - nested `Bstr`/`Loc` inside a shadowed/self-targeted `PureFactory`
            // can match `const_map` entries not listed in `hit.keys`.
            let cache_key =
                if phase_c_cache.is_some() && !hit.has_scalar_arr_bstr && !has_pure_factory {
                    entry.item().and_then(|item| {
                        let pre_hash = item.cached_stmt_hash()?;
                        let shadowed = precomputed_shadowed.as_ref()?;
                        let mut h = Hasher128::new();
                        h.write(b"mires.hoist.pass2_rewrite.v1\0");
                        h.write(&(item_name.len() as u64).to_le_bytes());
                        h.write(item_name.as_bytes());
                        h.write(&pre_hash.to_bytes());
                        h.write(&[
                            u8::from(cfg.allow_bigint),
                            u8::from(cfg.bstr_strings),
                            u8::from(hit.has_u8_lut),
                            u8::from(hit.has_unreachable),
                        ]);
                        if hit.has_unreachable {
                            match cfg.unreachable_fn {
                                Some(ur) => {
                                    h.write(&[1]);
                                    h.write(&(ur.as_str().len() as u64).to_le_bytes());
                                    h.write(ur.as_str().as_bytes());
                                }
                                None => h.write(&[0]),
                            }
                        }
                        h.write(&(shadowed.len() as u64).to_le_bytes());
                        for s in shadowed {
                            h.write(&(s.len() as u64).to_le_bytes());
                            h.write(s.as_bytes());
                        }
                        h.write(&(item.refs.len() as u64).to_le_bytes());
                        for r in item.refs {
                            h.write(&(r.as_str().len() as u64).to_le_bytes());
                            h.write(r.as_str().as_bytes());
                        }
                        h.write(&(hit.keys.len() as u64).to_le_bytes());
                        for k in &hit.keys {
                            h.write(&[k.tag as u8]);
                            h.write(&k.hash.to_bytes());
                            match cfg.const_map.get(k) {
                                Some(bucket) => {
                                    h.write(&(bucket.len() as u64).to_le_bytes());
                                    for (expr, target) in bucket {
                                        super::compile::fn_cache::hash_expr_canonical(expr, &mut h);
                                        h.write(&(target.as_str().len() as u64).to_le_bytes());
                                        h.write(target.as_str().as_bytes());
                                    }
                                }
                                None => h.write(&0u64.to_le_bytes()),
                            }
                        }
                        Some(h.finish())
                    })
                } else {
                    None
                };
            candidates.push(CandidateTask {
                idx: hit.idx,
                allow_u8_lut: hit.has_u8_lut,
                precomputed_shadowed,
                cache_key,
            });
        }
    }

    if candidates.is_empty() {
        return;
    }

    let mut cached_hits: Vec<Option<Arc<CachedHoistRewrite>>> = if let Some(cache) = phase_c_cache {
        let present: Vec<Hash128> = candidates.iter().filter_map(|c| c.cache_key).collect();
        let mut iter = cache.get_hoist_rewrites_batch(&present).into_iter();
        candidates
            .iter()
            .map(|c| c.cache_key.and_then(|_| iter.next().flatten()))
            .collect()
    } else {
        vec![None; candidates.len()]
    };

    let mut rewrite_tasks: Vec<(usize, Pass2RewritePayload)> = Vec::new();
    for (pos, cand) in candidates.into_iter().enumerate() {
        if let Some(hit) = cached_hits[pos].take() {
            if let Some(ref hit_refs) = hit.refs {
                if let Some((_, mut lowered_item)) = lowered[cand.idx].entry_mut() {
                    lowered_item
                        .decl
                        .replace_with_cached_arc(Arc::clone(&hit.ast), true);
                    *lowered_item.refs = (**hit_refs).clone();
                    continue;
                }
            }
        }
        let miss_slot = rewrite_tasks.len();
        rewrite_tasks.push((
            cand.idx,
            Pass2RewritePayload {
                allow_u8_lut: cand.allow_u8_lut,
                precomputed_shadowed: cand.precomputed_shadowed,
                cache_key: cand.cache_key,
                miss_slot,
            },
        ));
    }

    if rewrite_tasks.is_empty() {
        return;
    }

    type PendingHoistInsert = std::sync::Mutex<Option<(Hash128, Arc<CachedHoistRewrite>)>>;
    let pending_inserts: Vec<PendingHoistInsert> = (0..rewrite_tasks.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();

    par_for_each_indexed_mut(
        lowered,
        rewrite_tasks,
        |item_name, mut lowered_item, payload| {
            let Pass2RewritePayload {
                allow_u8_lut,
                precomputed_shadowed,
                cache_key,
                miss_slot,
            } = payload;
            let shadowed = precomputed_shadowed.unwrap_or_else(|| {
                collect_bound_idents_in_set(lowered_item.decl.as_stmt(), &cfg.seeded_targets)
            });
            let mut removed_any_ident = false;
            let mut added_idents: Vec<JsName> = Vec::new();
            let changed = lowered_item.decl.edit_if_changed(|decl| {
                let mut rewriter = HoistRewriter {
                    policy: HoistPolicy {
                        allow_bigint: cfg.allow_bigint,
                        bstr_strings: cfg.bstr_strings,
                    },
                    allow_u8_lut,
                    in_fn_body: false,
                    empty_slice_mode: cfg.empty_slice_mode,
                    mutated_slice_locals: None,
                    current_item: item_name.as_str(),
                    shadowed,
                    const_map: cfg.const_map,
                    unreachable_fn: cfg.unreachable_fn,
                    changed: false,
                    removed_any_ident: false,
                    added_idents: Vec::new(),
                };
                rewriter.rewrite_stmt(decl);
                removed_any_ident = rewriter.removed_any_ident;
                added_idents = rewriter.added_idents;
                rewriter.changed
            });
            if changed {
                if removed_any_ident {
                    *lowered_item.refs =
                        super::compile::refs_of(lowered_item.decl.as_stmt(), item_name);
                } else {
                    lowered_item.refs.extend(added_idents);
                }
                if let (Some(key), Some(stmt_arc)) =
                    (cache_key, lowered_item.decl.as_stmt_arc().cloned())
                {
                    let ast = Arc::new(CachedRetainedAst::build(
                        stmt_arc,
                        cfg.allow_bigint,
                        cfg.bstr_strings,
                        false,
                    ));
                    lowered_item.decl.attach_cached_ast(Arc::clone(&ast));
                    *pending_inserts[miss_slot]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((
                        key,
                        Arc::new(CachedHoistRewrite {
                            ast,
                            refs: Some(Arc::new(lowered_item.refs.clone())),
                        }),
                    ));
                }
            }
        },
    );

    if let Some(cache) = phase_c_cache {
        let to_cache: Vec<(Hash128, Arc<CachedHoistRewrite>)> = pending_inserts
            .into_iter()
            .filter_map(|m| {
                m.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            })
            .collect();
        if !to_cache.is_empty() {
            cache.insert_hoist_rewrites_batch(to_cache);
        }
    }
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
#[expect(
    clippy::too_many_arguments,
    reason = "sparse hoist_consts entry point threading optional PhaseCAnalysesMemCache"
)]
pub(crate) fn run_sparse_cached<C: Send + Sync>(
    table: &mut BTreeMap<JsName, LinkItem>,
    entries: &mut [super::compile::PhaseCRow<C>],
    skipped: &HoistSkippedSummary,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> bool {
    run_inner(
        table,
        entries,
        defined,
        live,
        opts,
        fat_str,
        Some(skipped),
        phase_c_cache,
    )
}

pub(crate) fn run_sparse<C: Send + Sync>(
    table: &mut BTreeMap<JsName, LinkItem>,
    entries: &mut [super::compile::PhaseCRow<C>],
    skipped: &HoistSkippedSummary,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> bool {
    run_sparse_cached(table, entries, skipped, defined, live, opts, fat_str, None)
}

/// Hoists read-only scalar lookup tables, nested constant tables, `Location` objects, inline
/// LUTs/arrays, and outlines repeated `entered unreachable code` throws into a shared helper.
///
/// Only runs when `opts.is_optimized()`. Returns `true` if any synthesized module item was
/// inserted into `table` (signaling downstream reachability recomputation).
#[cfg(test)]
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    lowered: &mut [LoweredRow],
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> bool {
    run_inner(table, lowered, defined, live, opts, fat_str, None, None)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "whole-program Stage 6 hoisting pipeline coordinating Passes 0..5"
)]
fn run_inner<R: HoistRow>(
    table: &mut BTreeMap<JsName, LinkItem>,
    lowered: &mut [R],
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
    skipped: Option<&HoistSkippedSummary>,
    phase_c_cache: Option<&PhaseCAnalysesMemCache>,
) -> bool {
    if !opts.is_optimized() {
        return false;
    }

    // Snapshot initial cached AST scans before Pass 0 so downstream read-only passes can reuse
    // `bound_idents`, `mutated_root_idents`, and `has_potential_table_locals` even after
    // `encode_internal_tags` or `rewrite_pass2_items` clears `Decl::cached`.
    let initial_asts: Vec<Option<Arc<super::compile::phase_c_cache::CachedRetainedAst>>> =
        lowered.iter().map(HoistRow::cached_ast_arc).collect();
    let mut bigint_mutated = vec![false; lowered.len()];
    let mut bindings_changed = vec![false; lowered.len()];
    let mut pass2_invalidated = vec![false; lowered.len()];

    // Whole-program `BigInt` object property `(lo, hi)` splitting and internal enum `TAG` integer
    // encoding run before Pass 1 and Pass 2 so hoisted nested tables receive split `(lo, hi)`
    // properties and integer `TAG`s in lockstep with their readers, and eliminated `BigInt`
    // constants are never hoisted as ES2018 `BigInt("...")` bindings.
    let exclusions = crate::profile::time("hoist.exclusions", || {
        let mut exclusions = collect_program_exclusions_cached(table, lowered, live, phase_c_cache);
        if let Some(skipped) = skipped {
            exclusions
                .boundary_fields
                .extend(skipped.bigint_excluded.iter().cloned());
            exclusions
                .boundary_variants
                .extend(skipped.tag_bad_strings.iter().cloned());
        }
        exclusions
    });
    let allow_bigint = opts.ecma_target().supports_bigint_literals();
    crate::profile::time("hoist.bigint_props", || {
        for idx in split_bigint_props_cached(table, live, lowered, &exclusions, opts, phase_c_cache)
        {
            bigint_mutated[idx] = true;
            bindings_changed[idx] = true;
            pass2_invalidated[idx] = true;
        }
    });
    crate::profile::time("hoist.tag_encode", || {
        for idx in encode_internal_tags(lowered, &exclusions, allow_bigint, phase_c_cache) {
            // `TagRewriter` only replaces `"TAG"` `Expr::Str` literals with `Expr::Num` tag IDs; it
            // can never create new Pass 2 matches, and can only modify an existing Pass 2 entry if
            // the row already contained a `PureFactory` (which can wrap `{ TAG: "..." }`) or a
            // hoistable `Bstr` string literal.
            let tag_may_affect_pass2 = initial_asts[idx]
                .as_deref()
                .and_then(|c| c.hoist_scan.as_ref())
                .is_none_or(|scan| {
                    scan.pass2_keys
                        .iter()
                        .any(|k| matches!(k.tag, FastHoistTag::PureFactory | FastHoistTag::Bstr))
                });
            if tag_may_affect_pass2 {
                pass2_invalidated[idx] = true;
            }
        }
    });

    let mut counter = 0usize;
    let mut fn_counter = 0usize;
    let mut synthesized: Vec<LinkItem> = Vec::new();
    let mut table_dedup: BTreeMap<HoistKey, JsName> = BTreeMap::new();
    let mut used_rt_helper = false;
    let bstr_strings = !fat_str;
    let (mut const_items, mutated_idents, fallback_scans) =
        crate::profile::time("hoist.const_mut", || {
            let const_items = collect_immutable_const_items(table, defined, live, opts, fat_str);
            let (mut mutated_idents, fallback_scans) = collect_mutated_and_fallback_scans(
                lowered,
                Some(&initial_asts),
                Some(&bigint_mutated),
            );
            if let Some(skipped) = skipped {
                mutated_idents.extend(skipped.mutated_idents.iter().cloned());
            }
            (const_items, mutated_idents, fallback_scans)
        });
    // `fallback_scans` now holds fresh post-Pass-0 binding/raw-token scans for every row that
    // lacked a cached scan or was mutated by `split_bigint_props`, so `bindings_changed` resets
    // cleanly until `hoist_local_tables` mutates local bindings.
    bindings_changed.fill(false);

    // Deduplicate identical pure immutable `ItemKind::Const` items (`$cr$h*`, `$ms$h*`, `$msb$h*`,
    // `$fs$h*`) against each other, pool small immutable slice-backing arrays into shared `$sp_b` /
    // `$sp_i` buffers before Pass 1 so nested hoisted tables reference the shared pool directly,
    // and then seed `table_dedup` + lazy `SeededConstIndex` from all surviving pure const items.
    let (mut added_any, mut surviving_consts, pool_outcome) =
        crate::profile::time("hoist.dedup_pool", || {
            let binding_hints = BindingScanHints {
                initial_asts: &initial_asts,
                fallback_scans: &fallback_scans,
                bindings_changed: &bindings_changed,
            };
            let mut prog = HoistProgramState {
                table,
                defined,
                live,
                const_items: &mut const_items,
                exclusions: &exclusions,
                mutated_idents: &mutated_idents,
            };
            let (deduped_any, surviving) = deduplicate_const_items(
                lowered,
                &mut prog,
                allow_bigint,
                Some(&binding_hints),
                &mut pass2_invalidated,
            );
            let pool_outcome =
                pool_small_slice_consts(lowered, &mut prog, opts, skipped, Some(&binding_hints));
            (deduped_any, surviving, pool_outcome)
        });
    if !pool_outcome.mutated_rows.is_empty() {
        for &idx in &pool_outcome.mutated_rows {
            pass2_invalidated[idx] = true;
        }
        for c in &mut surviving_consts {
            if pool_outcome.mutated_rows.contains(&c.idx) {
                c.rhs_hash = None;
                c.rhs_str = None;
            }
        }
    }
    added_any |= pool_outcome.added_any;
    used_rt_helper |= pool_outcome.used_rt_helper;
    let mut seeded_consts = crate::profile::time("hoist.local_tables", || {
        let mut seeded_consts = seed_table_dedup(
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
                seeded_consts: &mut seeded_consts,
                used_rt_helper: &mut used_rt_helper,
            },
            Some(&initial_asts),
            Some(&bigint_mutated),
            Some(&mut bindings_changed),
            Some(&mut pass2_invalidated),
        );
        seeded_consts
    });

    // Pass 2: Expression constants (`Location` objects, inline `[...][i]`, inline `new Uint8Array([...])[i]`
    // LUTs, capture-free `() => <const>`) and shared unreachable-abort outlining. ES2018 BigInt
    // constants are hoisted afterwards by `lower::bigint::hoist` with load-safe `$BI_ok` / `$BI_no()` guards.
    let pass2 = crate::profile::time("hoist.pass2_collect", || {
        collect_pass2_counts(
            lowered,
            allow_bigint,
            bstr_strings,
            Some(&initial_asts),
            Some(&pass2_invalidated),
        )
    });
    let counts = pass2.counts;
    let unreachable_throws = pass2.unreachable_throws;

    let (
        const_map,
        seeded_targets,
        has_any_bstr_const,
        has_seeded_bstr_const,
        empty_slice_mode,
        unreachable_fn,
    ) = crate::profile::time("hoist.pass2_synth", || {
        let mut const_map: LookupMap<FastHoistKey, Vec<(Expr, JsName)>> = LookupMap::new();
        let mut seeded_targets: BTreeSet<String> = BTreeSet::new();
        let mut has_any_bstr_const = false;
        let mut has_seeded_bstr_const = false;
        let mut empty_slice_mode = EmptySliceHoistMode::None;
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

        for (key, (fast_key, expr, usage)) in &counts {
            if !key.qualifies(expr, *usage) {
                continue;
            }
            let hc_name = if matches!(key, HoistKey::Loc(_)) {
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
                if let Some(existing) = table_dedup.get(&dedup_key) {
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
                }
            } else {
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
                    .then(|| (init_expr != *expr).then(|| key.clone()))
                    .flatten();
                let existing = match &dedup_key {
                    HoistKey::PureFactory(_) => seeded_consts.resolve(
                        LazySeedKind::PureFactory,
                        &init_expr,
                        &dedup_key,
                        lowered,
                        &mut table_dedup,
                    ),
                    HoistKey::ScalarArr(_) => seeded_consts
                        .resolve(
                            LazySeedKind::ScalarArr,
                            &init_expr,
                            &dedup_key,
                            lowered,
                            &mut table_dedup,
                        )
                        .or_else(|| {
                            raw_dedup_key.as_ref().and_then(|rk| {
                                seeded_consts.resolve(
                                    LazySeedKind::ScalarArr,
                                    expr,
                                    rk,
                                    lowered,
                                    &mut table_dedup,
                                )
                            })
                        }),
                    _ => table_dedup.get(&dedup_key).cloned(),
                };
                if let Some(existing) = existing {
                    existing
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
                }
            };
            let is_seeded = !hc_name.as_str().starts_with("$hc_");
            if is_seeded {
                seeded_targets.insert(hc_name.as_str().to_owned());
            }
            if bstr_strings && matches!(key, HoistKey::Bstr(_)) {
                has_any_bstr_const = true;
                if is_seeded {
                    has_seeded_bstr_const = true;
                }
            }
            if fast_key.tag == FastHoistTag::EmptySlice {
                empty_slice_mode = EmptySliceHoistMode::TrackMutatedLocals;
            }
            const_map
                .entry(*fast_key)
                .or_default()
                .push((expr.clone(), hc_name));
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
        (
            const_map,
            seeded_targets,
            has_any_bstr_const,
            has_seeded_bstr_const,
            empty_slice_mode,
            unreachable_fn,
        )
    });

    let binding_hints = BindingScanHints {
        initial_asts: &initial_asts,
        fallback_scans: &fallback_scans,
        bindings_changed: &bindings_changed,
    };
    crate::profile::time("hoist.pass2_rewrite", || {
        rewrite_pass2_items(
            lowered,
            pass2.item_hits,
            &Pass2RewriteCfg {
                allow_bigint,
                bstr_strings,
                const_map: &const_map,
                seeded_targets,
                bstr_consts: BstrConstPresence::from_flags(
                    has_any_bstr_const,
                    has_seeded_bstr_const,
                ),
                empty_slice_mode,
                unreachable_fn: unreachable_fn.as_ref(),
            },
            Some(&binding_hints),
            phase_c_cache,
        );
    });

    // Install synthesized items before Pass 3 so `upgrade_readonly_static_int_arrays` sees any
    // module-level backing arrays referenced by hoisted `$hc_*` tables (e.g. `$ms$h*` inside
    // `{ $b: $ms$h..., $o: 0, $l: 5 }`) and does not re-wrap them into mismatched TypedArrays.
    for item in synthesized {
        table.insert(item.name.clone(), item);
    }

    crate::profile::time("hoist.pass3_4_5", || {
        // Pass 3: Upgrade internal read-only top-level integer static array items (`CRCT`, `DEO`, etc.)
        // to `const NAME = new <TypedArray>([...])`, and fold constant-indexed reads of read-only
        // `BigInt` lookup tables (e.g. SHA-512 `K64`) directly into signed-`Int32` `(lo, hi)` literals.
        crate::profile::time("hoist.pass3.upgrade_int", || {
            upgrade_readonly_static_int_arrays(
                table,
                lowered,
                live,
                &exclusions,
                skipped,
                Some(&binding_hints),
            );
        });
        crate::profile::time("hoist.pass3.bigint_tables", || {
            fold_readonly_bigint_tables(
                table,
                lowered,
                live,
                &exclusions,
                skipped,
                Some(&binding_hints),
            );
        });

        // Pass 4: Compact immutable constant tables (`hex_u8`, `hex_u8_tuples`, `hex_u64`,
        // `av46_pairs`) across lowered `const` / immutable `static` initializers and large unpooled
        // proven-`u8` slice backing arrays.
        // Pass 5: Fold redundant `ArrayBuffer.isView` / constructor / length guards over immutable
        // exact-length top-level `TypedArray` tables (e.g. static `Uint8Array` LUTs) and their local
        // aliases, refreshing item refs so dead `__rt.array_ref` fallbacks can tree-shake away.
        if crate::opt::pass_config::PassConfig::from_opts(opts).compact_const_tables() {
            let prog = HoistProgramState {
                table,
                defined,
                live,
                const_items: &mut const_items,
                exclusions: &exclusions,
                mutated_idents: &mutated_idents,
            };
            used_rt_helper |= crate::profile::time("hoist.pass4.compact", || {
                compact_const_tables(lowered, &prog, opts, skipped, Some(&binding_hints))
            });
            crate::profile::time("hoist.pass5.ta_guards", || {
                fold_known_typed_array_guards(lowered, &prog, Some(&binding_hints));
            });
        }
    });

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
    let discovered_chunks =
        discover_fn_tables(lowered, &empty_const_items, allow_bigint, None, None);
    let mut table_rewrites: Vec<(usize, FnTableRewrite)> = Vec::new();
    for chunk in discovered_chunks {
        for fn_tables in chunk {
            let mut hoisted_set: BTreeSet<String> = BTreeSet::new();
            let mut replacements: Vec<(String, JsName)> = Vec::new();
            for LocalTableCandidate {
                local,
                key,
                raw_key,
                arr_expr,
            } in fn_tables.candidates
            {
                let existing = table_dedup
                    .get(&key)
                    .or_else(|| raw_key.as_ref().and_then(|(rk, _)| table_dedup.get(rk)))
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
    let pass2 = collect_pass2_counts(lowered, allow_bigint, bstr_strings, None, None);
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

    let mut const_map: LookupMap<FastHoistKey, Vec<(Expr, JsName)>> = LookupMap::new();
    let mut seeded_targets: BTreeSet<String> = BTreeSet::new();
    let mut has_any_bstr_const = false;
    let mut has_seeded_bstr_const = false;
    let mut empty_slice_mode = EmptySliceHoistMode::None;
    for (key, (fast_key, expr, usage)) in &counts {
        if !key.qualifies(expr, *usage) {
            continue;
        }
        let hc_name = if matches!(key, HoistKey::Loc(_)) {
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
            if let Some(existing) = table_dedup.get(&dedup_key) {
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
            }
        } else {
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
                .then(|| (init_expr != *expr).then(|| key.clone()))
                .flatten();
            let existing = table_dedup
                .get(&dedup_key)
                .or_else(|| raw_dedup_key.as_ref().and_then(|rk| table_dedup.get(rk)));
            if let Some(existing) = existing {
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
            }
        };
        let is_seeded = !hc_name.as_str().starts_with("$hc_");
        if is_seeded {
            seeded_targets.insert(hc_name.as_str().to_owned());
        }
        if bstr_strings && matches!(key, HoistKey::Bstr(_)) {
            has_any_bstr_const = true;
            if is_seeded {
                has_seeded_bstr_const = true;
            }
        }
        if fast_key.tag == FastHoistTag::EmptySlice {
            empty_slice_mode = EmptySliceHoistMode::TrackMutatedLocals;
        }
        const_map
            .entry(*fast_key)
            .or_default()
            .push((expr.clone(), hc_name));
    }

    let unreachable_fn = (unreachable_throws >= 2).then(|| pool.synth_unreachable_fn(opts));

    rewrite_pass2_items(
        lowered,
        pass2.item_hits,
        &Pass2RewriteCfg {
            allow_bigint,
            bstr_strings,
            const_map: &const_map,
            seeded_targets,
            bstr_consts: BstrConstPresence::from_flags(has_any_bstr_const, has_seeded_bstr_const),
            empty_slice_mode,
            unreachable_fn: unreachable_fn.as_ref(),
        },
        None,
        None,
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

    #[test]
    fn pass2_rewrite_cache_bypasses_shadowed_pure_factory_with_shifting_nested_bstr() {
        use super::super::compile::phase_c_cache::{CachedRetainedAst, PhaseCAnalysesMemCache};
        use super::super::compile::{Decl, LoweredBody, LoweredRow as PhaseCLoweredRow, PhaseCRow};

        let opts = crate::opts::Opts::default().with_optimized();
        let allow_bigint = opts.ecma_target().supports_bigint_literals();
        let bstr_strings = true;
        let long_bstr = "β".repeat(crate::lower::js::constant::HOIST_STRING_BYTES + 4);
        let earlier_bstr = "α".repeat(crate::lower::js::constant::HOIST_STRING_BYTES + 4);

        let mk_cached_row = |name: &str, decl: Stmt| -> PhaseCRow<()> {
            let js_name = JsName::new(name.to_owned());
            let refs = super::super::compile::refs_of(&decl, &js_name);
            let ast = Arc::new(CachedRetainedAst::build(
                Arc::new(decl),
                allow_bigint,
                bstr_strings,
                true,
            ));
            PhaseCRow::Retained(Box::new(PhaseCLoweredRow {
                name: js_name,
                result: Ok(LoweredBody {
                    decl: Decl::from_cached_arc(ast, true),
                    refs,
                    zombies: Vec::new(),
                    loc: None,
                    names: Vec::new(),
                    dts: None,
                    js_alloc_origins: Vec::new(),
                    bigints: BTreeSet::new(),
                    hoisted_consts: BTreeMap::new(),
                }),
                stats: OptStats::default(),
                alloc: None,
            }))
        };

        let run_build = |include_earlier_bstr: bool,
                         cache: &PhaseCAnalysesMemCache|
         -> (String, JsName) {
            let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let mut defined: BTreeSet<JsName> = BTreeSet::new();
            let mut live: BTreeSet<JsName> = BTreeSet::new();
            let mut rows: Vec<PhaseCRow<()>> = Vec::new();

            // Surviving seeded PureFactory const (`$cr$h_pf = () => long_bstr`).
            let pf_name = "$cr$h_pf";
            let pf_expr = Expr::Arrow(
                Vec::new(),
                ArrowBody::Expr(Box::new(Expr::Str(long_bstr.clone()))),
            );
            let pf_decl = jsast::const_(pf_name, pf_expr.clone());
            let pf_refs =
                super::super::compile::refs_of(&pf_decl, &JsName::new(pf_name.to_owned()));
            table.insert(
                JsName::new(pf_name.to_owned()),
                mk_const_link(pf_name, pf_refs),
            );
            defined.insert(JsName::new(pf_name.to_owned()));
            live.insert(JsName::new(pf_name.to_owned()));
            rows.push(mk_cached_row(pf_name, pf_decl));

            // Function that shadows `$cr$h_pf` with a parameter and returns the same PureFactory
            // containing `long_bstr`. `HoistRewriter` skips the shadowed PureFactory and walks
            // into its body to rewrite `long_bstr` to the hoisted `$hc_*` identifier.
            let shadowed_fn_decl = jsast::function(
                "shadowed_user",
                vec![pf_name.to_owned()],
                vec![Stmt::Return(Some(pf_expr))],
            );
            defined.insert(JsName::new("shadowed_user".to_owned()));
            live.insert(JsName::new("shadowed_user".to_owned()));
            rows.push(mk_cached_row("shadowed_user", shadowed_fn_decl));

            // Two extra uses of `long_bstr` so `long_bstr` qualifies for hoisting.
            for idx in 0..2 {
                let n = format!("bstr_user_{idx}");
                defined.insert(JsName::new(n.clone()));
                live.insert(JsName::new(n.clone()));
                rows.push(mk_cached_row(
                    &n,
                    jsast::function(
                        &n,
                        Vec::new(),
                        vec![Stmt::Return(Some(Expr::Str(long_bstr.clone())))],
                    ),
                ));
            }

            if include_earlier_bstr {
                // Lexically earlier `Bstr` (`"α..."` < `"β..."`), shifting `long_bstr`'s `$hc_N`
                // ID from `$hc_0` to `$hc_1`.
                for idx in 0..2 {
                    let n = format!("earlier_user_{idx}");
                    defined.insert(JsName::new(n.clone()));
                    live.insert(JsName::new(n.clone()));
                    rows.push(mk_cached_row(
                        &n,
                        jsast::function(
                            &n,
                            Vec::new(),
                            vec![Stmt::Return(Some(Expr::Str(earlier_bstr.clone())))],
                        ),
                    ));
                }
            }

            let skipped = HoistSkippedSummary::default();
            run_sparse_cached(
                &mut table,
                &mut rows,
                &skipped,
                &mut defined,
                &mut live,
                &opts,
                false,
                Some(cache),
            );

            let bstr_hc = table
                .iter()
                .find_map(|(k, v)| {
                    (k.as_str().starts_with("$hc_") && v.js.contains(&long_bstr)).then(|| k.clone())
                })
                .expect("long_bstr must be hoisted to a $hc_* const");
            let shadowed_js = match &rows[1] {
                PhaseCRow::Retained(r) => r.result.as_ref().unwrap().decl.as_stmt().to_string(),
                _ => panic!("expected Retained row"),
            };
            (shadowed_js, bstr_hc)
        };

        let cache = PhaseCAnalysesMemCache::new();
        let (js1, hc1) = run_build(false, &cache);
        assert!(
            js1.contains(hc1.as_str()),
            "build 1 must rewrite nested Bstr inside shadowed PureFactory to `{hc1}`: {js1}"
        );

        let (js2, hc2) = run_build(true, &cache);
        assert_ne!(
            hc1, hc2,
            "adding lexically earlier Bstr must shift $hc_* ID"
        );
        assert!(
            js2.contains(hc2.as_str()) && !js2.contains(hc1.as_str()),
            "build 2 must NOT serve stale `{hc1}` from Pass 2 rewrite cache; expected `{hc2}`: {js2}"
        );
    }
}
