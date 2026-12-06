//! Aggregates that are built only to be taken apart again.
//!
//! A value in this model is a JavaScript object or array, so a Rust value that is copied, or
//! handed to an operation that reads it field by field, costs an allocation. Where the source of
//! such a copy is a literal the emitter *just* built, the aggregate never has to exist: the copy
//! of a fresh literal is that literal, and an operation that reads a fresh literal's elements in
//! order can read the element expressions instead.
//!
//! A local the emitter fills with a literal and then only ever reads one field of at a time is the
//! same story spread over a function: `split_locals` gives each field a local of its own, and the
//! object is never built.
//!
//! The rewrites are exact by construction rather than by analysis. A literal is a fresh value that
//! nothing else can hold, so copying it is unobservable; substituting an argument for a parameter
//! each of whose uses is one indexed read, visited in the order JavaScript evaluates them,
//! evaluates every element exactly once in the order the array literal would have; and one local
//! per field holds the same values under the same conditions as the object it replaces. On the JIR
//! path, a direct alias of a dominating SSA definition can read that stable compiler slot directly.
//!
//! The pass runs on the item's finished declaration, like [`crate::optimizer`], and only when
//! optimization is enabled.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_assign_target, walk_assign_target_mut, walk_expr, walk_expr_mut, walk_stmt,
    walk_stmt_mut, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut,
};
use rcgjs_object::opts::{EcmaTarget, OptimizerMode, StrRepr};

pub struct Analysis {
    pub decl: Stmt,
    pub changed: bool,
}

/// Runs the finished-AST rewrite for a JIR-lowered declaration with explicit speed-priority loop
/// allocation policy, reporting whether any iterative SROA round modified the AST.
///
/// JIR structuring can expose a product one layer at a time: splitting an iterator wrapper makes
/// its inner iterator a new local aggregate. The linker peels up to eight layers and forwards
/// compiler-local aliases whose source value is never replaced.
///
/// When `speed_priority` is `true` (`release-speed`), any round that strictly lowers `in_loop`
/// allocation count is accepted as long as compact size stays within `+512` bytes of the current
/// best, so eliminating one hot-loop allocation still wins even while other loop allocations
/// remain.
pub fn optimize_jir_for_speed_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    str_repr: StrRepr,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(decl, mode, target, str_repr, speed_priority, SroaMode::Full)
}

/// Fast single-round SROA variant for throwaway cost-pricing probes (`!final_lowering`): skips
/// expensive copy-component compact-size probes (`alias_compact_cost`) and runs at most one peel
/// round, while final emission still runs all 8 full rounds.
pub fn optimize_jir_for_probe_tracked(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    str_repr: StrRepr,
    speed_priority: bool,
) -> (Stmt, bool) {
    optimize_jir_with_mode(
        decl,
        mode,
        target,
        str_repr,
        speed_priority,
        SroaMode::Probe,
    )
}

/// Execution policy for iterative JIR-AST SROA rounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SroaMode {
    /// Final emission: peel up to 8 layers, price copy-component forwarding, and keep peeling
    /// past rejected intermediate rounds so deeper layers can still win.
    Full,
    /// Single-round cost-pricing probe: skip copy-component pricing, accept non-splitting
    /// simplifications directly, and stop on first rejection.
    Probe,
}

impl SroaMode {
    const fn max_rounds(self) -> usize {
        match self {
            Self::Full => 8,
            Self::Probe => 1,
        }
    }

    const fn allow_copy_components(self) -> bool {
        matches!(self, Self::Full)
    }

    const fn accept_without_split_directly(self) -> bool {
        matches!(self, Self::Probe)
    }

    const fn stop_on_reject(self) -> bool {
        matches!(self, Self::Probe)
    }
}

/// Lazy pre-round AST snapshot slot passed into the sub-passes of one SROA round.
///
/// Replaces `Option<&mut Option<Stmt>>`: avoids cloning the function declaration when no sub-pass
/// mutates it, and captures at most once before the first mutating sub-pass in a round.
enum SnapshotSink {
    /// An earlier best AST is already saved in [`BestState::SavedBest`]; no snapshot is needed.
    Skip,
    /// `rewritten` is currently the best AST; capture a clone before the first mutation.
    Pending,
    /// Pre-round AST already captured by an earlier sub-pass in this round.
    Captured(Stmt),
}

impl SnapshotSink {
    fn capture_fn(&mut self, name: &str, params: &[String], body: &[Stmt]) {
        if matches!(self, Self::Pending) {
            *self = Self::Captured(Stmt::FunctionDecl {
                name: name.to_owned(),
                params: params.to_vec(),
                body: body.to_vec(),
            });
        }
    }
}

/// Algebraic state of the best AST and cost baseline observed across iterative SROA rounds.
///
/// Makes uninitialized baselines, missing saved snapshots, and contradictory `best_is_rewritten`
/// flags unrepresentable.
enum BestState {
    /// No iterative round has mutated `rewritten` yet; costs have not been measured.
    Initial,
    /// `rewritten` itself is currently the best candidate.
    CurrentBest { start: SroaCost, best: SroaCost },
    /// An earlier snapshot `decl` remains strictly better than the speculative `rewritten`.
    SavedBest {
        start: SroaCost,
        best: SroaCost,
        decl: Stmt,
    },
}

impl BestState {
    fn snapshot_sink(&self) -> SnapshotSink {
        match self {
            Self::Initial | Self::CurrentBest { .. } => SnapshotSink::Pending,
            Self::SavedBest { .. } => SnapshotSink::Skip,
        }
    }

    fn finish(self, rewritten: Stmt) -> Stmt {
        match self {
            Self::Initial | Self::CurrentBest { .. } => rewritten,
            Self::SavedBest { decl, .. } => decl,
        }
    }
}

fn is_better_sroa_cost(
    next: SroaCost,
    cur_best: SroaCost,
    start: SroaCost,
    speed_priority: bool,
) -> bool {
    if speed_priority {
        (next.in_loop < cur_best.in_loop && next.compact <= cur_best.compact.saturating_add(512))
            || (next.in_loop <= cur_best.in_loop && next.compact < cur_best.compact)
    } else {
        next.compact < cur_best.compact
            || (next.in_loop == 0
                && start.in_loop > 0
                && next.compact <= start.compact.saturating_add(256)
                && cur_best.in_loop > 0)
    }
}

fn optimize_jir_with_mode(
    decl: Stmt,
    mode: OptimizerMode,
    target: EcmaTarget,
    str_repr: StrRepr,
    speed_priority: bool,
    sroa_mode: SroaMode,
) -> (Stmt, bool) {
    if mode == OptimizerMode::Off {
        return (decl, false);
    }

    let mut rewritten = rewrite_stmt(decl);
    let mut best = BestState::Initial;
    let mut any_accepted = false;
    for _ in 0..sroa_mode.max_rounds() {
        let mut snapshot = best.snapshot_sink();
        let pod_changed = scalarize_pod_init_slots_in_place(&mut rewritten, &mut snapshot);
        let alias_changed = forward_stable_aliases_in_place(
            &mut rewritten,
            target,
            str_repr,
            sroa_mode.allow_copy_components(),
            &mut snapshot,
        );
        let split_changed = split_locals_in_place(&mut rewritten, true, &mut snapshot);
        if !pod_changed && !alias_changed && !split_changed {
            break;
        }
        // In single-round probe mode without `split_locals`, `pod_init_slot` and direct alias
        // forwarding strictly simplify/shrink without risk of splitting bloat; skip two full JS
        // pretty-prints (`sroa_cost`) and accept directly.
        if sroa_mode.accept_without_split_directly() && !split_changed {
            any_accepted = true;
            break;
        }
        let (start_cost, cur_best_cost, saved_decl) = match (best, snapshot) {
            (BestState::Initial, SnapshotSink::Captured(prev)) => {
                let cost = sroa_cost(&prev, target, str_repr);
                (cost, cost, prev)
            }
            (BestState::CurrentBest { start, best }, SnapshotSink::Captured(prev)) => {
                (start, best, prev)
            }
            (BestState::SavedBest { start, best, decl }, _) => (start, best, decl),
            (state, _) => {
                best = state;
                break;
            }
        };
        let next_cost = sroa_cost(&rewritten, target, str_repr);
        if is_better_sroa_cost(next_cost, cur_best_cost, start_cost, speed_priority) {
            best = BestState::CurrentBest {
                start: start_cost,
                best: next_cost,
            };
            any_accepted = true;
        } else {
            best = BestState::SavedBest {
                start: start_cost,
                best: cur_best_cost,
                decl: saved_decl,
            };
            if sroa_mode.stop_on_reject() {
                break;
            }
        }
    }
    let mut result = best.finish(rewritten);
    sink_boxed_array_inits_in_place(&mut result);
    // Conservative: `rewrite_stmt` or `sink_boxed_array_inits_in_place` may have rewritten
    // fresh-literal copies even when no iterative round accepted; report `true` unless the pass
    // ran zero rounds of local splitting AND we only skip post-SROA cleanup when we know neither
    // `rewrite_stmt` nor rounds touched anything. Track `any_accepted` cleanly by returning `true`
    // only when `any_accepted` (note: `rewrite_stmt` only collapses fresh-literal copies/field
    // reads and never introduces new uninit slot/offset temporaries that `run_post_sroa_passes`
    // matches).
    (result, any_accepted)
}

/// Runs the finished-AST rewrite for a JIR-lowered declaration using default release printing
/// policy (`EcmaTarget::Es2018`, `StrRepr::Bytes`).
pub fn analyze_jir(decl: Stmt, mode: OptimizerMode) -> Analysis {
    let (decl, changed) =
        optimize_jir_for_speed_tracked(decl, mode, EcmaTarget::Es2018, StrRepr::Bytes, false);
    Analysis { decl, changed }
}

/// Compact size and hot allocation sites for one hypothetical split round.
///
/// The extended JIR splitter can exchange one object literal for several lane writes. Doing that
/// everywhere is a wire-size regression even though each local transformation scalarizes. The
/// normal decision therefore keeps the smallest compact round. Completing an allocation-free
/// loop may spend at most 256 local bytes; partial loop scalarization gets no such exception.
#[derive(Clone, Copy)]
struct SroaCost {
    compact: u64,
    in_loop: u64,
}

fn sroa_compact_len_owned(mut decl: Stmt, target: EcmaTarget, str_repr: StrRepr) -> u64 {
    crate::minify::shorten_locals_for_measurement(&mut decl);
    jsast::program_to_string_with_str_repr(
        std::slice::from_ref(&decl),
        jsast::Style::Compact,
        target,
        str_repr,
    )
    .len() as u64
}

fn sroa_compact_len_ref(decl: &Stmt, target: EcmaTarget, str_repr: StrRepr) -> u64 {
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let raw_len = jsast::program_to_string_with_str_repr(
            std::slice::from_ref(decl),
            jsast::Style::Compact,
            target,
            str_repr,
        )
        .len() as isize;
        return (raw_len + delta).max(0) as u64;
    }
    sroa_compact_len_owned(decl.clone(), target, str_repr)
}

fn sroa_cost(decl: &Stmt, target: EcmaTarget, str_repr: StrRepr) -> SroaCost {
    SroaCost {
        compact: sroa_compact_len_ref(decl, target, str_repr),
        in_loop: FreshAllocations::of(decl).in_loop,
    }
}

/// Allocation-site weight for a finished JavaScript declaration.
struct FreshAllocations {
    depth: u32,
    in_loop: u64,
}

impl FreshAllocations {
    fn of(stmt: &Stmt) -> FreshAllocations {
        let mut allocations = Self {
            depth: 0,
            in_loop: 0,
        };
        allocations.visit_stmt(stmt);
        allocations
    }

    fn record(&mut self) {
        self.in_loop += u64::from(self.depth > 0);
    }
}

impl Visit for FreshAllocations {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::LoopForever(body) => {
                self.depth += 1;
                self.visit_stmts(body);
                self.depth -= 1;
            }
            Stmt::While(test, body) => {
                self.depth += 1;
                self.visit_expr(test);
                self.visit_stmts(body);
                self.depth -= 1;
            }
            Stmt::FunctionDecl { body, .. } => {
                let depth = self.depth;
                self.depth = 0;
                self.visit_stmts(body);
                self.depth = depth;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::New(..) | Expr::Object(_) | Expr::Array(_) => {
                self.record();
                walk_expr(self, expr);
            }
            Expr::Arrow(_, body) => {
                self.record();
                let depth = self.depth;
                self.depth = 0;
                match body {
                    ArrowBody::Expr(body) => self.visit_expr(body),
                    ArrowBody::Block(body) => self.visit_stmts(body),
                }
                self.depth = depth;
            }
            _ => walk_expr(self, expr),
        }
    }
}

struct RewriteLiterals;

impl VisitMut for RewriteLiterals {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
        let cur = std::mem::replace(expr, Expr::Undefined);
        *expr = forward_elements(drop_literal_copy(cur));
    }
}

fn rewrite_stmt(mut stmt: Stmt) -> Stmt {
    RewriteLiterals.visit_stmt_mut(&mut stmt);
    stmt
}

#[cfg(test)]
fn rewrite_expr(mut expr: Expr) -> Expr {
    RewriteLiterals.visit_expr_mut(&mut expr);
    expr
}

/// `[a, b].slice()` is `[a, b]`: a copy of a value nothing else holds.
///
/// `Array.prototype.slice` with no arguments answers a fresh array with the same elements, which
/// is what the literal already is. This is how a `[T; N]` operand reaches an operation that takes
/// its argument by value ([`crate::value::clone_expr`]).
fn drop_literal_copy(expr: Expr) -> Expr {
    let Expr::Call(callee, args) = &expr else {
        return expr;
    };
    if !args.is_empty() {
        return expr;
    }
    let Expr::Member(receiver, name) = callee.as_ref() else {
        return expr;
    };
    if name != "slice" || !matches!(receiver.as_ref(), Expr::Array(_)) {
        return expr;
    }
    let Expr::Call(callee, _) = expr else {
        unreachable!("the callee shape was matched above")
    };
    match *callee {
        Expr::Member(receiver, _) => *receiver,
        _ => unreachable!("the callee shape was matched above"),
    }
}

/// `(($b) => $b[0] | $b[1] << 8)([x, y])` is `x | y << 8`.
///
/// The emitted byte conversions ([`crate::intrinsics`]) bind their operand to a parameter so that
/// it is evaluated once, then read it element by element. When the operand is a literal there is
/// nothing to bind: substituting the elements evaluates each of them exactly once, and
/// [`indexed_reads_in_order`] is what establishes that the order is the one the literal would have
/// evaluated them in.
fn forward_elements(expr: Expr) -> Expr {
    let Expr::Call(callee, args) = &expr else {
        return expr;
    };
    let [ArgOrElem::Value(Expr::Array(items))] = args.as_slice() else {
        return expr;
    };
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return expr;
    };
    let [param] = params.as_slice() else {
        return expr;
    };
    let mut plain_items = Vec::with_capacity(items.len());
    for item in items {
        let Some(value) = item.as_value() else {
            return expr;
        };
        plain_items.push(value.clone());
    }
    let mut reads = Vec::new();
    if !indexed_reads_in_order(body, param, &mut reads) {
        return expr;
    }
    if reads.len() != plain_items.len() || reads.iter().copied().ne(0..plain_items.len()) {
        return expr;
    }
    let mut body = body.as_ref().clone();
    substitute(
        &mut body,
        param,
        &mut plain_items.iter_mut().map(Some).collect(),
    );
    body
}

/// Whether every use of `param` in `expr` is one indexed read, appending the indices in the order
/// JavaScript evaluates them.
///
/// Returns `false` for any syntax whose evaluation order this walk does not model: a call, a
/// conditional, a short circuit operator, an assignment, or verbatim JavaScript. A `false` answer
/// only declines the rewrite.
fn indexed_reads_in_order(expr: &Expr, param: &str, reads: &mut Vec<usize>) -> bool {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            let Expr::Num(index) = index.as_ref() else {
                return false;
            };
            if *index < 0.0 || index.fract() != 0.0 {
                return false;
            }
            reads.push(*index as usize);
            return true;
        }
    }
    match expr {
        Expr::Ident(name) => name != param,
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Member(obj, _) => indexed_reads_in_order(obj, param, reads),
        Expr::Index(obj, index) => {
            indexed_reads_in_order(obj, param, reads) && indexed_reads_in_order(index, param, reads)
        }
        Expr::Unary(_, operand) => indexed_reads_in_order(operand, param, reads),
        Expr::Binary(BinOp::And | BinOp::Or, ..) => false,
        Expr::Binary(_, lhs, rhs) => {
            indexed_reads_in_order(lhs, param, reads) && indexed_reads_in_order(rhs, param, reads)
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, value)| indexed_reads_in_order(value, param, reads)),
        Expr::Array(items) => items.iter().all(|item| {
            item.as_value()
                .is_some_and(|e| indexed_reads_in_order(e, param, reads))
        }),
        Expr::Seq(items) => items
            .iter()
            .all(|item| indexed_reads_in_order(item, param, reads)),
        Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Cond(..)
        | Expr::Arrow(..)
        | Expr::Raw(_) => false,
    }
}

/// Replaces each `param[i]` in `expr` with the `i`th replacement, taking it as it goes.
///
/// Only called after [`indexed_reads_in_order`] has established that every use is one such read
/// and that the indices are `0..n` in evaluation order, so each replacement is taken exactly once.
fn substitute(expr: &mut Expr, param: &str, replacements: &mut Vec<Option<&mut Expr>>) {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            let Expr::Num(index) = index.as_ref() else {
                return;
            };
            let slot = &mut replacements[*index as usize];
            if let Some(replacement) = slot.take() {
                *expr = replacement.clone();
            }
            return;
        }
    }
    match expr {
        Expr::Member(obj, _) | Expr::Unary(_, obj) => substitute(obj, param, replacements),
        Expr::Index(lhs, rhs) | Expr::Binary(_, lhs, rhs) => {
            substitute(lhs, param, replacements);
            substitute(rhs, param, replacements);
        }
        Expr::Object(entries) => {
            for (_, value) in entries {
                substitute(value, param, replacements);
            }
        }
        Expr::Array(items) => {
            for item in items {
                substitute(item.expr_mut(), param, replacements);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                substitute(item, param, replacements);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct FixedPath {
    root: String,
    fields: Vec<String>,
}

#[derive(Default)]
struct AliasFacts {
    whole_writes: BTreeMap<String, usize>,
    literal_writes: BTreeMap<String, usize>,
    aliases: BTreeMap<String, Vec<FixedPath>>,
    member_writes: BTreeSet<String>,
    shadowed: BTreeSet<String>,
    opaque: bool,
}

/// Forwards stable aliases of compiler-built values.
///
/// JIR SSA ensures the source definition dominates each alias. A direct alias of a once-written
/// compiler local is therefore the same JavaScript value, whether that value is scalar or has
/// identity. Mutation through an object alias remains visible. A field snapshot is narrower:
/// its root must be a private literal with only field uses, and its field must never be replaced.
/// Unknown calls, computed writes, and escaping aliases can mutate fields without a named store
/// in this body. Nested paths need a separate proof for each intermediate object.
#[cfg(test)]
fn forward_stable_aliases(mut decl: Stmt) -> Stmt {
    forward_stable_aliases_in_place(
        &mut decl,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
        &mut SnapshotSink::Skip,
    );
    decl
}

fn forward_stable_aliases_in_place(
    decl: &mut Stmt,
    target: EcmaTarget,
    str_repr: StrRepr,
    allow_copy_components: bool,
    snapshot: &mut SnapshotSink,
) -> bool {
    const COPY_COMPONENT_MIN_COMPACT_SAVING: u64 = 32;

    let Stmt::FunctionDecl { name, params, body } = decl else {
        return false;
    };
    let locals = declared_locals(body);
    if locals.is_empty() {
        return false;
    }
    let mut facts = AliasFacts::default();
    collect_alias_stmts(body, &mut facts);
    if facts.opaque || facts.aliases.is_empty() {
        return false;
    }
    facts.shadowed.extend(collect_try_catch_opaque(body));
    let needs_field_shapes = facts
        .aliases
        .values()
        .any(|sources| sources.iter().any(|s| !s.fields.is_empty()));
    let (uses, private_shapes) = if needs_field_shapes {
        let mut uses: BTreeMap<String, LocalUse> = locals
            .iter()
            .map(|local| (local.clone(), LocalUse::default()))
            .collect();
        collect_stmts(body, &mut uses);
        let private_shapes = split_shapes(body, &uses, true);
        (uses, private_shapes)
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };

    let stable_roots: BTreeSet<String> = locals
        .iter()
        .filter(|local| {
            !facts.shadowed.contains(*local)
                && facts.whole_writes.get(*local) == Some(&1)
                && facts.literal_writes.get(*local) == Some(&1)
        })
        .cloned()
        .collect();
    let stable_values: BTreeSet<String> = locals
        .iter()
        .filter(|local| {
            !facts.shadowed.contains(*local)
                && facts.whole_writes.get(*local) == Some(&1)
                && !facts.aliases.contains_key(*local)
        })
        .cloned()
        .chain(
            params
                .iter()
                .filter(|param| {
                    !facts.shadowed.contains(*param) && !facts.whole_writes.contains_key(*param)
                })
                .cloned(),
        )
        .collect();
    let mut forwarded: BTreeMap<String, FixedPath> = BTreeMap::new();
    for _ in 0..facts.aliases.len() {
        let mut changed = false;
        for (alias, sources) in &facts.aliases {
            if forwarded.contains_key(alias)
                || !locals.contains(alias)
                || facts.shadowed.contains(alias)
                || facts.whole_writes.get(alias) != Some(&1)
            {
                continue;
            }
            let [source] = sources.as_slice() else {
                continue;
            };
            let canonical = if stable_roots.contains(&source.root)
                || (source.fields.is_empty() && stable_values.contains(&source.root))
            {
                source.clone()
            } else if let Some(parent) = forwarded.get(&source.root) {
                let mut canonical = parent.clone();
                canonical.fields.extend(source.fields.clone());
                canonical
            } else {
                continue;
            };
            if !canonical.fields.is_empty() {
                let [field] = canonical.fields.as_slice() else {
                    continue;
                };
                if !stable_roots.contains(&canonical.root)
                    || !matches!(
                        private_shapes.get(&canonical.root),
                        Some(RawShape::Object(_))
                    )
                    || !uses[&canonical.root]
                        .as_object()
                        .is_some_and(|obj| obj.written.iter().all(|fields| fields.contains(field)))
                    || facts.member_writes.contains(field)
                {
                    continue;
                }
            }
            forwarded.insert(alias.clone(), canonical);
            changed = true;
        }
        if !changed {
            break;
        }
    }
    if allow_copy_components {
        let direct = forwarded.clone();
        forward_copy_components(&locals, &facts, &stable_values, &mut forwarded);
        if forwarded.len() != direct.len() {
            let direct_cost = alias_compact_cost(name, params, body, &direct, target, str_repr);
            let component_cost =
                alias_compact_cost(name, params, body, &forwarded, target, str_repr);
            // Small raw substitutions can grow once the complete artifact is compressed.
            if direct_cost < component_cost.saturating_add(COPY_COMPONENT_MIN_COMPACT_SAVING) {
                forwarded = direct;
            }
        }
    }
    if forwarded.is_empty() {
        return false;
    }
    snapshot.capture_fn(name, params, body);
    rewrite_alias_stmts_in_place(body, &forwarded)
}

/// Compact function bytes after substituting one alias set.
fn alias_compact_cost(
    name: &str,
    params: &[String],
    body: &[Stmt],
    aliases: &BTreeMap<String, FixedPath>,
    target: EcmaTarget,
    str_repr: StrRepr,
) -> u64 {
    let mut rewritten = body.to_vec();
    rewrite_alias_stmts_in_place(&mut rewritten, aliases);
    let candidate = Stmt::FunctionDecl {
        name: name.to_owned(),
        params: params.to_vec(),
        body: rewritten,
    };
    sroa_compact_len_ref(&candidate, target, str_repr)
}

/// Adds locals whose every write copies one value from a single stable source.
///
/// Splitting a pointer record exposes invariant lanes such as `buf` and `sc`, but loop phis can
/// copy those lanes through a cycle. Every value in such a component remains equal to its one
/// external anchor. A component with a non-copy write, an unknown source, or multiple anchors is
/// kept.
fn forward_copy_components(
    locals: &BTreeSet<String>,
    facts: &AliasFacts,
    stable_values: &BTreeSet<String>,
    forwarded: &mut BTreeMap<String, FixedPath>,
) {
    let eligible: BTreeSet<String> = facts
        .aliases
        .iter()
        .filter(|(name, sources)| {
            locals.contains(*name)
                && !facts.shadowed.contains(*name)
                && facts.whole_writes.get(*name) == Some(&sources.len())
                && sources.iter().all(|source| source.fields.is_empty())
        })
        .map(|(name, _)| name.clone())
        .collect();
    let mut graph: BTreeMap<String, BTreeSet<String>> = eligible
        .iter()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect();
    for name in &eligible {
        for source in &facts.aliases[name] {
            if eligible.contains(&source.root) {
                graph
                    .get_mut(name)
                    .expect("eligible locals have graph entries")
                    .insert(source.root.clone());
                graph
                    .get_mut(&source.root)
                    .expect("eligible locals have graph entries")
                    .insert(name.clone());
            }
        }
    }

    let mut seen = BTreeSet::new();
    for start in &eligible {
        if !seen.insert(start.clone()) {
            continue;
        }
        let mut component = Vec::new();
        let mut work = vec![start.clone()];
        while let Some(name) = work.pop() {
            component.push(name.clone());
            for peer in &graph[&name] {
                if seen.insert(peer.clone()) {
                    work.push(peer.clone());
                }
            }
        }

        let mut anchors = BTreeSet::new();
        let mut valid = true;
        for name in &component {
            for source in &facts.aliases[name] {
                if eligible.contains(&source.root) {
                    continue;
                }
                if let Some(anchor) = forwarded.get(&source.root) {
                    anchors.insert(anchor.clone());
                } else if stable_values.contains(&source.root) {
                    anchors.insert(source.clone());
                } else {
                    valid = false;
                }
            }
        }
        if anchors.len() != 1 {
            continue;
        }
        let anchor = anchors
            .into_iter()
            .next()
            .expect("one anchor was established above");
        if valid {
            for name in component {
                forwarded.insert(name, anchor.clone());
            }
        }
    }
}

fn fixed_path(expr: &Expr) -> Option<FixedPath> {
    let mut fields = Vec::new();
    let mut current = expr;
    loop {
        match current {
            Expr::Ident(root) => {
                fields.reverse();
                return Some(FixedPath {
                    root: root.clone(),
                    fields,
                });
            }
            Expr::Member(object, field) => {
                fields.push(field.clone());
                current = object;
            }
            _ => return None,
        }
    }
}

fn fixed_path_target(target: &AssignTarget) -> Option<FixedPath> {
    match target {
        AssignTarget::Ident(root) => Some(FixedPath {
            root: root.clone(),
            fields: Vec::new(),
        }),
        AssignTarget::Member(object, field) => {
            let mut path = fixed_path(object)?;
            path.fields.push(field.clone());
            Some(path)
        }
        AssignTarget::Index(..) => None,
    }
}

impl Visit for AliasFacts {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(name, Some(init)) => {
                note_binding(name, init, self);
                self.visit_expr(init);
            }
            Stmt::Lets(declarations) => {
                for (name, init) in declarations {
                    if let Some(init) = init {
                        note_binding(name, init, self);
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Const(name, init) => {
                note_binding(name, init, self);
                self.visit_expr(init);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.shadowed.insert(name.clone());
                self.shadowed.extend(params.iter().cloned());
                self.visit_stmts(body);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.shadowed.insert(binding.clone());
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::Raw(_) => self.opaque = true,
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Assign(target, value) => {
                if let Some(path) = fixed_path_target(target) {
                    if let Some(field) = path.fields.last() {
                        self.member_writes.insert(field.clone());
                    } else {
                        note_binding(&path.root, value, self);
                    }
                }
                walk_expr(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                if let Some(path) = fixed_path_target(target) {
                    if let Some(field) = path.fields.last() {
                        self.member_writes.insert(field.clone());
                    } else {
                        *self.whole_writes.entry(path.root).or_default() += 1;
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                self.shadowed.extend(params.iter().cloned());
                walk_expr(self, expr);
            }
            Expr::Raw(_) => self.opaque = true,
            _ => walk_expr(self, expr),
        }
    }
}

fn collect_alias_stmts(stmts: &[Stmt], facts: &mut AliasFacts) {
    facts.visit_stmts(stmts);
}

fn note_binding(name: &str, value: &Expr, facts: &mut AliasFacts) {
    *facts.whole_writes.entry(name.to_owned()).or_default() += 1;
    if matches!(value, Expr::Object(_)) {
        *facts.literal_writes.entry(name.to_owned()).or_default() += 1;
    }
    if let Some(source) = fixed_path(value) {
        facts
            .aliases
            .entry(name.to_owned())
            .or_default()
            .push(source);
    }
}

fn path_expr(path: &FixedPath) -> Expr {
    path.fields
        .iter()
        .fold(jsast::id(path.root.clone()), |value, field| {
            jsast::member(value, field.clone())
        })
}

struct AliasRewriter<'a> {
    aliases: &'a BTreeMap<String, FixedPath>,
    changed: bool,
}

impl AliasRewriter<'_> {
    fn is_alias_assign(&self, expr: &Expr) -> bool {
        matches!(
            expr,
            Expr::Assign(AssignTarget::Ident(name), _) if self.aliases.contains_key(name)
        )
    }

    /// Rewrites an expression whose value is discarded (`Stmt::ExprStmt`), dropping pure alias
    /// assignments rather than replacing them with `undefined`. Returns `true` if the entire
    /// statement can be deleted.
    fn rewrite_discarded_expr(&mut self, expr: &mut Expr) -> bool {
        if self.is_alias_assign(expr) {
            self.changed = true;
            return true;
        }
        if let Expr::Seq(items) = expr {
            let mut kept = Vec::with_capacity(items.len());
            let mut dropped_any = false;
            for mut item in std::mem::take(items) {
                if self.rewrite_discarded_expr(&mut item) {
                    dropped_any = true;
                } else {
                    kept.push(item);
                }
            }
            if dropped_any {
                self.changed = true;
            }
            match kept.len() {
                0 => return true,
                1 => {
                    *expr = kept.pop().expect("the sequence has one item");
                    self.changed = true;
                }
                _ => *items = kept,
            }
            return false;
        }
        self.visit_expr_mut(expr);
        false
    }
}

impl VisitMut for AliasRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        for mut stmt in std::mem::take(stmts) {
            if let Stmt::ExprStmt(expr) = &mut stmt {
                if self.rewrite_discarded_expr(expr) {
                    continue;
                }
                out.push(stmt);
                continue;
            }
            self.visit_stmt_mut(&mut stmt);
            out.push(stmt);
        }
        *stmts = out;
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::ExprStmt(expr) = stmt {
            if self.rewrite_discarded_expr(expr) {
                *stmt = Stmt::Block(Vec::new());
            }
            return;
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(path) = self.aliases.get(name) {
                    if !path.fields.is_empty() || path.root != *name {
                        self.changed = true;
                    }
                    *expr = path_expr(path);
                }
            }
            // In value position (e.g. `Math.imul($t = cur$0, x)`), an assignment evaluates to its
            // assigned value, NOT `undefined`; substitute the forwarded canonical path directly.
            Expr::Assign(target, _) => {
                if let AssignTarget::Ident(name) = target {
                    if let Some(path) = self.aliases.get(name) {
                        self.changed = true;
                        *expr = path_expr(path);
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
            Expr::Seq(items) => {
                if items.is_empty() {
                    return;
                }
                let last_idx = items.len() - 1;
                let mut kept = Vec::with_capacity(items.len());
                for (idx, mut item) in std::mem::take(items).into_iter().enumerate() {
                    if idx < last_idx {
                        if self.rewrite_discarded_expr(&mut item) {
                            continue;
                        }
                    } else {
                        self.visit_expr_mut(&mut item);
                    }
                    kept.push(item);
                }
                if kept.len() == 1 {
                    self.changed = true;
                    *expr = kept.pop().expect("the sequence has one item");
                } else {
                    *items = kept;
                }
            }
            _ => walk_expr_mut(self, expr),
        }
    }
}

fn rewrite_alias_stmts_in_place(
    stmts: &mut Vec<Stmt>,
    aliases: &BTreeMap<String, FixedPath>,
) -> bool {
    let mut rewriter = AliasRewriter {
        aliases,
        changed: false,
    };
    rewriter.visit_block_mut(stmts);
    rewriter.changed
}

/// Maximum fixed array literal length eligible for JS-AST SROA (`[T; 1..=10]`).
const MAX_ARRAY_LEN: usize = 10;

/// Maximum fixed array length for copied array components (`x = y`).
const MAX_EXTENDED_ARRAY_COPY_LEN: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
enum RawShape {
    Object(Vec<String>),
    Array(usize),
}

impl RawShape {
    fn is_empty(&self) -> bool {
        match self {
            Self::Object(fields) => fields.is_empty(),
            Self::Array(len) => *len == 0,
        }
    }
}

/// Source expression written to a pointer record's `$b` lane.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BufSource {
    /// `peer.$b` (if `peer` belongs to the same `pointer_eq` component it preserves the buffer).
    PeerBuf(String),
    /// Bare identifier `x` (e.g. `bytes`).
    Ident(String),
    /// Property access `x.prop` (e.g. `slice.$b`).
    Member(String, String),
    /// Any other expression (call, literal, computed index, etc.).
    Opaque,
}

fn classify_buf_source(expr: &Expr) -> BufSource {
    match expr {
        Expr::Ident(name) => BufSource::Ident(name.clone()),
        Expr::Member(obj, prop) => {
            if let Expr::Ident(root) = obj.as_ref() {
                if prop == crate::ptr::BUF {
                    BufSource::PeerBuf(root.clone())
                } else {
                    BufSource::Member(root.clone(), prop.clone())
                }
            } else {
                BufSource::Opaque
            }
        }
        _ => BufSource::Opaque,
    }
}

/// In-place property mutation state for an object local.
///
/// Makes `stores_buf == true && stores_field == false` unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ObjectFieldStore {
    /// No in-place property assignment observed.
    #[default]
    None,
    /// In-place assignment to a non-`$b` property observed (`local.field = ...`).
    NonBufField,
    /// In-place assignment to `$b` (and possibly other properties) observed (`local.$b = ...`).
    IncludesBuf,
}

impl ObjectFieldStore {
    const fn any(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn stores_buf(self) -> bool {
        matches!(self, Self::IncludesBuf)
    }

    fn record(&mut self, is_buf: bool) {
        if is_buf {
            *self = Self::IncludesBuf;
        } else if *self == Self::None {
            *self = Self::NonBufField;
        }
    }
}

/// Usage facts for a local classified as an object aggregate.
#[derive(Default)]
struct ObjectLocalUse {
    /// The field names of each whole-value object assignment, in the order the literal writes them.
    written: Vec<Vec<String>>,
    /// The `$b` buffer sources observed in whole-value object assignments to this local.
    written_bufs: Vec<BufSource>,
    /// Other locals compared with this one by `__rt.ptr_eq`. Pointer identity is the scalar
    /// `buf`/`off`/`sc` tuple, so a connected record group can compare those lanes directly.
    pointer_eq: BTreeSet<String>,
    /// The field names read or written through an object local.
    fields: BTreeSet<String>,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    /// This is safe to split, but belongs to the bounded small-product extension rather than the
    /// historical same-literal rule.
    self_update: bool,
    /// Whether a field (and specifically `$b`) of the local is assigned in place.
    field_store: ObjectFieldStore,
}

/// Usage facts for a local classified as a fixed-length array aggregate.
#[derive(Default)]
struct ArrayLocalUse {
    /// The lengths of each whole-value fixed-length array assignment.
    written_lens: Vec<usize>,
    /// Constant integer indices read or written through an array local.
    indices: BTreeSet<usize>,
    /// Whether a literal assignment reads the previous value of this local one lane at a time.
    self_update: bool,
    /// Whether an element of the local is assigned in place (`local[k] = ...`).
    stores_elem: bool,
}

/// Exclusive aggregate classification of a function-scoped local during SROA collection.
///
/// Replaces the flat tagged-union fields on [`LocalUse`] so contradictory object/array/opaque
/// states cannot be constructed.
#[derive(Default)]
enum LocalUseState {
    /// No object- or array-specific access observed yet (may still have whole-local copies).
    #[default]
    Undetermined,
    /// Used exclusively as an object aggregate.
    Object(ObjectLocalUse),
    /// Used exclusively as a fixed-length array aggregate.
    Array(ArrayLocalUse),
    /// Used in a way incompatible with scalar replacement.
    Opaque,
}

/// What one function-scoped local is used for, as far as splitting it is concerned.
#[derive(Default)]
struct LocalUse {
    /// Other locals assigned to this local as a whole value (`this = source`).
    ///
    /// Kept alongside [`LocalUseState`] so whole-local copy edges stay visible to connected
    /// components even after one endpoint transitions to [`LocalUseState::Opaque`].
    copies: BTreeSet<String>,
    /// Mutually exclusive aggregate classification for this local.
    state: LocalUseState,
}

impl LocalUse {
    fn is_opaque(&self) -> bool {
        matches!(self.state, LocalUseState::Opaque)
    }

    fn mark_opaque(&mut self) {
        self.state = LocalUseState::Opaque;
    }

    fn as_object(&self) -> Option<&ObjectLocalUse> {
        match &self.state {
            LocalUseState::Object(obj) => Some(obj),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&ArrayLocalUse> {
        match &self.state {
            LocalUseState::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut ObjectLocalUse> {
        match self.state {
            LocalUseState::Opaque => return None,
            LocalUseState::Array(_) => {
                self.state = LocalUseState::Opaque;
                return None;
            }
            LocalUseState::Undetermined => {
                self.state = LocalUseState::Object(ObjectLocalUse::default());
            }
            LocalUseState::Object(_) => {}
        }
        match &mut self.state {
            LocalUseState::Object(obj) => Some(obj),
            _ => None,
        }
    }

    fn as_array_mut(&mut self) -> Option<&mut ArrayLocalUse> {
        match self.state {
            LocalUseState::Opaque => return None,
            LocalUseState::Object(_) => {
                self.state = LocalUseState::Opaque;
                return None;
            }
            LocalUseState::Undetermined => {
                self.state = LocalUseState::Array(ArrayLocalUse::default());
            }
            LocalUseState::Array(_) => {}
        }
        match &mut self.state {
            LocalUseState::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn has_literal_writes(&self) -> bool {
        match &self.state {
            LocalUseState::Object(obj) => !obj.written.is_empty(),
            LocalUseState::Array(arr) => !arr.written_lens.is_empty(),
            LocalUseState::Undetermined | LocalUseState::Opaque => false,
        }
    }

    fn stores_lane(&self) -> bool {
        match &self.state {
            LocalUseState::Object(obj) => obj.field_store.any(),
            LocalUseState::Array(arr) => arr.stores_elem,
            LocalUseState::Undetermined | LocalUseState::Opaque => false,
        }
    }

    fn peers(&self) -> impl Iterator<Item = &String> {
        let ptr_eq = match &self.state {
            LocalUseState::Object(obj) => Some(&obj.pointer_eq),
            _ => None,
        };
        self.copies.iter().chain(ptr_eq.into_iter().flatten())
    }
}

/// Extracts an exact constant integer array index in `0..MAX_ARRAY_LEN`.
fn const_array_index(expr: &Expr) -> Option<usize> {
    let Expr::Num(n) = expr else {
        return None;
    };
    if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 || *n >= MAX_ARRAY_LEN as f64 {
        return None;
    }
    Some(*n as usize)
}

/// Splits a function's local aggregates into one local per field/element.
///
/// A local qualifies when every assignment to it is one object or fixed-length array literal
/// statement, all of those literals have a compatible shape, and every other mention of it is one
/// field/constant-index of that shape. Assigning the lanes one after another in literal order then
/// evaluates the same expressions in the same order and leaves the same values readable under the
/// same conditions, with no object or array built.
///
/// Only locals declared directly in the function body are considered, so a split never moves a
/// binding out of the block it belongs to.
#[cfg(test)]
fn split_locals(mut decl: Stmt, allow_extended: bool) -> Stmt {
    split_locals_in_place(&mut decl, allow_extended, &mut SnapshotSink::Skip);
    decl
}

fn split_locals_in_place(
    decl: &mut Stmt,
    allow_extended: bool,
    snapshot: &mut SnapshotSink,
) -> bool {
    let Stmt::FunctionDecl { name, params, body } = decl else {
        return false;
    };
    let mut uses: BTreeMap<String, LocalUse> = declared_locals(body)
        .into_iter()
        .filter(|local| !params.contains(local))
        .map(|local| (local, LocalUse::default()))
        .collect();
    if uses.is_empty() {
        return false;
    }
    collect_stmts(body, &mut uses);

    let shapes = split_shapes(body, &uses, allow_extended);
    if shapes.values().all(RawShape::is_empty) {
        return false;
    }
    let mut allocated = identifiers(body);
    allocated.extend(params.iter().cloned());
    let mut split: Split = BTreeMap::new();
    for (local, shape) in shapes {
        if shape.is_empty() {
            continue;
        }
        match shape {
            RawShape::Object(fields) => {
                let names = fields
                    .iter()
                    .map(|field| {
                        let mut candidate = format!("{local}${field}");
                        while allocated.contains(&candidate) {
                            candidate.push('$');
                        }
                        allocated.insert(candidate.clone());
                        (field.clone(), candidate)
                    })
                    .collect();
                split.insert(local, SplitShape::Object(names));
            }
            RawShape::Array(len) => {
                let names = (0..len)
                    .map(|idx| {
                        let mut candidate = format!("{local}${idx}");
                        while allocated.contains(&candidate) {
                            candidate.push('$');
                        }
                        allocated.insert(candidate.clone());
                        candidate
                    })
                    .collect();
                split.insert(local, SplitShape::Array(names));
            }
        }
    }
    if split.is_empty() {
        return false;
    }
    snapshot.capture_fn(name, params, body);

    SplitApplier(&split).visit_stmts_mut(body);
    true
}

/// The lane shapes of every splittable local.
///
/// Whole-local copies and pointer equality connect records whose split must agree. A component
/// is eligible only when all of its locals are otherwise lane-only and at least one assignment
/// constructs an object or fixed-length array literal. Variant objects may omit payload fields: a
/// missing property and an `undefined` lane are observationally equal under the field-only proof.
///
/// A whole-local assignment `x = y` does not copy anything: it makes `x` a second name for the
/// object/array `y` holds, and that is how the lowering spells a reference (`&mut S` is the object
/// itself), so an in-place store through one name is visible through the other. The split
/// turns that assignment into one copy per lane, which is the same thing only while the shared
/// aggregate is never changed in place. A component in which a local on either side of a copy also
/// stores a field/element is therefore kept whole.
fn split_shapes(
    body: &[Stmt],
    uses: &BTreeMap<String, LocalUse>,
    allow_extended: bool,
) -> BTreeMap<String, RawShape> {
    if !uses.values().any(LocalUse::has_literal_writes) {
        return BTreeMap::new();
    }
    let mut buf_writes: Option<BufWriteSummary> = None;
    let aliased: BTreeSet<&String> = uses
        .iter()
        .flat_map(|(name, use_)| {
            use_.copies
                .iter()
                .filter(|source| uses.contains_key(*source))
                .flat_map(move |source| [name, source])
        })
        .collect();
    let mut graph: BTreeMap<String, BTreeSet<String>> = uses
        .keys()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect();
    for (name, use_) in uses {
        for peer in use_.peers() {
            if !uses.contains_key(peer) {
                continue;
            }
            graph.entry(name.clone()).or_default().insert(peer.clone());
            graph.entry(peer.clone()).or_default().insert(name.clone());
        }
    }

    let mut out = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for root in uses.keys() {
        if !seen.insert(root.clone()) {
            continue;
        }
        let mut component = Vec::new();
        let mut work = vec![root.clone()];
        while let Some(name) = work.pop() {
            component.push(name.clone());
            for peer in &graph[&name] {
                if seen.insert(peer.clone()) {
                    work.push(peer.clone());
                }
            }
        }
        if component.iter().any(|name| uses[name].is_opaque())
            || component
                .iter()
                .any(|name| uses[name].stores_lane() && aliased.contains(name))
        {
            continue;
        }
        let has_object = component
            .iter()
            .any(|name| uses[name].as_object().is_some());
        let has_array = component.iter().any(|name| uses[name].as_array().is_some());
        if has_object && has_array {
            continue;
        }
        if has_array {
            let mut agreed_len: Option<usize> = None;
            let mut mixed_len = false;
            for name in &component {
                let Some(arr) = uses[name].as_array() else {
                    continue;
                };
                for &len in &arr.written_lens {
                    match agreed_len {
                        None => agreed_len = Some(len),
                        Some(prev) if prev == len => {}
                        Some(_) => {
                            mixed_len = true;
                            break;
                        }
                    }
                }
                if mixed_len {
                    break;
                }
            }
            let Some(len) = agreed_len else {
                continue;
            };
            if mixed_len || len == 0 || len > MAX_ARRAY_LEN {
                continue;
            }
            if component.iter().any(|name| {
                uses[name]
                    .as_array()
                    .is_some_and(|arr| arr.indices.iter().any(|&idx| idx >= len))
            }) {
                continue;
            }
            let historical = component.len() == 1
                && uses[&component[0]].copies.is_empty()
                && uses[&component[0]]
                    .as_array()
                    .is_some_and(|arr| !arr.self_update);
            let extended_ok =
                allow_extended && (component.len() == 1 || len <= MAX_EXTENDED_ARRAY_COPY_LEN);
            if !historical && !extended_ok {
                continue;
            }
            for name in component {
                out.insert(name, RawShape::Array(len));
            }
            continue;
        }
        if !component.iter().any(|name| {
            uses[name]
                .as_object()
                .is_some_and(|obj| !obj.written.is_empty())
        }) {
            continue;
        }
        let mut fields = BTreeSet::new();
        for name in &component {
            let Some(obj) = uses[name].as_object() else {
                continue;
            };
            fields.extend(obj.fields.iter().cloned());
            for written in &obj.written {
                fields.extend(written.iter().cloned());
            }
        }
        if fields.is_empty() || fields.iter().any(|field| !jsast::is_plain_ident(field)) {
            continue;
        }
        let fields: Vec<String> = fields.into_iter().collect();
        let historical = component.len() == 1
            && uses[&component[0]].copies.is_empty()
            && uses[&component[0]].as_object().is_some_and(|obj| {
                obj.pointer_eq.is_empty() && !obj.self_update && historical_shape(obj).is_some()
            });
        if !historical
            && (!allow_extended
                || !small_extended_shape(&component, &fields, uses, body, &mut buf_writes))
        {
            continue;
        }
        for name in component {
            out.insert(name, RawShape::Object(fields.clone()));
        }
    }
    out
}

/// Whether `obj` satisfies the original local-splitting rule.
fn historical_shape(obj: &ObjectLocalUse) -> Option<&[String]> {
    let (first, rest) = obj.written.split_first()?;
    if rest.iter().any(|fields| fields != first)
        || !obj.fields.iter().all(|field| first.contains(field))
        || first.iter().any(|field| !jsast::is_plain_ident(field))
    {
        return None;
    }
    Some(first)
}

/// Bounds the new copy, loop-update, and variant machinery to the physical shapes NS4 needs.
///
/// Pointer/slice records are the compiler's `buf`/`off` plus `len`/`sc` view shape. Other products
/// are deliberately capped at three lanes. A varying-field product must carry Rust's ordinary
/// `TAG` discriminant; an untagged product must write every lane on every construction. This keeps
/// broad records on the historical path and avoids trading one allocation for large amounts of
/// repeated lane code.
/// Tracks variable writes and loop-nested writes so `pointer_eq` folding only assumes two
/// pointer records share one underlying JS backing object when every non-component `$b` write
/// reads the exact same immutable binding or immutable `(root, prop)` pair.
#[derive(Default)]
struct BufWriteSummary {
    writes: BTreeMap<String, usize>,
    written_in_loop: BTreeSet<String>,
    mutated_props: BTreeSet<(String, String)>,
}

impl BufWriteSummary {
    fn collect(body: &[Stmt]) -> Self {
        struct Collector {
            summary: BufWriteSummary,
            loop_depth: usize,
        }
        impl Collector {
            fn note_var_write(&mut self, name: &str) {
                *self.summary.writes.entry(name.to_owned()).or_default() += 1;
                if self.loop_depth > 0 {
                    self.summary.written_in_loop.insert(name.to_owned());
                }
            }
            fn note_lhs(&mut self, lhs: &AssignTarget) {
                match lhs {
                    AssignTarget::Ident(n) => self.note_var_write(n),
                    AssignTarget::Member(obj, prop) => {
                        if let Expr::Ident(root) = obj.as_ref() {
                            self.summary
                                .mutated_props
                                .insert((root.clone(), prop.clone()));
                        }
                    }
                    AssignTarget::Index(..) => {}
                }
            }
        }
        impl Visit for Collector {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                match stmt {
                    Stmt::Let(n, Some(init)) | Stmt::Const(n, init) => {
                        self.note_var_write(n);
                        self.visit_expr(init);
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(init) = init {
                                self.note_var_write(n);
                                self.visit_expr(init);
                            }
                        }
                    }
                    Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        self.note_var_write(binding);
                        self.visit_stmts(body);
                        self.visit_stmts(handler);
                    }
                    Stmt::While(test, body) => {
                        self.loop_depth += 1;
                        self.visit_expr(test);
                        self.visit_stmts(body);
                        self.loop_depth -= 1;
                    }
                    Stmt::LoopForever(body) => {
                        self.loop_depth += 1;
                        self.visit_stmts(body);
                        self.loop_depth -= 1;
                    }
                    Stmt::FunctionDecl { .. } => {}
                    _ => walk_stmt(self, stmt),
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                match expr {
                    Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                        self.note_lhs(lhs);
                        self.visit_assign_target(lhs);
                        self.visit_expr(rhs);
                    }
                    Expr::Arrow(_, _) => {}
                    _ => walk_expr(self, expr),
                }
            }
        }
        let mut c = Collector {
            summary: BufWriteSummary::default(),
            loop_depth: 0,
        };
        c.visit_stmts(body);
        c.summary
    }

    fn is_single_immutable_var(&self, name: &str) -> bool {
        let count = self.writes.get(name).copied().unwrap_or(0);
        count == 0 || (count == 1 && !self.written_in_loop.contains(name))
    }
}

fn pointer_eq_buffers_safe(
    component: &[String],
    uses: &BTreeMap<String, LocalUse>,
    summary: &BufWriteSummary,
) -> bool {
    let comp_set: BTreeSet<&str> = component.iter().map(String::as_str).collect();
    let mut external_buf: Option<(String, Option<String>)> = None;
    for name in component {
        let Some(obj) = uses[name].as_object() else {
            continue;
        };
        if obj.field_store.stores_buf() {
            return false;
        }
        for src in &obj.written_bufs {
            let key = match src {
                BufSource::PeerBuf(peer) if comp_set.contains(peer.as_str()) => continue,
                BufSource::PeerBuf(root) => (root.clone(), Some(crate::ptr::BUF.to_owned())),
                BufSource::Ident(root) => (root.clone(), None),
                BufSource::Member(root, prop) => (root.clone(), Some(prop.clone())),
                BufSource::Opaque => return false,
            };
            if !summary.is_single_immutable_var(&key.0) {
                return false;
            }
            if let Some(prop) = &key.1 {
                if summary
                    .mutated_props
                    .contains(&(key.0.clone(), prop.clone()))
                {
                    return false;
                }
            }
            match &external_buf {
                None => external_buf = Some(key),
                Some(prev) if *prev == key => {}
                Some(_) => return false,
            }
        }
    }
    external_buf.is_some()
}

fn small_extended_shape(
    component: &[String],
    fields: &[String],
    uses: &BTreeMap<String, LocalUse>,
    body: &[Stmt],
    buf_writes: &mut Option<BufWriteSummary>,
) -> bool {
    let pointer_or_slice = fields.iter().any(|field| field == crate::ptr::BUF)
        && fields.iter().any(|field| field == crate::ptr::OFF)
        && fields.iter().all(|field| {
            matches!(
                field.as_str(),
                crate::ptr::BUF | crate::ptr::OFF | crate::ptr::LEN | crate::ptr::SCALE
            )
        });
    if pointer_or_slice {
        // Two pointer records compared with `__rt.ptr_eq` can alias the same Rust address through
        // different JS backing objects — either scaled byte-views (`$s`) or Proxy windows such as
        // `__rt.array_ref` / `__rt.pod_elem_view` (e.g. `mid.as_ptr() == &arr[1]`). Rewriting
        // `__rt.ptr_eq` into `$b === $b && $o === $o && $s === $s` is sound only when no `$s` is
        // present and every non-component `$b` across the component provably comes from the exact
        // same immutable backing object.
        let has_pointer_eq = component.iter().any(|name| {
            uses[name]
                .as_object()
                .is_some_and(|obj| !obj.pointer_eq.is_empty())
        });
        if has_pointer_eq {
            let written_has_sc = component.iter().any(|name| {
                uses[name].as_object().is_some_and(|obj| {
                    obj.written
                        .iter()
                        .any(|w| w.iter().any(|f| f == crate::ptr::SCALE))
                })
            });
            if written_has_sc {
                return false;
            }
            let summary = buf_writes.get_or_insert_with(|| BufWriteSummary::collect(body));
            if !pointer_eq_buffers_safe(component, uses, summary) {
                return false;
            }
        }
        return true;
    }
    if fields.len() > 3 {
        return false;
    }

    let tagged = fields.iter().any(|field| field == "TAG");
    component.iter().all(|name| {
        uses[name].as_object().is_none_or(|obj| {
            obj.written.iter().all(|written| {
                if tagged {
                    written.iter().any(|field| field == "TAG")
                } else {
                    written.len() == fields.len()
                        && fields.iter().all(|field| written.contains(field))
                }
            })
        })
    })
}

/// The names a statement declares directly in the function body.
fn declared_locals(body: &[Stmt]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in body {
        match stmt {
            Stmt::Let(name, None) => {
                names.insert(name.clone());
            }
            Stmt::Lets(declarations) => {
                names.extend(
                    declarations
                        .iter()
                        .filter(|(_, init)| init.is_none())
                        .map(|(name, _)| name.clone()),
                );
            }
            _ => {}
        }
    }
    names
}

fn identifiers(body: &[Stmt]) -> BTreeSet<String> {
    struct BindingCollector<'a>(&'a mut BTreeSet<String>);
    impl Visit for BindingCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, _) | Stmt::Const(name, _) => {
                    self.0.insert(name.clone());
                }
                Stmt::Lets(decls) => {
                    for (name, _) in decls {
                        self.0.insert(name.clone());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.clone());
                }
                Stmt::FunctionDecl { name, params, .. } => {
                    self.0.insert(name.clone());
                    self.0.extend(params.iter().cloned());
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Arrow(params, _) = expr {
                self.0.extend(params.iter().cloned());
            }
            walk_expr(self, expr);
        }
    }
    let mut names = BTreeSet::new();
    for stmt in body {
        jsast::visit_idents(stmt, &mut |ident| {
            names.insert(ident.to_owned());
        });
    }
    BindingCollector(&mut names).visit_stmts(body);
    names
}

/// Identifies locals that must stay opaque because of `Stmt::TryCatch` exception boundaries:
/// - any catch parameter binding (shadows outer locals of the same name),
/// - any local mentioned inside a `catch` handler (or redeclared inside `try`/`catch`),
/// - any local written inside a `try` body that may be read after the `TryCatch` (including
///   subsequent iterations of an enclosing loop, or fallthrough cases of an enclosing switch).
///
/// Locals whose entire lifetime is strictly before, strictly after, read-only across, or strictly
/// inside one non-looping `try` body are left unflagged and remain eligible for scalarization and
/// alias forwarding.
/// Monotone borrowed-identifier set with an O(|delta|) undo trail for `walk_try_catch_block`.
///
/// Replaces repeated `BTreeSet<String>::clone()` at every `if`/`else`/`switch`/`loop`/`try`
/// branch (which was O(depth * locals) on deep `if / else if` chains in large parser functions).
struct AfterSet<'a> {
    set: std::collections::HashSet<&'a str>,
    trail: Vec<&'a str>,
}

impl<'a> AfterSet<'a> {
    fn new() -> Self {
        Self {
            set: std::collections::HashSet::new(),
            trail: Vec::new(),
        }
    }

    fn insert(&mut self, name: &'a str) {
        if self.set.insert(name) {
            self.trail.push(name);
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.set.contains(name)
    }

    fn mark(&self) -> usize {
        self.trail.len()
    }

    fn rollback(&mut self, mark: usize) -> Vec<&'a str> {
        let added = self.trail.split_off(mark);
        for &name in &added {
            self.set.remove(name);
        }
        added
    }

    fn reapply(&mut self, names: Vec<&'a str>) {
        for name in names {
            self.insert(name);
        }
    }
}

fn collect_try_catch_opaque(stmts: &[Stmt]) -> BTreeSet<String> {
    if !stmts_contain_try_catch(stmts) {
        return BTreeSet::new();
    }
    let mut opaque = BTreeSet::new();
    let mut after = AfterSet::new();
    walk_try_catch_block(stmts, &mut after, &mut opaque);
    opaque
}

fn stmts_contain_try_catch(stmts: &[Stmt]) -> bool {
    struct Finder(bool);
    impl Visit for Finder {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 {
                return;
            }
            if matches!(stmt, Stmt::TryCatch { .. }) {
                self.0 = true;
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_stmts(stmts);
    finder.0
}

fn collect_target_reads<'a>(target: &'a AssignTarget, include_ident: bool, out: &mut AfterSet<'a>) {
    match target {
        AssignTarget::Ident(name) => {
            if include_ident {
                out.insert(name.as_str());
            }
        }
        AssignTarget::Member(obj, _) => collect_expr_reads(obj, out),
        AssignTarget::Index(obj, idx) => {
            collect_expr_reads(obj, out);
            collect_expr_reads(idx, out);
        }
    }
}

fn collect_expr_reads<'a>(expr: &'a Expr, out: &mut AfterSet<'a>) {
    match expr {
        Expr::Ident(name) => out.insert(name.as_str()),
        Expr::Member(obj, _) | Expr::Unary(_, obj) => {
            collect_expr_reads(obj, out);
        }
        Expr::Index(obj, idx) | Expr::Binary(_, obj, idx) => {
            collect_expr_reads(obj, out);
            collect_expr_reads(idx, out);
        }
        Expr::Cond(c, t, e) => {
            collect_expr_reads(c, out);
            collect_expr_reads(t, out);
            collect_expr_reads(e, out);
        }
        Expr::Assign(target, value) => {
            collect_target_reads(target, false, out);
            collect_expr_reads(value, out);
        }
        Expr::CompoundAssign(_, target, value) => {
            collect_target_reads(target, true, out);
            collect_expr_reads(value, out);
        }
        Expr::Object(fields) => {
            for (_, v) in fields {
                collect_expr_reads(v, out);
            }
        }
        Expr::Array(items) => {
            for item in items {
                collect_expr_reads(item.expr(), out);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                collect_expr_reads(item, out);
            }
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            collect_expr_reads(callee, out);
            for arg in args {
                collect_expr_reads(arg.expr(), out);
            }
        }
        Expr::Arrow(_, body) => match body {
            ArrowBody::Expr(inner) => collect_expr_reads(inner, out),
            ArrowBody::Block(stmts) => collect_stmts_reads(stmts, out),
        },
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Raw(_) => {}
    }
}

fn collect_stmt_reads<'a>(stmt: &'a Stmt, out: &mut AfterSet<'a>) {
    match stmt {
        Stmt::TryCatch {
            body,
            binding,
            handler,
        } => {
            collect_stmts_reads(body, out);
            collect_stmts_reads_excluding(handler, binding.as_str(), out);
        }
        Stmt::Let(_, Some(init))
        | Stmt::Const(_, init)
        | Stmt::ExprStmt(init)
        | Stmt::Throw(init)
        | Stmt::Return(Some(init)) => collect_expr_reads(init, out),
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(init) = init {
                    collect_expr_reads(init, out);
                }
            }
        }
        Stmt::If(test, then_branch, else_branch) => {
            collect_expr_reads(test, out);
            collect_stmts_reads(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts_reads(else_branch, out);
            }
        }
        Stmt::Switch(disc, cases) => {
            collect_expr_reads(disc, out);
            for case in cases {
                for test in case.tests() {
                    collect_expr_reads(test, out);
                }
                collect_stmts_reads(case.body(), out);
            }
        }
        Stmt::While(test, body) => {
            collect_expr_reads(test, out);
            collect_stmts_reads(body, out);
        }
        Stmt::LoopForever(body) | Stmt::Block(body) | Stmt::FunctionDecl { body, .. } => {
            collect_stmts_reads(body, out);
        }
        Stmt::Labeled(_, inner) => collect_stmt_reads(inner, out),
        Stmt::Let(_, None)
        | Stmt::Return(None)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Raw(_)
        | Stmt::Loc(_) => {}
    }
}

fn collect_stmts_reads<'a>(stmts: &'a [Stmt], out: &mut AfterSet<'a>) {
    for stmt in stmts {
        collect_stmt_reads(stmt, out);
    }
}

/// Inserts all identifier reads in `stmts` into `out`, excluding `excluded` (a `catch` binding)
/// without removing `excluded` if it was already present in `out`.
fn collect_stmts_reads_excluding<'a>(stmts: &'a [Stmt], excluded: &str, out: &mut AfterSet<'a>) {
    let was_present = out.contains(excluded);
    let mark = out.mark();
    collect_stmts_reads(stmts, out);
    if !was_present && out.contains(excluded) {
        let added = out.rollback(mark);
        for name in added {
            if name != excluded {
                out.insert(name);
            }
        }
    }
}

fn target_root_ident(target: &AssignTarget) -> Option<&str> {
    let mut expr = match target {
        AssignTarget::Ident(name) => return Some(name),
        AssignTarget::Member(obj, _) | AssignTarget::Index(obj, _) => obj.as_ref(),
    };
    loop {
        match expr {
            Expr::Ident(name) => return Some(name),
            Expr::Member(obj, _) | Expr::Index(obj, _) => expr = obj,
            _ => return None,
        }
    }
}

fn mark_writes_read_after_opaque(
    stmts: &[Stmt],
    after: &AfterSet<'_>,
    opaque: &mut BTreeSet<String>,
) {
    struct Writer<'a, 'b> {
        after: &'a AfterSet<'b>,
        opaque: &'a mut BTreeSet<String>,
    }
    impl Visit for Writer<'_, '_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(name, Some(init)) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.clone());
                    }
                    self.visit_expr(init);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(init) = init {
                            if self.after.contains(name) {
                                self.opaque.insert(name.clone());
                            }
                            self.visit_expr(init);
                        }
                    }
                }
                Stmt::Const(name, init) => {
                    if self.after.contains(name) {
                        self.opaque.insert(name.clone());
                    }
                    self.visit_expr(init);
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Assign(target, _) | Expr::CompoundAssign(_, target, _) => {
                    if let Some(root) = target_root_ident(target) {
                        if self.after.contains(root) {
                            self.opaque.insert(root.to_owned());
                        }
                    }
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut writer = Writer { after, opaque };
    writer.visit_stmts(stmts);
}

fn collect_all_idents_and_bindings(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for stmt in stmts {
        jsast::visit_idents(stmt, &mut |ident| {
            out.insert(ident.to_owned());
        });
        jsast::visit_bindings(stmt, &mut |binding| {
            out.insert(binding.to_owned());
        });
    }
}

fn walk_try_catch_target<'a>(
    target: &'a AssignTarget,
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<String>,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member(obj, _) => walk_try_catch_expr(obj, after, opaque),
        AssignTarget::Index(obj, idx) => {
            walk_try_catch_expr(obj, after, opaque);
            walk_try_catch_expr(idx, after, opaque);
        }
    }
}

fn walk_try_catch_expr<'a>(
    expr: &'a Expr,
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<String>,
) {
    match expr {
        Expr::Arrow(_, ArrowBody::Block(body)) => {
            let mark = after.mark();
            collect_stmts_reads(body, after);
            walk_try_catch_block(body, after, opaque);
            let _ = after.rollback(mark);
        }
        Expr::Arrow(_, ArrowBody::Expr(inner)) | Expr::Member(inner, _) | Expr::Unary(_, inner) => {
            walk_try_catch_expr(inner, after, opaque)
        }
        Expr::Index(a, b) | Expr::Binary(_, a, b) => {
            walk_try_catch_expr(a, after, opaque);
            walk_try_catch_expr(b, after, opaque);
        }
        Expr::Assign(target, b) | Expr::CompoundAssign(_, target, b) => {
            walk_try_catch_target(target, after, opaque);
            walk_try_catch_expr(b, after, opaque);
        }
        Expr::Cond(c, t, e) => {
            walk_try_catch_expr(c, after, opaque);
            walk_try_catch_expr(t, after, opaque);
            walk_try_catch_expr(e, after, opaque);
        }
        Expr::Object(fields) => {
            for (_, v) in fields {
                walk_try_catch_expr(v, after, opaque);
            }
        }
        Expr::Array(items) => {
            for item in items {
                walk_try_catch_expr(item.expr(), after, opaque);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                walk_try_catch_expr(item, after, opaque);
            }
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            walk_try_catch_expr(callee, after, opaque);
            for arg in args {
                walk_try_catch_expr(arg.expr(), after, opaque);
            }
        }
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Ident(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Raw(_) => {}
    }
}

fn walk_try_catch_block<'a>(
    stmts: &'a [Stmt],
    after: &mut AfterSet<'a>,
    opaque: &mut BTreeSet<String>,
) {
    for stmt in stmts.iter().rev() {
        match stmt {
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                opaque.insert(binding.clone());
                collect_all_idents_and_bindings(handler, opaque);
                for inner in body {
                    jsast::visit_bindings(inner, &mut |b| {
                        opaque.insert(b.to_owned());
                    });
                }
                mark_writes_read_after_opaque(body, after, opaque);
                let handler_mark = after.mark();
                walk_try_catch_block(handler, after, opaque);
                let _ = after.rollback(handler_mark);
                collect_stmts_reads_excluding(handler, binding.as_str(), after);
                walk_try_catch_block(body, after, opaque);
            }
            Stmt::If(test, then_branch, else_branch) => {
                walk_try_catch_expr(test, after, opaque);
                if let Some(else_branch) = else_branch {
                    // Roll back the non-chaining arm so deep `if / else if` chains walk their
                    // deep spine in-place with O(1) rollback work per level.
                    let rollback_else = matches!(then_branch.as_slice(), [Stmt::If(..)])
                        && !matches!(else_branch.as_slice(), [Stmt::If(..)]);
                    let (rolled, in_place) = if rollback_else {
                        (else_branch.as_slice(), then_branch.as_slice())
                    } else {
                        (then_branch.as_slice(), else_branch.as_slice())
                    };
                    let mark = after.mark();
                    walk_try_catch_block(rolled, after, opaque);
                    let rolled_added = after.rollback(mark);
                    walk_try_catch_block(in_place, after, opaque);
                    after.reapply(rolled_added);
                } else {
                    walk_try_catch_block(then_branch, after, opaque);
                }
                collect_expr_reads(test, after);
            }
            Stmt::Switch(disc, cases) => {
                for case in cases.iter().rev() {
                    walk_try_catch_block(case.body(), after, opaque);
                    for test in case.tests() {
                        walk_try_catch_expr(test, after, opaque);
                        collect_expr_reads(test, after);
                    }
                }
                walk_try_catch_expr(disc, after, opaque);
                collect_expr_reads(disc, after);
            }
            Stmt::LoopForever(body) => {
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
            }
            Stmt::While(test, body) => {
                collect_expr_reads(test, after);
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
                walk_try_catch_expr(test, after, opaque);
            }
            Stmt::Labeled(_, inner) => {
                walk_try_catch_block(std::slice::from_ref(inner.as_ref()), after, opaque);
            }
            Stmt::Block(inner) => {
                walk_try_catch_block(inner, after, opaque);
            }
            Stmt::FunctionDecl { body, .. } => {
                let mark = after.mark();
                collect_stmts_reads(body, after);
                walk_try_catch_block(body, after, opaque);
                let _ = after.rollback(mark);
                collect_stmt_reads(stmt, after);
            }
            Stmt::ExprStmt(expr) | Stmt::Throw(expr) | Stmt::Const(_, expr) => {
                walk_try_catch_expr(expr, after, opaque);
                collect_stmt_reads(stmt, after);
            }
            Stmt::Let(_, Some(expr)) | Stmt::Return(Some(expr)) => {
                walk_try_catch_expr(expr, after, opaque);
                collect_stmt_reads(stmt, after);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(expr) = init {
                        walk_try_catch_expr(expr, after, opaque);
                    }
                }
                collect_stmt_reads(stmt, after);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Continue(_)
            | Stmt::Break(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Raw(_)
            | Stmt::Loc(_) => {}
        }
    }
}

struct UseCollector<'a>(&'a mut BTreeMap<String, LocalUse>);

impl Visit for UseCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        // Verbatim JavaScript may name anything, so nothing in this function can be split.
        if matches!(stmt, Stmt::Raw(_)) {
            for use_ in self.0.values_mut() {
                use_.mark_opaque();
            }
            return;
        }
        if let Stmt::TryCatch {
            body,
            binding,
            handler,
        } = stmt
        {
            if let Some(use_) = self.0.get_mut(binding) {
                use_.mark_opaque();
            }
            self.visit_stmts(body);
            self.visit_stmts(handler);
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(use_) = self.0.get_mut(name) {
                    use_.mark_opaque();
                }
            }
            // One named field of an object local, which a split turns into one local of its own.
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(obj_use) = use_.as_object_mut() {
                            obj_use.fields.insert(key.clone());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            // One constant integer element of a fixed-length array local.
            Expr::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = use_.as_array_mut() {
                                arr_use.indices.insert(k);
                            }
                            return;
                        }
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Call(callee, args) => {
                if let Some((left, right)) = pointer_eq_args(callee, args) {
                    if self.0.contains_key(left) && self.0.contains_key(right) {
                        for (name, peer) in [(left, right), (right, left)] {
                            if let Some(use_) = self.0.get_mut(name) {
                                if let Some(obj_use) = use_.as_object_mut() {
                                    obj_use.fields.extend(
                                        [crate::ptr::BUF, crate::ptr::OFF, crate::ptr::SCALE]
                                            .into_iter()
                                            .map(str::to_owned),
                                    );
                                    obj_use.pointer_eq.insert(peer.to_owned());
                                }
                            }
                        }
                        return;
                    }
                }
                walk_expr(self, expr);
            }
            // A previous split spells the field writes as a comma expression. Recognize a nested
            // whole-local assignment too, so a JIR-only bounded retry can peel the next product
            // layer without changing the one-round policy used while building the sysroot.
            Expr::Assign(target, value) => {
                if collect_whole_assignment(target, value, self.0) {
                    return;
                }
                note_field_store(target, self.0);
                walk_expr(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                note_field_store(target, self.0);
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                // A parameter of the same name shadows the local, so the body says nothing about it.
                for param in params {
                    if let Some(use_) = self.0.get_mut(param) {
                        use_.mark_opaque();
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Raw(_) => {
                for use_ in self.0.values_mut() {
                    use_.mark_opaque();
                }
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(name) => {
                if let Some(use_) = self.0.get_mut(name) {
                    use_.mark_opaque();
                }
            }
            AssignTarget::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(obj_use) = use_.as_object_mut() {
                            obj_use.fields.insert(key.clone());
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(use_) = self.0.get_mut(name) {
                        if let Some(k) = const_array_index(idx) {
                            if let Some(arr_use) = use_.as_array_mut() {
                                arr_use.indices.insert(k);
                            }
                            return;
                        }
                    }
                }
                walk_assign_target(self, target);
            }
        }
    }
}

fn collect_stmts(stmts: &[Stmt], uses: &mut BTreeMap<String, LocalUse>) {
    UseCollector(uses).visit_stmts(stmts);
    for name in collect_try_catch_opaque(stmts) {
        if let Some(use_) = uses.get_mut(&name) {
            use_.mark_opaque();
        }
    }
}

fn collect_expr(expr: &Expr, uses: &mut BTreeMap<String, LocalUse>) {
    UseCollector(uses).visit_expr(expr);
}

/// Records that `target`, the left-hand side of an assignment, changes one field/element of a
/// local in place. A store into a field's own object (`local.field.inner = ...` or
/// `local[0][1] = ...`) is not one: every lane copy still names that inner object.
fn note_field_store(target: &AssignTarget, uses: &mut BTreeMap<String, LocalUse>) {
    match target {
        AssignTarget::Member(object, prop) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(use_) = uses.get_mut(name) {
                    if let Some(obj) = use_.as_object_mut() {
                        obj.field_store.record(prop == crate::ptr::BUF);
                    }
                }
            }
        }
        AssignTarget::Index(object, idx) => {
            if let Expr::Ident(name) = object.as_ref() {
                if let Some(use_) = uses.get_mut(name) {
                    if const_array_index(idx).is_some() {
                        if let Some(arr) = use_.as_array_mut() {
                            arr.stores_elem = true;
                        }
                    } else {
                        use_.mark_opaque();
                    }
                }
            }
        }
        AssignTarget::Ident(_) => {}
    }
}

/// Records an object/array construction or whole-local copy that a split can rewrite.
fn collect_whole_assignment(
    target: &AssignTarget,
    value: &Expr,
    uses: &mut BTreeMap<String, LocalUse>,
) -> bool {
    let AssignTarget::Ident(name) = target else {
        return false;
    };
    if !uses.contains_key(name) {
        return false;
    }
    match value {
        Expr::Object(entries) => {
            let mentions_self = entries.iter().any(|(_, value)| mentions(value, name));
            if let Some(use_) = uses.get_mut(name) {
                if mentions_self
                    && !entries
                        .iter()
                        .all(|(field, value)| reads_only_own_field(value, name, field))
                {
                    use_.mark_opaque();
                } else if let Some(obj) = use_.as_object_mut() {
                    obj.self_update |= mentions_self;
                    obj.written
                        .push(entries.iter().map(|(key, _)| key.clone()).collect());
                    if let Some((_, buf_val)) =
                        entries.iter().find(|(key, _)| key == crate::ptr::BUF)
                    {
                        obj.written_bufs.push(classify_buf_source(buf_val));
                    }
                }
            }
            for (_, value) in entries {
                collect_expr(value, uses);
            }
            true
        }
        Expr::Array(elems)
            if !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread) =>
        {
            let mentions_self = elems.iter().any(|elem| mentions(elem.expr(), name));
            if let Some(use_) = uses.get_mut(name) {
                if mentions_self
                    && !elems
                        .iter()
                        .enumerate()
                        .all(|(idx, elem)| reads_only_own_index(elem.expr(), name, idx))
                {
                    use_.mark_opaque();
                } else if let Some(arr) = use_.as_array_mut() {
                    arr.self_update |= mentions_self;
                    arr.written_lens.push(elems.len());
                }
            }
            for elem in elems {
                collect_expr(elem.expr(), uses);
            }
            true
        }
        Expr::Ident(source) if uses.contains_key(source) => {
            if let Some(use_) = uses.get_mut(name) {
                use_.copies.insert(source.clone());
            }
            true
        }
        _ => false,
    }
}

/// Whether every read of `name` in `expr` is `name.field` for this assignment's own `field`.
///
/// Such an update remains correct when object replacement becomes one lane write at a time:
/// each right-hand side reads only the lane it is about to replace. Cross-field reads, delayed
/// closure reads, and assignments remain conservative refusals.
fn reads_only_own_field(expr: &Expr, name: &str, field: &str) -> bool {
    struct Check<'a> {
        name: &'a str,
        field: &'a str,
        ok: bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Ident(candidate) => {
                    if candidate == self.name {
                        self.ok = false;
                    }
                }
                Expr::Member(object, key) if matches!(object.as_ref(), Expr::Ident(candidate) if candidate == self.name) => {
                    if key != self.field {
                        self.ok = false;
                    }
                }
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Arrow(..) | Expr::Raw(_) => {
                    if mentions(expr, self.name) {
                        self.ok = false;
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        name,
        field,
        ok: true,
    };
    c.visit_expr(expr);
    c.ok
}

/// Whether every read of `name` in `expr` is `name[index]` for this assignment's own `index`.
fn reads_only_own_index(expr: &Expr, name: &str, index: usize) -> bool {
    struct Check<'a> {
        name: &'a str,
        index: usize,
        ok: bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Ident(candidate) => {
                    if candidate == self.name {
                        self.ok = false;
                    }
                }
                Expr::Index(object, key) if matches!(object.as_ref(), Expr::Ident(candidate) if candidate == self.name) => {
                    if const_array_index(key) != Some(self.index) {
                        self.ok = false;
                    }
                }
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::Arrow(..) | Expr::Raw(_) => {
                    if mentions(expr, self.name) {
                        self.ok = false;
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        name,
        index,
        ok: true,
    };
    c.visit_expr(expr);
    c.ok
}

/// The two local operands of a runtime pointer equality call.
fn pointer_eq_args<'a>(callee: &'a Expr, args: &'a [ArgOrElem]) -> Option<(&'a str, &'a str)> {
    let Expr::Member(object, method) = callee else {
        return None;
    };
    if method != "ptr_eq" || !matches!(object.as_ref(), Expr::Ident(runtime) if runtime == "__rt") {
        return None;
    }
    let [ArgOrElem::Value(Expr::Ident(left)), ArgOrElem::Value(Expr::Ident(right))] = args else {
        return None;
    };
    Some((left, right))
}

/// Whether `expr` mentions `name` at all.
fn mentions(expr: &Expr, name: &str) -> bool {
    struct Finder<'a> {
        name: &'a str,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(candidate) = expr {
                if candidate == self.name {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(candidate) = target {
                if candidate == self.name {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut finder = Finder { name, found: false };
    finder.visit_expr(expr);
    finder.found
}

enum SplitShape {
    Object(Vec<(String, String)>),
    Array(Vec<String>),
}

impl SplitShape {
    fn scalar_decls(&self) -> Vec<(String, Option<Expr>)> {
        match self {
            Self::Object(fields) => fields
                .iter()
                .map(|(_, scalar)| (scalar.clone(), None))
                .collect(),
            Self::Array(scalars) => scalars
                .iter()
                .map(|scalar| (scalar.clone(), None))
                .collect(),
        }
    }
}

type Split = BTreeMap<String, SplitShape>;

struct SplitApplier<'a>(&'a Split);

impl VisitMut for SplitApplier<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(name, _) => {
                if let Some(shape) = self.0.get(name) {
                    *stmt = Stmt::Lets(shape.scalar_decls());
                } else {
                    walk_stmt_mut(self, stmt);
                }
            }
            Stmt::Lets(declarations) => {
                let expanded = std::mem::take(declarations)
                    .into_iter()
                    .flat_map(|(name, init)| match self.0.get(&name) {
                        Some(shape) => shape.scalar_decls(),
                        None => {
                            let init = init.map(|mut init| {
                                self.visit_expr_mut(&mut init);
                                init
                            });
                            vec![(name, init)]
                        }
                    })
                    .collect();
                *declarations = expanded;
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.0.get(name) {
                        let scalar = fields
                            .iter()
                            .find(|(field, _)| *field == *key)
                            .map(|(_, scalar)| scalar.clone())
                            .expect("every field read was included in the split shape");
                        *expr = jsast::id(scalar);
                        return;
                    }
                }
                self.visit_expr_mut(obj);
            }
            Expr::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Array(scalars)) = self.0.get(name) {
                        let k = const_array_index(idx)
                            .expect("every array index read was validated in split_shapes");
                        *expr = jsast::id(scalars[k].clone());
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
            Expr::Call(callee, args) => {
                if let Some((left, right)) = pointer_eq_args(callee, args) {
                    if matches!(self.0.get(left), Some(SplitShape::Object(_)))
                        && matches!(self.0.get(right), Some(SplitShape::Object(_)))
                    {
                        *expr = [crate::ptr::BUF, crate::ptr::OFF, crate::ptr::SCALE]
                            .into_iter()
                            .map(|field| {
                                jsast::binary(
                                    BinOp::StrictEq,
                                    split_field_expr(left, field, self.0),
                                    split_field_expr(right, field, self.0),
                                )
                            })
                            .reduce(|left, right| jsast::binary(BinOp::And, left, right))
                            .expect("pointer equality has fields");
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
            Expr::Assign(target, value) => {
                if let Some(writes) = split_assignment(target, value, self.0) {
                    *expr = writes;
                    return;
                }
                walk_expr_mut(self, expr);
            }
            _ => walk_expr_mut(self, expr),
        }
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.0.get(name) {
                        let scalar = fields
                            .iter()
                            .find(|(field, _)| *field == *key)
                            .map(|(_, scalar)| scalar.clone())
                            .expect("every field read was included in the split shape");
                        *target = AssignTarget::ident(scalar);
                        return;
                    }
                }
                self.visit_expr_mut(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Array(scalars)) = self.0.get(name) {
                        let k = const_array_index(idx)
                            .expect("every array index read was validated in split_shapes");
                        *target = AssignTarget::ident(scalars[k].clone());
                        return;
                    }
                }
                walk_assign_target_mut(self, target);
            }
            AssignTarget::Ident(_) => {}
        }
    }
}

fn apply_expr(mut expr: Expr, split: &Split) -> Expr {
    SplitApplier(split).visit_expr_mut(&mut expr);
    expr
}

/// One field lane of a split object local.
fn split_field_expr(name: &str, field: &str, split: &Split) -> Expr {
    match split.get(name) {
        Some(SplitShape::Object(fields)) => fields
            .iter()
            .find(|(candidate, _)| candidate == field)
            .map(|(_, scalar)| jsast::id(scalar.clone()))
            .unwrap_or_else(jsast::undefined),
        _ => jsast::undefined(),
    }
}

/// Rewrites `local = { ... }`, `local = [...]`, and `local = other` as lane assignments.
fn split_assignment(target: &AssignTarget, value: &Expr, split: &Split) -> Option<Expr> {
    let AssignTarget::Ident(name) = target else {
        return None;
    };
    let shape = split.get(name)?;
    let mut writes = Vec::new();
    match (shape, value) {
        (SplitShape::Object(fields), Expr::Object(entries)) => {
            for (key, value) in entries {
                let scalar = fields
                    .iter()
                    .find(|(field, _)| field == key)
                    .map(|(_, scalar)| scalar)
                    .expect("every written field was included in the split shape");
                writes.push(jsast::assign(
                    AssignTarget::ident(scalar.clone()),
                    apply_expr(value.clone(), split),
                ));
            }
            for (field, scalar) in fields {
                if !entries.iter().any(|(key, _)| key == field) {
                    writes.push(jsast::assign(
                        AssignTarget::ident(scalar.clone()),
                        jsast::undefined(),
                    ));
                }
            }
        }
        (SplitShape::Object(fields), Expr::Ident(source)) => {
            for (field, scalar) in fields {
                let value = if matches!(split.get(source), Some(SplitShape::Object(_))) {
                    split_field_expr(source, field, split)
                } else {
                    jsast::member(jsast::id(source.clone()), field.clone())
                };
                writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), value));
            }
        }
        (SplitShape::Array(scalars), Expr::Array(elems)) => {
            debug_assert_eq!(scalars.len(), elems.len());
            for (scalar, elem) in scalars.iter().zip(elems) {
                writes.push(jsast::assign(
                    AssignTarget::ident(scalar.clone()),
                    apply_expr(elem.expr().clone(), split),
                ));
            }
        }
        (SplitShape::Array(scalars), Expr::Ident(source)) => {
            for (idx, scalar) in scalars.iter().enumerate() {
                let value = match split.get(source) {
                    Some(SplitShape::Array(src_scalars)) => jsast::id(src_scalars[idx].clone()),
                    _ => jsast::index(jsast::id(source.clone()), jsast::num(idx as f64)),
                };
                writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), value));
            }
        }
        _ => return None,
    }
    if writes.len() == 1 {
        Some(writes.pop().expect("single lane write"))
    } else {
        Some(Expr::Seq(writes))
    }
}

// -------------------------------------------------------------------------------------------
// `pod_init_slot` Copy-struct swap scalarization
// -------------------------------------------------------------------------------------------

fn is_single_slot_array_init(expr: &Expr) -> bool {
    match expr {
        Expr::Array(elems) => {
            elems.is_empty() || matches!(elems.as_slice(), [ArgOrElem::Value(Expr::Undefined)])
        }
        Expr::New(callee, args) => {
            matches!(callee.as_ref(), Expr::Ident(name) if name == "Array")
                && matches!(args.as_slice(), [ArgOrElem::Value(Expr::Num(n))] if *n == 1.0)
        }
        _ => false,
    }
}

fn is_pure_literal_dag(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Array(items) => items
            .iter()
            .all(|item| item.as_value().is_some_and(is_pure_literal_dag)),
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_pure_literal_dag(v)),
        _ => false,
    }
}

/// Matches `__rt.pod_init_slot({ $b: arr, $o: 0 }, <pure_dag>)` and returns `arr`.
fn match_pod_init_slot_call(expr: &Expr) -> Option<&str> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let Expr::Member(ns, method) = callee.as_ref() else {
        return None;
    };
    if method != "pod_init_slot" || !matches!(ns.as_ref(), Expr::Ident(rt) if rt == "__rt") {
        return None;
    }
    let [ArgOrElem::Value(slot_arg), ArgOrElem::Value(dag_arg)] = args.as_slice() else {
        return None;
    };
    if !is_pure_literal_dag(dag_arg) {
        return None;
    }
    let Expr::Object(entries) = slot_arg else {
        return None;
    };
    if entries.len() != 2 {
        return None;
    }
    let mut arr_name = None;
    let mut zero_off = false;
    for (key, val) in entries {
        if key == crate::ptr::BUF {
            if let Expr::Ident(name) = val {
                arr_name = Some(name.as_str());
            }
        } else if key == crate::ptr::OFF && matches!(val, Expr::Num(n) if *n == 0.0) {
            zero_off = true;
        }
    }
    if zero_off {
        arr_name
    } else {
        None
    }
}

/// Matches `p.$b[p.$o]` on an index pair `(obj, idx)` and returns `p`.
fn match_slot_deref_parts<'a>(obj: &'a Expr, idx: &'a Expr) -> Option<&'a str> {
    let (Expr::Member(b_root, b_prop), Expr::Member(o_root, o_prop)) = (obj, idx) else {
        return None;
    };
    if b_prop != crate::ptr::BUF || o_prop != crate::ptr::OFF {
        return None;
    }
    match (b_root.as_ref(), o_root.as_ref()) {
        (Expr::Ident(a), Expr::Ident(b)) if a == b => Some(a.as_str()),
        _ => None,
    }
}

/// Matches `p.$b[p.$o]` and returns `p`.
fn match_slot_deref(expr: &Expr) -> Option<&str> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    match_slot_deref_parts(obj, idx)
}

/// Matches `p.$b[p.$o]` on an [`AssignTarget`] and returns `p`.
fn match_slot_deref_target(target: &AssignTarget) -> Option<&str> {
    let AssignTarget::Index(obj, idx) = target else {
        return None;
    };
    match_slot_deref_parts(obj, idx)
}

/// Matches `arr[0]` on an index pair `(obj, idx)` and returns `arr`.
fn match_index_zero_parts<'a>(obj: &'a Expr, idx: &'a Expr) -> Option<&'a str> {
    if !matches!(idx, Expr::Num(n) if *n == 0.0) {
        return None;
    }
    match obj {
        Expr::Ident(name) => Some(name.as_str()),
        _ => None,
    }
}

/// Matches `arr[0]` and returns `arr`.
fn match_index_zero(expr: &Expr) -> Option<&str> {
    let Expr::Index(obj, idx) = expr else {
        return None;
    };
    match_index_zero_parts(obj, idx)
}

/// Matches `arr[0]` on an [`AssignTarget`] and returns `arr`.
fn match_index_zero_target(target: &AssignTarget) -> Option<&str> {
    let AssignTarget::Index(obj, idx) = target else {
        return None;
    };
    match_index_zero_parts(obj, idx)
}

fn is_definitely_defined(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Object(_)
            | Expr::Array(_)
            | Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::New(..)
    )
}

fn is_slot_target_for(
    target: &AssignTarget,
    arr: &str,
    wrappers: &BTreeMap<String, String>,
) -> bool {
    if match_index_zero_target(target) == Some(arr) {
        return true;
    }
    match_slot_deref_target(target)
        .is_some_and(|p| wrappers.get(p).map(String::as_str) == Some(arr))
}

fn expr_mentions_slot_family(expr: &Expr, arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    struct Finder<'a> {
        arr: &'a str,
        wrappers: &'a BTreeMap<String, String>,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(n) = expr {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(n) = target {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut f = Finder {
        arr,
        wrappers,
        found: false,
    };
    f.visit_expr(expr);
    f.found
}

fn stmt_mentions_slot_family(stmt: &Stmt, arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    struct Finder<'a> {
        arr: &'a str,
        wrappers: &'a BTreeMap<String, String>,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(n) = expr {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(n) = target {
                if n == self.arr || self.wrappers.get(n).map(String::as_str) == Some(self.arr) {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut f = Finder {
        arr,
        wrappers,
        found: false,
    };
    f.visit_stmt(stmt);
    f.found
}

/// Checks whether a straight-line suffix `tail` unconditionally overwrites `arr` (`arr[0] = rhs` or
/// `p.$b[p.$o] = rhs` with `rhs` not mentioning `arr` or its wrappers) before any read of `arr` or
/// any control-flow statement.
fn overwritten_before_read(tail: &[Stmt], arr: &str, wrappers: &BTreeMap<String, String>) -> bool {
    for stmt in tail {
        match stmt {
            Stmt::Comment(_) | Stmt::Loc(_) => continue,
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let AssignTarget::Ident(p) = lhs {
                    if wrappers.get(p).map(String::as_str) == Some(arr)
                        && match_pod_init_slot_call(rhs) == Some(arr)
                    {
                        continue;
                    }
                }
                if is_slot_target_for(lhs, arr, wrappers) {
                    return !expr_mentions_slot_family(rhs, arr, wrappers);
                }
                if stmt_mentions_slot_family(stmt, arr, wrappers) {
                    return false;
                }
            }
            Stmt::ExprStmt(_) => {
                if stmt_mentions_slot_family(stmt, arr, wrappers) {
                    return false;
                }
            }
            Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => {
                if expr_mentions_slot_family(init, arr, wrappers) {
                    return false;
                }
            }
            Stmt::Let(_, None) => {}
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(init) = init {
                        if expr_mentions_slot_family(init, arr, wrappers) {
                            return false;
                        }
                    }
                }
            }
            _ => return false,
        }
    }
    false
}

/// Verifies every `pod_init_slot` call on surviving candidate arrays is provably a no-op because
/// the slot is either already definitely non-`undefined` or unconditionally overwritten before any
/// read in the same straight-line block. Marks any candidate that fails verification in `bad`.
fn verify_pod_inits_in_stmts(
    stmts: &[Stmt],
    candidates: &BTreeSet<String>,
    wrappers: &BTreeMap<String, String>,
    bad: &mut BTreeSet<String>,
) {
    let mut defined: BTreeSet<String> = BTreeSet::new();
    for (idx, stmt) in stmts.iter().enumerate() {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let AssignTarget::Ident(p) = lhs {
                    if let Some(arr) = wrappers.get(p) {
                        if candidates.contains(arr)
                            && !bad.contains(arr)
                            && match_pod_init_slot_call(rhs) == Some(arr.as_str())
                        {
                            if !defined.contains(arr)
                                && !overwritten_before_read(&stmts[idx + 1..], arr, wrappers)
                            {
                                bad.insert(arr.clone());
                            }
                            continue;
                        }
                    }
                }
                for arr in candidates {
                    if bad.contains(arr) {
                        continue;
                    }
                    if is_slot_target_for(lhs, arr, wrappers) {
                        if is_definitely_defined(rhs) {
                            defined.insert(arr.clone());
                        } else {
                            defined.remove(arr);
                        }
                    }
                }
            }
            Stmt::If(_, then_b, else_b) => {
                verify_pod_inits_in_stmts(then_b, candidates, wrappers, bad);
                if let Some(eb) = else_b {
                    verify_pod_inits_in_stmts(eb, candidates, wrappers, bad);
                }
                defined.retain(|arr| {
                    !then_b
                        .iter()
                        .any(|s| stmt_mentions_slot_family(s, arr, wrappers))
                        && !else_b.as_ref().is_some_and(|eb| {
                            eb.iter()
                                .any(|s| stmt_mentions_slot_family(s, arr, wrappers))
                        })
                });
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    verify_pod_inits_in_stmts(c.body(), candidates, wrappers, bad);
                }
                defined.retain(|arr| {
                    !cases.iter().any(|c| {
                        c.body()
                            .iter()
                            .any(|s| stmt_mentions_slot_family(s, arr, wrappers))
                    })
                });
            }
            Stmt::While(_, body) | Stmt::LoopForever(body) => {
                verify_pod_inits_in_stmts(body, candidates, wrappers, bad);
                defined.retain(|arr| {
                    !body
                        .iter()
                        .any(|s| stmt_mentions_slot_family(s, arr, wrappers))
                });
            }
            Stmt::Block(inner) => {
                verify_pod_inits_in_stmts(inner, candidates, wrappers, bad);
                defined.retain(|arr| {
                    !inner
                        .iter()
                        .any(|s| stmt_mentions_slot_family(s, arr, wrappers))
                });
            }
            Stmt::Labeled(_, inner) => {
                verify_pod_inits_in_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    candidates,
                    wrappers,
                    bad,
                );
                defined.retain(|arr| !stmt_mentions_slot_family(inner, arr, wrappers));
            }
            Stmt::TryCatch { body, handler, .. } => {
                verify_pod_inits_in_stmts(body, candidates, wrappers, bad);
                verify_pod_inits_in_stmts(handler, candidates, wrappers, bad);
                defined.clear();
            }
            _ => {}
        }
    }
}

/// Lexical nesting position while scanning a function body.
///
/// Replaces correlated `(top_level: bool, in_closure: bool)` pairs so the impossible
/// `(top_level: true, in_closure: true)` state is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScanScope {
    /// Directly in the outer function's top-level statement list.
    TopLevel,
    /// Inside a control-flow block or expression within the outer function (not a nested closure).
    NestedBlock,
    /// Inside a nested `function` declaration or arrow function.
    Closure,
}

impl ScanScope {
    const fn is_top_level(self) -> bool {
        matches!(self, Self::TopLevel)
    }

    const fn is_closure(self) -> bool {
        matches!(self, Self::Closure)
    }

    const fn enter_block(self) -> Self {
        match self {
            Self::TopLevel | Self::NestedBlock => Self::NestedBlock,
            Self::Closure => Self::Closure,
        }
    }
}

/// Scalarizes non-escaping 1-element local slot arrays (`let bg = []` / `[void 0]` / `new Array(1)`)
/// whose only uses are `bg[0]` and `tmp = __rt.pod_init_slot({$b: bg, $o: 0}, dag)` where `tmp` is
/// only used as `tmp.$b[tmp.$o]` and every `pod_init_slot`'s zero-initialization is unobservable.
///
/// This eliminates all temporary slot/DAG/struct allocations in Copy-struct `slice::swap` loops
struct PodSlotScan<'a> {
    arrs: &'a BTreeSet<String>,
    wrappers: &'a BTreeSet<String>,
    bad_arrs: BTreeSet<String>,
    bad_wrappers: BTreeSet<String>,
    wrapper_target: BTreeMap<String, String>,
    has_pod_init: BTreeSet<String>,
    scope: ScanScope,
    saw_raw: bool,
}

impl PodSlotScan<'_> {
    fn mark_bad(&mut self, n: &str) {
        if self.arrs.contains(n) {
            self.bad_arrs.insert(n.to_owned());
        }
        if self.wrappers.contains(n) {
            self.bad_wrappers.insert(n.to_owned());
        }
    }
}

impl Visit for PodSlotScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Raw(_) => {
                self.saw_raw = true;
            }
            Stmt::Let(n, init) => {
                if !self.scope.is_top_level() {
                    self.mark_bad(n);
                }
                if let Some(init) = init {
                    if !(self.scope.is_top_level() && self.arrs.contains(n)) {
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if !self.scope.is_top_level() {
                        self.mark_bad(n);
                    }
                    if let Some(init) = init {
                        if !(self.scope.is_top_level() && self.arrs.contains(n)) {
                            self.visit_expr(init);
                        }
                    }
                }
            }
            Stmt::Const(n, init) => {
                self.mark_bad(n);
                self.visit_expr(init);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.mark_bad(name);
                for p in params {
                    self.mark_bad(p);
                }
                let prev = self.scope;
                self.scope = ScanScope::Closure;
                self.visit_stmts(body);
                self.scope = prev;
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if !self.scope.is_closure() => {
                if let (AssignTarget::Ident(p), Some(arr)) = (lhs, match_pod_init_slot_call(rhs)) {
                    if self.wrappers.contains(p) && self.arrs.contains(arr) {
                        match self.wrapper_target.get(p) {
                            None => {
                                self.wrapper_target.insert(p.clone(), arr.to_owned());
                            }
                            Some(prev) if prev == arr => {}
                            Some(prev) => {
                                let prev = prev.clone();
                                self.bad_wrappers.insert(p.clone());
                                self.bad_arrs.insert(prev);
                                self.bad_arrs.insert(arr.to_owned());
                            }
                        }
                        self.has_pod_init.insert(arr.to_owned());
                        return;
                    }
                }
                let prev = self.scope;
                self.scope = prev.enter_block();
                self.visit_assign_target(lhs);
                self.visit_expr(rhs);
                self.scope = prev;
            }
            _ => {
                let prev = self.scope;
                self.scope = prev.enter_block();
                walk_stmt(self, stmt);
                self.scope = prev;
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Raw(_) => {
                self.saw_raw = true;
            }
            Expr::Ident(n) => {
                self.mark_bad(n);
            }
            Expr::Index(..) if !self.scope.is_closure() => {
                if let Some(arr) = match_index_zero(expr) {
                    if self.arrs.contains(arr) {
                        return;
                    }
                }
                if let Some(p) = match_slot_deref(expr) {
                    if self.wrappers.contains(p) {
                        return;
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    self.mark_bad(p);
                }
                let prev = self.scope;
                self.scope = ScanScope::Closure;
                walk_expr(self, expr);
                self.scope = prev;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        match target {
            AssignTarget::Ident(n) => self.mark_bad(n),
            AssignTarget::Index(..) if !self.scope.is_closure() => {
                if let Some(arr) = match_index_zero_target(target) {
                    if self.arrs.contains(arr) {
                        return;
                    }
                }
                if let Some(p) = match_slot_deref_target(target) {
                    if self.wrappers.contains(p) {
                        return;
                    }
                }
                walk_assign_target(self, target);
            }
            _ => walk_assign_target(self, target),
        }
    }
}

struct PodSlotRewriter<'a> {
    arr_to_scalar: &'a BTreeMap<String, String>,
    wrappers: &'a BTreeMap<String, String>,
}

impl PodSlotRewriter<'_> {
    fn rewrite_block(&mut self, stmts: &mut Vec<Stmt>) {
        let mut out = Vec::with_capacity(stmts.len());
        let old = std::mem::take(stmts);
        for (idx, mut stmt) in old.iter().cloned().enumerate() {
            if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmt {
                if let AssignTarget::Ident(p) = lhs {
                    if let Some(arr) = self.wrappers.get(p) {
                        if match_pod_init_slot_call(rhs) == Some(arr.as_str()) {
                            continue;
                        }
                    }
                }
                if matches!(rhs.as_ref(), Expr::Undefined) {
                    if let Some(arr) = match_index_zero_target(lhs) {
                        if self.arr_to_scalar.contains_key(arr)
                            && overwritten_before_read(&old[idx + 1..], arr, self.wrappers)
                        {
                            continue;
                        }
                    }
                }
            }
            self.visit_stmt_mut(&mut stmt);
            out.push(stmt);
        }
        *stmts = out;
    }
}

impl VisitMut for PodSlotRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        self.rewrite_block(stmts);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(n, init) => {
                if let Some(scalar) = self.arr_to_scalar.get(n) {
                    *n = scalar.clone();
                    *init = None;
                    return;
                }
                walk_stmt_mut(self, stmt);
            }
            Stmt::Lets(decls) => {
                let mut out = Vec::with_capacity(decls.len());
                for (n, init) in std::mem::take(decls) {
                    if let Some(scalar) = self.arr_to_scalar.get(&n) {
                        out.push((scalar.clone(), None));
                    } else if self.wrappers.contains_key(&n) {
                        continue;
                    } else {
                        let init = init.map(|mut e| {
                            self.visit_expr_mut(&mut e);
                            e
                        });
                        out.push((n, init));
                    }
                }
                *decls = out;
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Some(arr) = match_index_zero(expr) {
            if let Some(scalar) = self.arr_to_scalar.get(arr) {
                *expr = jsast::id(scalar.clone());
                return;
            }
        }
        if let Some(p) = match_slot_deref(expr) {
            if let Some(arr) = self.wrappers.get(p) {
                if let Some(scalar) = self.arr_to_scalar.get(arr) {
                    *expr = jsast::id(scalar.clone());
                    return;
                }
            }
        }
        walk_expr_mut(self, expr);
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        if let Some(arr) = match_index_zero_target(target) {
            if let Some(scalar) = self.arr_to_scalar.get(arr) {
                *target = AssignTarget::ident(scalar.clone());
                return;
            }
        }
        if let Some(p) = match_slot_deref_target(target) {
            if let Some(arr) = self.wrappers.get(p) {
                if let Some(scalar) = self.arr_to_scalar.get(arr) {
                    *target = AssignTarget::ident(scalar.clone());
                    return;
                }
            }
        }
        walk_assign_target_mut(self, target);
    }
}

/// (e.g. `d3-hierarchy` Fisher-Yates shuffle) and exposes the resulting scalar `bg$0` to subsequent
/// `split_locals` rounds.
fn scalarize_pod_init_slots_in_place(decl: &mut Stmt, snapshot: &mut SnapshotSink) -> bool {
    let Stmt::FunctionDecl { name, params, body } = decl else {
        return false;
    };
    let try_opaque = collect_try_catch_opaque(body);
    let mut candidate_arrs: BTreeSet<String> = BTreeSet::new();
    let mut candidate_wrappers: BTreeSet<String> = BTreeSet::new();
    for stmt in body.iter() {
        match stmt {
            Stmt::Let(n, Some(init))
                if !params.contains(n)
                    && !try_opaque.contains(n)
                    && is_single_slot_array_init(init) =>
            {
                candidate_arrs.insert(n.clone());
            }
            Stmt::Let(n, None) if !params.contains(n) && !try_opaque.contains(n) => {
                candidate_wrappers.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if params.contains(n) || try_opaque.contains(n) {
                        continue;
                    }
                    match init {
                        Some(init) if is_single_slot_array_init(init) => {
                            candidate_arrs.insert(n.clone());
                        }
                        None => {
                            candidate_wrappers.insert(n.clone());
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if candidate_arrs.is_empty() || candidate_wrappers.is_empty() {
        return false;
    }

    let mut scan = PodSlotScan {
        arrs: &candidate_arrs,
        wrappers: &candidate_wrappers,
        bad_arrs: BTreeSet::new(),
        bad_wrappers: BTreeSet::new(),
        wrapper_target: BTreeMap::new(),
        has_pod_init: BTreeSet::new(),
        scope: ScanScope::TopLevel,
        saw_raw: false,
    };
    scan.visit_stmts(body);
    if scan.saw_raw {
        return false;
    }
    for (p, arr) in &scan.wrapper_target {
        if scan.bad_wrappers.contains(p) {
            scan.bad_arrs.insert(arr.clone());
        }
    }
    let mut surviving: BTreeSet<String> = scan
        .has_pod_init
        .into_iter()
        .filter(|arr| !scan.bad_arrs.contains(arr))
        .collect();
    if surviving.is_empty() {
        return false;
    }

    let mut init_bad = BTreeSet::new();
    verify_pod_inits_in_stmts(body, &surviving, &scan.wrapper_target, &mut init_bad);
    surviving.retain(|arr| !init_bad.contains(arr));
    if surviving.is_empty() {
        return false;
    }

    snapshot.capture_fn(name, params, body);

    let mut allocated = identifiers(body);
    allocated.extend(params.iter().cloned());
    let mut arr_to_scalar: BTreeMap<String, String> = BTreeMap::new();
    for arr in &surviving {
        let mut scalar = format!("{arr}$0");
        while allocated.contains(&scalar) {
            scalar.push('$');
        }
        allocated.insert(scalar.clone());
        arr_to_scalar.insert(arr.clone(), scalar);
    }
    let active_wrappers: BTreeMap<String, String> = scan
        .wrapper_target
        .into_iter()
        .filter(|(_, arr)| surviving.contains(arr))
        .collect();

    PodSlotRewriter {
        arr_to_scalar: &arr_to_scalar,
        wrappers: &active_wrappers,
    }
    .rewrite_block(body);
    true
}

// -------------------------------------------------------------------------------------------
// Cold-panic / branch-local boxed-cell (`let x = [];`) allocation sinking
// -------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum BlockStep {
    IfThen(usize),
    IfElse(usize),
    SwitchCase(usize, usize),
    Block(usize),
    LabeledBlock(usize),
    WhileBody(usize),
    LoopBody(usize),
}

fn stmt_mentions_ident(stmt: &Stmt, target: &str) -> bool {
    struct Finder<'a> {
        target: &'a str,
        found: bool,
    }
    impl Visit for Finder<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Ident(n) = expr {
                if n == self.target {
                    self.found = true;
                }
                return;
            }
            walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.found {
                return;
            }
            if let AssignTarget::Ident(n) = target {
                if n == self.target {
                    self.found = true;
                }
                return;
            }
            walk_assign_target(self, target);
        }
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut f = Finder {
        target,
        found: false,
    };
    f.visit_stmt(stmt);
    f.found
}

/// Whether executing `stmts` unconditionally diverges (`throw` or `return`) with no fallthrough,
/// `break`, or `continue`.
fn block_always_diverges(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Throw(_) | Stmt::Return(_) => return true,
            Stmt::Break(_) | Stmt::Continue(_) => return false,
            Stmt::If(_, then_b, Some(else_b)) => {
                if block_always_diverges(then_b) && block_always_diverges(else_b) {
                    return true;
                }
            }
            Stmt::Block(inner) if block_always_diverges(inner) => return true,
            _ => {}
        }
    }
    false
}

struct BlockPos {
    path: Vec<BlockStep>,
    index: usize,
}

/// Result of locating the deepest enclosing block containing every non-declaration mention of a
/// boxed-array local.
enum EnclosingBlock {
    /// Every mention lies inside a straight-line descendant block without crossing any loop.
    StraightLine(BlockPos),
    /// The deepest enclosing block lies inside at least one loop; `pre_loop` holds the outermost
    /// non-root block immediately before entering the first loop, if one exists.
    InLoop {
        deepest: BlockPos,
        pre_loop: Option<BlockPos>,
    },
}

/// Action chosen for a prelude `let x = [];` boxed-array initializer.
enum InitSink {
    /// Zero non-declaration mentions: strip the dead `= []` initializer.
    DropDeadInit,
    /// Move the initializer into the chosen target block immediately before `index` (or fold with
    /// an immediate `x[0] = v` store there).
    MoveTo(BlockPos),
}

/// Finds the deepest enclosing `Vec<Stmt>` path containing every non-declaration mention of `var`.
fn find_deepest_enclosing_block(
    stmts: &[Stmt],
    var: &str,
    skip_top_decls: bool,
) -> Option<EnclosingBlock> {
    let mut path = Vec::new();
    let mut cur = stmts;
    let mut crossed_loop = false;
    let mut pre_loop: Option<BlockPos> = None;
    let mut top = skip_top_decls;
    let finish =
        |path: Vec<BlockStep>, index: usize, crossed_loop: bool, pre_loop: Option<BlockPos>| {
            let pos = BlockPos { path, index };
            if crossed_loop {
                EnclosingBlock::InLoop {
                    deepest: pos,
                    pre_loop,
                }
            } else {
                EnclosingBlock::StraightLine(pos)
            }
        };
    loop {
        let mut hit_indices = Vec::new();
        for (idx, stmt) in cur.iter().enumerate() {
            if top && matches!(stmt, Stmt::Let(_, _) | Stmt::Lets(_)) {
                let mut other_mention = false;
                match stmt {
                    Stmt::Let(n, Some(init)) if n != var => {
                        other_mention = mentions(init, var);
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if n != var {
                                if let Some(init) = init {
                                    if mentions(init, var) {
                                        other_mention = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if other_mention {
                    hit_indices.push(idx);
                }
                continue;
            }
            if stmt_mentions_ident(stmt, var) {
                hit_indices.push(idx);
            }
        }
        top = false;
        let &first_idx = hit_indices.first()?;
        if hit_indices.len() > 1 {
            return Some(finish(path, first_idx, crossed_loop, pre_loop));
        }
        match &cur[first_idx] {
            Stmt::If(test, then_b, else_b) if !mentions(test, var) => {
                let in_then = then_b.iter().any(|s| stmt_mentions_ident(s, var));
                let in_else = else_b
                    .as_ref()
                    .is_some_and(|eb| eb.iter().any(|s| stmt_mentions_ident(s, var)));
                if in_then && !in_else {
                    path.push(BlockStep::IfThen(first_idx));
                    cur = then_b;
                    continue;
                }
                if in_else && !in_then {
                    if let Some(eb) = else_b {
                        path.push(BlockStep::IfElse(first_idx));
                        cur = eb;
                        continue;
                    }
                }
                return Some(finish(path, first_idx, crossed_loop, pre_loop));
            }
            Stmt::Switch(disc, cases)
                if !mentions(disc, var)
                    && cases.iter().all(|c| c.tests().all(|t| !mentions(t, var))) =>
            {
                let matching: Vec<usize> = cases
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.body().iter().any(|s| stmt_mentions_ident(s, var)))
                    .map(|(ci, _)| ci)
                    .collect();
                if let [ci] = matching.as_slice() {
                    path.push(BlockStep::SwitchCase(first_idx, *ci));
                    cur = cases[*ci].body();
                    continue;
                }
                return Some(finish(path, first_idx, crossed_loop, pre_loop));
            }
            Stmt::Block(inner) => {
                path.push(BlockStep::Block(first_idx));
                cur = inner;
            }
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::Block(block) => {
                    path.push(BlockStep::LabeledBlock(first_idx));
                    cur = block;
                }
                Stmt::LoopForever(body) => {
                    if !crossed_loop && !path.is_empty() {
                        pre_loop = Some(BlockPos {
                            path: path.clone(),
                            index: first_idx,
                        });
                    }
                    path.push(BlockStep::LoopBody(first_idx));
                    cur = body;
                    crossed_loop = true;
                }
                Stmt::While(test, body) if !mentions(test, var) => {
                    if !crossed_loop && !path.is_empty() {
                        pre_loop = Some(BlockPos {
                            path: path.clone(),
                            index: first_idx,
                        });
                    }
                    path.push(BlockStep::WhileBody(first_idx));
                    cur = body;
                    crossed_loop = true;
                }
                _ => return Some(finish(path, first_idx, crossed_loop, pre_loop)),
            },
            Stmt::While(test, body) if !mentions(test, var) => {
                if !crossed_loop && !path.is_empty() {
                    pre_loop = Some(BlockPos {
                        path: path.clone(),
                        index: first_idx,
                    });
                }
                path.push(BlockStep::WhileBody(first_idx));
                cur = body;
                crossed_loop = true;
            }
            Stmt::LoopForever(body) => {
                if !crossed_loop && !path.is_empty() {
                    pre_loop = Some(BlockPos {
                        path: path.clone(),
                        index: first_idx,
                    });
                }
                path.push(BlockStep::LoopBody(first_idx));
                cur = body;
                crossed_loop = true;
            }
            _ => return Some(finish(path, first_idx, crossed_loop, pre_loop)),
        }
    }
}

fn block_at_path_mut<'a>(root: &'a mut Vec<Stmt>, path: &[BlockStep]) -> Option<&'a mut Vec<Stmt>> {
    let mut cur = root;
    for step in path {
        match *step {
            BlockStep::IfThen(idx) => {
                let Stmt::If(_, then_b, _) = cur.get_mut(idx)? else {
                    return None;
                };
                cur = then_b;
            }
            BlockStep::IfElse(idx) => {
                let Stmt::If(_, _, Some(else_b)) = cur.get_mut(idx)? else {
                    return None;
                };
                cur = else_b;
            }
            BlockStep::SwitchCase(idx, ci) => {
                let Stmt::Switch(_, cases) = cur.get_mut(idx)? else {
                    return None;
                };
                cur = cases.get_mut(ci)?.body_mut();
            }
            BlockStep::Block(idx) => {
                let Stmt::Block(inner) = cur.get_mut(idx)? else {
                    return None;
                };
                cur = inner;
            }
            BlockStep::LabeledBlock(idx) => {
                let Stmt::Labeled(_, inner) = cur.get_mut(idx)? else {
                    return None;
                };
                let Stmt::Block(block) = inner.as_mut() else {
                    return None;
                };
                cur = block;
            }
            BlockStep::WhileBody(idx) => match cur.get_mut(idx)? {
                Stmt::While(_, body) => cur = body,
                Stmt::Labeled(_, inner) => {
                    let Stmt::While(_, body) = inner.as_mut() else {
                        return None;
                    };
                    cur = body;
                }
                _ => return None,
            },
            BlockStep::LoopBody(idx) => match cur.get_mut(idx)? {
                Stmt::LoopForever(body) => cur = body,
                Stmt::Labeled(_, inner) => {
                    let Stmt::LoopForever(body) = inner.as_mut() else {
                        return None;
                    };
                    cur = body;
                }
                _ => return None,
            },
        }
    }
    Some(cur)
}

/// Sinks prelude `let x = [];` boxed-cell allocations into the deepest branch/switch-case or cold
/// diverging panic block (even inside a loop when the target block unconditionally diverges),
/// folds `x = []; x[0] = v;` -> `x = [v];`, and strips `= []` from unused boxed cells.
fn sink_boxed_array_inits_in_place(decl: &mut Stmt) -> bool {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return false;
    };
    let try_opaque = collect_try_catch_opaque(body);
    let mut candidates: Vec<String> = Vec::new();
    for stmt in body.iter() {
        match stmt {
            Stmt::Let(n, Some(Expr::Array(elems)))
                if elems.is_empty() && !params.contains(n) && !try_opaque.contains(n) =>
            {
                candidates.push(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if matches!(init, Some(Expr::Array(elems)) if elems.is_empty())
                        && !params.contains(n)
                        && !try_opaque.contains(n)
                    {
                        candidates.push(n.clone());
                    }
                }
            }
            _ => {}
        }
    }
    if candidates.is_empty() {
        return false;
    }
    let cand_set: BTreeSet<String> = candidates.iter().cloned().collect();

    struct SafetyScan<'a> {
        cands: &'a BTreeSet<String>,
        bad: BTreeSet<String>,
        scope: ScanScope,
        saw_raw: bool,
    }
    impl Visit for SafetyScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Raw(_) => self.saw_raw = true,
                Stmt::Let(n, init) => {
                    if !self.scope.is_top_level() && self.cands.contains(n) {
                        self.bad.insert(n.clone());
                    }
                    if let Some(init) = init {
                        if !(self.scope.is_top_level() && self.cands.contains(n)) {
                            self.visit_expr(init);
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if !self.scope.is_top_level() && self.cands.contains(n) {
                            self.bad.insert(n.clone());
                        }
                        if let Some(init) = init {
                            if !(self.scope.is_top_level() && self.cands.contains(n)) {
                                self.visit_expr(init);
                            }
                        }
                    }
                }
                Stmt::Const(n, init) => {
                    if self.cands.contains(n) {
                        self.bad.insert(n.clone());
                    }
                    self.visit_expr(init);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    if self.cands.contains(name) {
                        self.bad.insert(name.clone());
                    }
                    for p in params {
                        if self.cands.contains(p) {
                            self.bad.insert(p.clone());
                        }
                    }
                    let prev = self.scope;
                    self.scope = ScanScope::Closure;
                    self.visit_stmts(body);
                    self.scope = prev;
                }
                _ => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    walk_stmt(self, stmt);
                    self.scope = prev;
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => self.saw_raw = true,
                Expr::Ident(n) if self.scope.is_closure() && self.cands.contains(n) => {
                    self.bad.insert(n.clone());
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        if self.cands.contains(n) {
                            self.bad.insert(n.clone());
                        }
                    }
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Arrow(params, _) => {
                    for p in params {
                        if self.cands.contains(p) {
                            self.bad.insert(p.clone());
                        }
                    }
                    let prev = self.scope;
                    self.scope = ScanScope::Closure;
                    walk_expr(self, expr);
                    self.scope = prev;
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut scan = SafetyScan {
        cands: &cand_set,
        bad: BTreeSet::new(),
        scope: ScanScope::TopLevel,
        saw_raw: false,
    };
    scan.visit_stmts(body);
    if scan.saw_raw {
        return false;
    }

    let mut stripped_prelude: BTreeSet<String> = BTreeSet::new();
    let mut changed = false;
    for var in candidates {
        if scan.bad.contains(&var) {
            continue;
        }
        let sink = match find_deepest_enclosing_block(body, &var, true) {
            None => Some(InitSink::DropDeadInit),
            Some(EnclosingBlock::InLoop { deepest, pre_loop }) => {
                let diverges = block_at_path_mut(body, &deepest.path)
                    .is_some_and(|target| block_always_diverges(&target[deepest.index..]));
                if diverges {
                    Some(InitSink::MoveTo(deepest))
                } else {
                    pre_loop.map(InitSink::MoveTo)
                }
            }
            Some(EnclosingBlock::StraightLine(pos)) => {
                (!pos.path.is_empty()).then_some(InitSink::MoveTo(pos))
            }
        };
        let Some(sink) = sink else {
            continue;
        };
        match sink {
            InitSink::DropDeadInit => {
                stripped_prelude.insert(var);
                changed = true;
            }
            InitSink::MoveTo(pos) => {
                let Some(target) = block_at_path_mut(body, &pos.path) else {
                    continue;
                };
                let folded_first = matches!(
                    target.get(pos.index),
                    Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs)))
                        if match_index_zero_target(lhs) == Some(var.as_str()) && !mentions(rhs, &var)
                );
                if folded_first {
                    if let Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs))) = target.get_mut(pos.index)
                    {
                        let val = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                        *lhs = AssignTarget::ident(var.clone());
                        **rhs = jsast::array(vec![val]);
                    }
                } else {
                    target.insert(
                        pos.index,
                        jsast::assign_stmt(
                            AssignTarget::ident(var.clone()),
                            jsast::array(Vec::new()),
                        ),
                    );
                }
                stripped_prelude.insert(var);
                changed = true;
            }
        }
    }

    if !stripped_prelude.is_empty() {
        for stmt in body.iter_mut() {
            match stmt {
                Stmt::Let(n, init) if stripped_prelude.contains(n) => {
                    *init = None;
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls.iter_mut() {
                        if stripped_prelude.contains(n) {
                            *init = None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite(expr: Expr) -> Expr {
        rewrite_expr(expr)
    }

    fn bytes_to_int(operand: Expr) -> Expr {
        let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
        let body = jsast::binary(
            BinOp::BitOr,
            read(0),
            jsast::binary(BinOp::Shl, read(1), jsast::num(8.0)),
        );
        jsast::call(jsast::arrow(vec!["$b".to_owned()], body), vec![operand])
    }

    #[test]
    fn a_copy_of_a_fresh_literal_is_the_literal() {
        let literal = jsast::array(vec![jsast::id("a"), jsast::id("b")]);
        let copy = jsast::method_call(literal.clone(), "slice", vec![]);
        assert_eq!(rewrite(copy), literal);
    }

    #[test]
    fn a_copy_of_a_named_array_is_kept() {
        let copy = jsast::method_call(jsast::id("xs"), "slice", vec![]);
        assert_eq!(rewrite(copy.clone()), copy);
    }

    #[test]
    fn chained_copies_of_a_fresh_literal_collapse() {
        let literal = jsast::array(vec![jsast::id("a")]);
        let copy = jsast::method_call(
            jsast::method_call(literal.clone(), "slice", vec![]),
            "slice",
            vec![],
        );
        assert_eq!(rewrite(copy), literal);
    }

    #[test]
    fn a_literal_operand_becomes_the_elements() {
        let call = bytes_to_int(jsast::array(vec![jsast::id("x"), jsast::id("y")]));
        assert_eq!(
            rewrite(call).to_string(),
            jsast::binary(
                BinOp::BitOr,
                jsast::id("x"),
                jsast::binary(BinOp::Shl, jsast::id("y"), jsast::num(8.0)),
            )
            .to_string()
        );
    }

    #[test]
    fn an_effectful_element_keeps_its_position() {
        let call = bytes_to_int(jsast::array(vec![
            jsast::call(jsast::id("f"), vec![]),
            jsast::call(jsast::id("g"), vec![]),
        ]));
        assert_eq!(rewrite(call).to_string(), "f() | g() << 8");
    }

    #[test]
    fn a_copied_literal_operand_is_forwarded_too() {
        let call = bytes_to_int(jsast::method_call(
            jsast::array(vec![jsast::id("x"), jsast::id("y")]),
            "slice",
            vec![],
        ));
        assert_eq!(rewrite(call).to_string(), "x | y << 8");
    }

    #[test]
    fn a_named_operand_keeps_its_binding() {
        let call = bytes_to_int(jsast::id("bytes"));
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn a_wrong_length_operand_is_declined() {
        let call = bytes_to_int(jsast::array(vec![jsast::id("x")]));
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn an_out_of_order_read_is_declined() {
        let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
        let body = jsast::binary(BinOp::BitOr, read(1), read(0));
        let call = jsast::call(
            jsast::arrow(vec!["$b".to_owned()], body),
            vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
        );
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn a_repeated_read_is_declined() {
        let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
        let body = jsast::binary(
            BinOp::BitOr,
            read(0),
            jsast::binary(BinOp::BitOr, read(0), read(1)),
        );
        let call = jsast::call(
            jsast::arrow(vec!["$b".to_owned()], body),
            vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
        );
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn a_whole_parameter_use_is_declined() {
        let call = jsast::call(
            jsast::arrow(vec!["$b".to_owned()], jsast::id("$b")),
            vec![jsast::array(vec![jsast::id("x")])],
        );
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn a_conditional_body_is_declined() {
        let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
        let body = jsast::cond(jsast::id("t"), read(0), read(1));
        let call = jsast::call(
            jsast::arrow(vec!["$b".to_owned()], body),
            vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
        );
        assert_eq!(rewrite(call.clone()), call);
    }

    #[test]
    fn rewrites_reach_into_statements() {
        let literal = jsast::array(vec![jsast::id("a")]);
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![Stmt::Return(Some(jsast::method_call(
                literal.clone(),
                "slice",
                vec![],
            )))],
        };
        let Stmt::FunctionDecl { body, .. } = rewrite_stmt(decl) else {
            panic!("expected a function declaration")
        };
        assert_eq!(body, vec![Stmt::Return(Some(literal))]);
    }

    /// `function f(p) { let <locals>; <body> }` after splitting, printed.
    fn split(locals: &[&str], params: &[&str], body: Vec<Stmt>) -> String {
        let mut statements = vec![Stmt::Lets(
            locals
                .iter()
                .map(|name| ((*name).to_owned(), None))
                .collect(),
        )];
        statements.extend(body);
        split_locals(
            Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: params.iter().map(|name| (*name).to_owned()).collect(),
                body: statements,
            },
            true,
        )
        .to_string()
    }

    fn pair(target: &str, high: Expr, low: Expr) -> Stmt {
        jsast::assign_stmt(
            AssignTarget::ident(target),
            jsast::object(vec![("high".to_owned(), high), ("low".to_owned(), low)]),
        )
    }

    #[test]
    fn a_field_only_local_becomes_one_local_per_field() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                Stmt::Return(Some(jsast::binary(
                    BinOp::BitOr,
                    jsast::member(jsast::id("v"), "high"),
                    jsast::member(jsast::id("v"), "low"),
                ))),
            ],
        );
        assert!(printed.contains("let v$high, v$low;"), "{printed}");
        assert!(printed.contains("v$high = a, v$low = b;"), "{printed}");
        assert!(printed.contains("return v$high | v$low;"), "{printed}");
    }

    #[test]
    fn a_whole_assignment_inside_a_sequence_can_be_split() {
        let printed = split(
            &["v"],
            &[],
            vec![
                Stmt::ExprStmt(Expr::Seq(vec![jsast::assign(
                    AssignTarget::ident("v"),
                    jsast::object(vec![
                        ("high".to_owned(), jsast::id("a")),
                        ("low".to_owned(), jsast::id("b")),
                    ]),
                )])),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
            ],
        );
        assert!(printed.contains("let v$high, v$low;"), "{printed}");
        assert!(printed.contains("v$high = a, v$low = b"), "{printed}");
        assert!(printed.contains("return v$high;"), "{printed}");
    }

    #[test]
    fn a_stable_object_alias_exposes_the_root_fields() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![
                Stmt::Lets(vec![("v".to_owned(), None), ("alias".to_owned(), None)]),
                pair("v", jsast::id("a"), jsast::id("b")),
                jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("v")),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("alias"), "low"),
                    jsast::id("c"),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("alias"), "high"))),
            ],
        };
        let printed = split_locals(forward_stable_aliases(decl), true).to_string();
        assert!(!printed.contains("alias = v"), "{printed}");
        assert!(printed.contains("v$low = c;"), "{printed}");
        assert!(printed.contains("return v$high;"), "{printed}");
    }

    #[test]
    fn stable_scalar_alias_chains_are_forwarded() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![
                    ("first".to_owned(), None),
                    ("second".to_owned(), None),
                    ("third".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("first"), jsast::id("input")),
                jsast::assign_stmt(AssignTarget::ident("second"), jsast::id("first")),
                jsast::assign_stmt(AssignTarget::ident("third"), jsast::id("second")),
                Stmt::Return(Some(jsast::id("third"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(!printed.contains("first = input"), "{printed}");
        assert!(!printed.contains("second = first"), "{printed}");
        assert!(!printed.contains("third = second"), "{printed}");
        assert!(printed.contains("return input;"), "{printed}");
    }

    #[test]
    fn an_alias_of_a_reassigned_value_keeps_its_snapshot() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![
                Stmt::Lets(vec![("value".to_owned(), None), ("alias".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(1.0)),
                jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("value")),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(2.0)),
                Stmt::Return(Some(jsast::id("alias"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(printed.contains("alias = value;"), "{printed}");
        assert!(printed.contains("return alias;"), "{printed}");
    }

    #[test]
    fn a_single_anchor_copy_cycle_is_forwarded() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![("cursor".to_owned(), None), ("copy".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("input")),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                    jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                    jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                    jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                    jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                    jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                    jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                    jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                    Stmt::Break(None),
                ]),
                Stmt::Return(Some(jsast::id("copy"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(!printed.contains("cursor ="), "{printed}");
        assert!(!printed.contains("copy ="), "{printed}");
        assert!(printed.contains("return input;"), "{printed}");
    }

    #[test]
    fn a_small_copy_cycle_is_below_the_profitability_floor() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![("cursor".to_owned(), None), ("copy".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("input")),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                    jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                    Stmt::Break(None),
                ]),
                Stmt::Return(Some(jsast::id("copy"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(printed.contains("cursor = input;"), "{printed}");
        assert!(printed.contains("copy = cursor;"), "{printed}");
    }

    #[test]
    fn a_copy_cycle_does_not_use_a_property_snapshot_as_its_anchor() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![
                    ("anchor".to_owned(), None),
                    ("cursor".to_owned(), None),
                    ("copy".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("anchor"),
                    jsast::member(jsast::id("input"), "field"),
                ),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("anchor")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                Stmt::Return(Some(jsast::id("copy"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(printed.contains("anchor = input.field;"), "{printed}");
        assert!(printed.contains("cursor = anchor;"), "{printed}");
        assert!(printed.contains("copy = cursor;"), "{printed}");
    }

    #[test]
    fn a_copy_component_with_two_anchors_is_kept() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["left".to_owned(), "right".to_owned()],
            body: vec![
                Stmt::Lets(vec![("value".to_owned(), None), ("copy".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("left")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("value")),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("right")),
                Stmt::Return(Some(jsast::id("copy"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(printed.contains("copy = value;"), "{printed}");
        assert!(printed.contains("return copy;"), "{printed}");
    }

    #[test]
    fn a_copy_component_with_a_non_copy_write_is_kept() {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![("value".to_owned(), None), ("copy".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("input")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("value")),
                jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(1.0)),
                Stmt::Return(Some(jsast::id("copy"))),
            ],
        };

        let printed = forward_stable_aliases(decl).to_string();

        assert!(printed.contains("copy = value;"), "{printed}");
        assert!(printed.contains("return copy;"), "{printed}");
    }

    #[test]
    fn field_snapshots_survive_mutation_through_an_alias() {
        let mutations = [
            jsast::call(jsast::id("mutate"), vec![jsast::id("alias")]),
            jsast::assign(
                AssignTarget::Index(
                    Box::new(jsast::id("alias")),
                    Box::new(Expr::Str("high".to_owned())),
                ),
                jsast::num(7.0),
            ),
            jsast::call(
                jsast::id("mutate_nested"),
                vec![jsast::object(vec![(
                    "value".to_owned(),
                    jsast::id("alias"),
                )])],
            ),
        ];
        for mutation in mutations {
            let decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: Vec::new(),
                body: vec![
                    Stmt::Lets(vec![
                        ("v".to_owned(), None),
                        ("alias".to_owned(), None),
                        ("snapshot".to_owned(), None),
                    ]),
                    pair("v", jsast::num(1.0), jsast::num(2.0)),
                    jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("v")),
                    jsast::assign_stmt(
                        AssignTarget::ident("snapshot"),
                        jsast::member(jsast::id("alias"), "high"),
                    ),
                    Stmt::ExprStmt(mutation),
                    Stmt::Return(Some(jsast::id("snapshot"))),
                ],
            };
            let printed = forward_stable_aliases(decl).to_string();
            assert!(printed.contains("snapshot = v.high;"), "{printed}");
            assert!(printed.contains("return snapshot;"), "{printed}");
            assert!(!printed.contains("alias = v;"), "{printed}");
        }
    }

    #[test]
    fn only_private_own_field_snapshots_are_forwarded() {
        for nested in [false, true] {
            let field = jsast::member(jsast::id("v"), "high");
            let read = if nested {
                jsast::member(field, "off")
            } else {
                field
            };
            let decl = Stmt::FunctionDecl {
                name: "f".to_owned(),
                params: vec!["input".to_owned()],
                body: vec![
                    Stmt::Lets(vec![("v".to_owned(), None), ("snapshot".to_owned(), None)]),
                    pair("v", jsast::id("input"), jsast::num(2.0)),
                    jsast::assign_stmt(AssignTarget::ident("snapshot"), read),
                    Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("input")])),
                    Stmt::Return(Some(jsast::id("snapshot"))),
                ],
            };
            let printed = forward_stable_aliases(decl).to_string();
            if nested {
                assert!(printed.contains("snapshot = v.high.off;"), "{printed}");
                assert!(printed.contains("return snapshot;"), "{printed}");
            } else {
                assert!(printed.contains("return v.high;"), "{printed}");
                assert!(!printed.contains("snapshot ="), "{printed}");
            }
        }
    }

    #[test]
    fn an_alias_of_a_replaced_field_keeps_its_snapshot() {
        let pointer =
            |offset| jsast::object(vec![("off".to_owned(), jsast::num(f64::from(offset)))]);
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![
                Stmt::Lets(vec![("v".to_owned(), None), ("alias".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object(vec![("ptr".to_owned(), pointer(0))]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("alias"),
                    jsast::member(jsast::id("v"), "ptr"),
                ),
                jsast::assign_stmt(AssignTarget::member(jsast::id("v"), "ptr"), pointer(1)),
                Stmt::Return(Some(jsast::member(jsast::id("alias"), "off"))),
            ],
        };
        let printed = forward_stable_aliases(decl).to_string();
        assert!(printed.contains("alias = v.ptr;"), "{printed}");
        assert!(printed.contains("return alias.off;"), "{printed}");
    }

    #[test]
    fn a_field_write_is_split_too() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::num(0.0), jsast::num(1.0)),
                jsast::assign_stmt(AssignTarget::member(jsast::id("v"), "low"), jsast::num(2.0)),
            ],
        );
        assert!(printed.contains("v$low = 2;"), "{printed}");
    }

    #[test]
    fn a_local_used_whole_is_kept() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                Stmt::ExprStmt(jsast::call(jsast::id("g"), vec![jsast::id("v")])),
            ],
        );
        assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
    }

    #[test]
    fn variant_assignments_use_tag_and_payload_lanes() {
        let printed = split(
            &["v"],
            &[],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object(vec![
                        ("TAG".to_owned(), jsast::num(0.0)),
                        ("_0".to_owned(), jsast::id("a")),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object(vec![
                        ("TAG".to_owned(), jsast::num(1.0)),
                        ("_1".to_owned(), jsast::id("c")),
                    ]),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "_1"))),
            ],
        );
        assert!(!printed.contains("v = {"), "{printed}");
        assert!(
            printed.contains("v$TAG = 1, v$_1 = c, v$_0 = undefined;"),
            "{printed}"
        );
    }

    #[test]
    fn a_literal_that_reads_the_local_is_kept() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                pair(
                    "v",
                    jsast::member(jsast::id("v"), "low"),
                    jsast::member(jsast::id("v"), "high"),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
            ],
        );
        assert!(
            printed.contains("v = { high: v.low, low: v.high };"),
            "{printed}"
        );
    }

    #[test]
    fn a_missing_payload_field_reads_as_undefined() {
        let printed = split(
            &["v"],
            &[],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::object(vec![
                        ("TAG".to_owned(), jsast::num(0.0)),
                        ("_0".to_owned(), jsast::id("a")),
                    ]),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "_1"))),
            ],
        );
        assert!(!printed.contains("v = {"), "{printed}");
        assert!(printed.contains("v$_1 = undefined;"), "{printed}");
    }

    #[test]
    fn copied_pointer_records_and_pointer_equality_stay_in_lanes() {
        let ptr = |name: &str, off: Expr| {
            jsast::assign_stmt(
                AssignTarget::ident(name),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id("bytes")),
                    ("$o".to_owned(), off),
                ]),
            )
        };
        let printed = split(
            &["cursor", "snapshot", "end"],
            &[],
            vec![
                ptr("cursor", jsast::num(0.0)),
                ptr("end", jsast::num(4.0)),
                jsast::assign_stmt(AssignTarget::ident("snapshot"), jsast::id("cursor")),
                jsast::assign_stmt(
                    AssignTarget::ident("cursor"),
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::member(jsast::id("snapshot"), "$b")),
                        (
                            "$o".to_owned(),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("snapshot"), "$o"),
                                jsast::num(1.0),
                            ),
                        ),
                    ]),
                ),
                Stmt::Return(Some(jsast::rt_call(
                    "ptr_eq",
                    vec![jsast::id("cursor"), jsast::id("end")],
                ))),
            ],
        );
        assert!(!printed.contains("{ $b:"), "{printed}");
        assert!(!printed.contains("__rt.ptr_eq"), "{printed}");
        assert!(printed.contains("snapshot$$b = cursor$$b"), "{printed}");
        assert!(printed.contains("cursor$$o = snapshot$$o + 1"), "{printed}");
    }

    #[test]
    fn a_field_local_pointer_update_stays_in_lanes() {
        let printed = split(
            &["cursor"],
            &[],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("cursor"),
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id("bytes")),
                        ("$o".to_owned(), jsast::num(0.0)),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("cursor"),
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::member(jsast::id("cursor"), "$b")),
                        (
                            "$o".to_owned(),
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("cursor"), "$o"),
                                jsast::num(1.0),
                            ),
                        ),
                    ]),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("cursor"), "$o"))),
            ],
        );
        assert!(!printed.contains("{ $b:"), "{printed}");
        assert!(printed.contains("cursor$$o = cursor$$o + 1"), "{printed}");
    }

    #[test]
    fn a_parameter_is_never_split() {
        let printed = split(
            &[],
            &["v"],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
            ],
        );
        assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
    }

    #[test]
    fn verbatim_javascript_blocks_every_split() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                Stmt::Raw("v.high = 1;".to_owned()),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
            ],
        );
        assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
    }

    #[test]
    fn a_shadowing_arrow_parameter_blocks_the_split() {
        let printed = split(
            &["v"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                Stmt::Return(Some(jsast::arrow(
                    vec!["v".to_owned()],
                    jsast::member(jsast::id("v"), "high"),
                ))),
            ],
        );
        assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
    }

    #[test]
    fn a_split_name_never_collides_with_an_existing_local() {
        let printed = split(
            &["v", "v$high"],
            &[],
            vec![
                pair("v", jsast::id("a"), jsast::id("b")),
                jsast::assign_stmt(AssignTarget::ident("v$high"), jsast::num(1.0)),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
            ],
        );
        assert!(printed.contains("v$high$ = a"), "{printed}");
        assert!(printed.contains("return v$high$;"), "{printed}");
    }

    /// `function f(c, x, y, v)` that builds `a` on two paths, names its object twice more, stores
    /// one field through the last name with `store`, and returns `a.f`.
    ///
    /// This is what an inlined `fn set(s: &mut S, v: u8) { s.f = v }` leaves behind: the
    /// callee's `&mut S` parameter is bound to the caller's object through `t = a; s = t`. The
    /// two paths keep `a` from being a once-written root whose aliases could be forwarded.
    fn store_through_alias(store: Expr) -> Stmt {
        let single = |value: &str| {
            jsast::assign_stmt(
                AssignTarget::ident("a"),
                jsast::object(vec![("f".to_owned(), jsast::id(value))]),
            )
        };
        Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: ["c", "x", "y", "v"].map(str::to_owned).to_vec(),
            body: vec![
                Stmt::Lets(["a", "t", "s"].map(|name| (name.to_owned(), None)).to_vec()),
                Stmt::If(jsast::id("c"), vec![single("x")], Some(vec![single("y")])),
                jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("a")),
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("t")),
                Stmt::ExprStmt(store),
                Stmt::Return(Some(jsast::member(jsast::id("a"), "f"))),
            ],
        }
    }

    #[test]
    fn a_store_through_a_second_name_reaches_the_object() {
        let field = || AssignTarget::member(jsast::id("s"), "f");
        for (store, spelled) in [
            (jsast::assign(field(), jsast::id("v")), "s.f = v;"),
            (
                Expr::CompoundAssign(jsast::CompoundOp::Add, field(), Box::new(jsast::id("v"))),
                "s.f += v;",
            ),
        ] {
            let decl = store_through_alias(store);
            let printed = split_locals(forward_stable_aliases(decl.clone()), true).to_string();
            assert!(printed.contains(spelled), "{printed}");
            assert!(printed.contains("return a.f;"), "{printed}");
            assert!(!printed.contains("a$f"), "{printed}");
            // The bounded JIR rounds pick among split candidates by size; none may lose the store.
            let printed = analyze_jir(decl, OptimizerMode::On).decl.to_string();
            assert!(printed.contains(spelled), "{printed}");
            assert!(printed.contains("return a.f;"), "{printed}");
        }
    }

    #[test]
    fn copies_without_a_store_are_still_split() {
        let read = jsast::assign(AssignTarget::ident("v"), jsast::member(jsast::id("s"), "f"));
        let printed =
            split_locals(forward_stable_aliases(store_through_alias(read)), true).to_string();
        assert!(printed.contains("t$f = a$f"), "{printed}");
        assert!(printed.contains("s$f = t$f"), "{printed}");
        assert!(printed.contains("return a$f;"), "{printed}");
    }

    #[test]
    fn a_store_into_a_fields_own_object_does_not_block_the_split() {
        // `s.f.g = v` changes the object both lanes `a$f` and `s$f` name, not a lane.
        let store = jsast::assign(
            AssignTarget::member(jsast::member(jsast::id("s"), "f"), "g"),
            jsast::id("v"),
        );
        let printed =
            split_locals(forward_stable_aliases(store_through_alias(store)), true).to_string();
        assert!(printed.contains("s$f.g = v;"), "{printed}");
        assert!(printed.contains("return a$f;"), "{printed}");
    }

    #[test]
    fn a_store_without_a_second_name_is_split() {
        // Pointer equality connects two records without naming one object twice.
        let ptr = |name: &str, off: f64| {
            jsast::assign_stmt(
                AssignTarget::ident(name),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id("bytes")),
                    ("$o".to_owned(), jsast::num(off)),
                ]),
            )
        };
        let printed = split(
            &["cursor", "end"],
            &[],
            vec![
                ptr("cursor", 0.0),
                ptr("end", 4.0),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("cursor"), "$o"),
                    jsast::num(4.0),
                ),
                Stmt::Return(Some(jsast::rt_call(
                    "ptr_eq",
                    vec![jsast::id("cursor"), jsast::id("end")],
                ))),
            ],
        );
        assert!(!printed.contains("{ $b:"), "{printed}");
        assert!(printed.contains("cursor$$o = 4;"), "{printed}");
    }

    #[test]
    fn scaled_pointer_eq_keeps_rt_ptr_eq_call() {
        let mk_scaled = |name: &str, base: &str| {
            jsast::assign_stmt(
                AssignTarget::ident(name),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::member(jsast::id(base), "$b")),
                    (
                        "$o".to_owned(),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id(base), "$o"),
                            jsast::num(8.0),
                        ),
                    ),
                    ("$s".to_owned(), jsast::member(jsast::id(base), "$s")),
                ]),
            )
        };
        let printed = split(
            &["lhs", "rhs"],
            &["a", "b"],
            vec![
                mk_scaled("lhs", "a"),
                mk_scaled("rhs", "b"),
                Stmt::Return(Some(jsast::rt_call(
                    "ptr_eq",
                    vec![jsast::id("lhs"), jsast::id("rhs")],
                ))),
            ],
        );
        assert!(
            printed.contains("__rt.ptr_eq(lhs, rhs)"),
            "scaled ptr_eq must not be lowered to raw field === comparison: {printed}"
        );
    }

    #[test]
    fn a_local_that_is_only_read_is_kept() {
        let printed = split(
            &["v"],
            &[],
            vec![Stmt::Return(Some(jsast::member(jsast::id("v"), "high")))],
        );
        assert!(printed.contains("return v.high;"), "{printed}");
    }

    #[test]
    fn optimize_jir_tracked_matches_analyze_jir_across_noop_alias_and_split() {
        let noop = jsast::function(
            "noop",
            vec!["x".to_owned()],
            vec![jsast::ret(jsast::binary(
                BinOp::Add,
                jsast::id("x"),
                jsast::num(1.0),
            ))],
        );
        let (noop_opt, noop_changed) = optimize_jir_for_speed_tracked(
            noop.clone(),
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            false,
        );
        let noop_ana = analyze_jir(noop, OptimizerMode::On);
        assert_eq!(noop_opt, noop_ana.decl);
        assert!(!noop_changed);
        assert!(!noop_ana.changed);

        let split_case = jsast::function(
            "split_case",
            vec!["a".to_owned(), "b".to_owned()],
            vec![
                Stmt::Lets(vec![("pair".to_owned(), None), ("alias".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("pair"),
                    jsast::object(vec![
                        ("x".to_owned(), jsast::id("a")),
                        ("y".to_owned(), jsast::id("b")),
                    ]),
                ),
                jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("pair")),
                jsast::ret(jsast::binary(
                    BinOp::Add,
                    jsast::member(jsast::id("alias"), "x"),
                    jsast::member(jsast::id("alias"), "y"),
                )),
            ],
        );
        let (split_opt, split_changed) = optimize_jir_for_speed_tracked(
            split_case.clone(),
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            false,
        );
        let split_ana = analyze_jir(split_case, OptimizerMode::On);
        assert_eq!(split_opt, split_ana.decl);
        assert!(split_changed);
        assert!(split_ana.changed);
        let printed = split_opt.to_string();
        assert!(!printed.contains("{ x:"), "{printed}");
    }

    #[test]
    fn fixed_length_array_literal_and_nested_boxes_split() {
        // Simple 2-tuple `[a, b]`
        let printed = split(
            &["t"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Add,
                    jsast::index(jsast::id("t"), jsast::num(0.0)),
                    jsast::index(jsast::id("t"), jsast::num(1.0)),
                ))),
            ],
        );
        assert!(printed.contains("let t$0, t$1;"), "{printed}");
        assert!(printed.contains("t$0 = a, t$1 = b;"), "{printed}");
        assert!(printed.contains("return t$0 + t$1;"), "{printed}");

        // Triple-nested closure boxes (`ar = [[a]]; aq = [[[ar[0][0]]], undefined]`) peel across rounds
        let nested = jsast::function(
            "nested",
            vec!["a".to_owned()],
            vec![
                Stmt::Lets(vec![("ar".to_owned(), None), ("aq".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("ar"),
                    jsast::array(vec![jsast::array(vec![jsast::id("a")])]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("aq"),
                    jsast::array(vec![
                        jsast::array(vec![jsast::array(vec![jsast::index(
                            jsast::index(jsast::id("ar"), jsast::num(0.0)),
                            jsast::num(0.0),
                        )])]),
                        jsast::undefined(),
                    ]),
                ),
                jsast::ret(jsast::index(
                    jsast::index(
                        jsast::index(jsast::id("aq"), jsast::num(0.0)),
                        jsast::num(0.0),
                    ),
                    jsast::num(0.0),
                )),
            ],
        );
        let opt = optimize_jir_for_speed_tracked(
            nested,
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            true,
        )
        .0
        .to_string();
        assert!(
            !opt.contains('['),
            "all nested array boxes must peel away: {opt}"
        );
        assert!(opt.contains("return a;"), "{opt}");

        // Small `[T; 10]` stack array splits cleanly
        let elems: Vec<Expr> = (0..10).map(|i| jsast::num(f64::from(i))).collect();
        let printed_10 = split(
            &["arr"],
            &[],
            vec![
                jsast::assign_stmt(AssignTarget::ident("arr"), jsast::array(elems)),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Add,
                    jsast::index(jsast::id("arr"), jsast::num(0.0)),
                    jsast::index(jsast::id("arr"), jsast::num(9.0)),
                ))),
            ],
        );
        assert!(printed_10.contains("arr$0 = 0"), "{printed_10}");
        assert!(printed_10.contains("arr$9 = 9"), "{printed_10}");
        assert!(printed_10.contains("return arr$0 + arr$9;"), "{printed_10}");
    }

    #[test]
    fn array_sroa_disqualifies_unsound_shapes() {
        // 1. `.length` access
        let len_used = split(
            &["v"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::Return(Some(jsast::member(jsast::id("v"), "length"))),
            ],
        );
        assert!(len_used.contains("v = [a, b];"), "{len_used}");

        // 2. Dynamic index `v[i]`
        let dyn_idx = split(
            &["v"],
            &["a", "b", "i"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::id("i")))),
            ],
        );
        assert!(dyn_idx.contains("v = [a, b];"), "{dyn_idx}");

        // 3. Mixed lengths across assignments
        let mixed = split(
            &["v"],
            &["c", "a", "b"],
            vec![
                Stmt::If(
                    jsast::id("c"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::array(vec![jsast::id("a")]),
                    )],
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                    )]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(mixed.contains("v = [a];"), "{mixed}");
        assert!(mixed.contains("v = [a, b];"), "{mixed}");

        // 4. Spread element
        let spread = split(
            &["v"],
            &["xs"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array_with_elems(vec![jsast::spread(jsast::id("xs"))]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(spread.contains("[...xs]"), "{spread}");

        // 5. Cross-index self-update `v = [v[1], v[0]]`
        let cross = split(
            &["v"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![
                        jsast::index(jsast::id("v"), jsast::num(1.0)),
                        jsast::index(jsast::id("v"), jsast::num(0.0)),
                    ]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(cross.contains("v = [v[1], v[0]];"), "{cross}");

        // 6. Store through an aliased array copy `s = v; s[0] = 9; return v[0];`
        let aliased_store = split(
            &["v", "s"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("v")),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("s"), jsast::num(0.0)),
                    jsast::num(9.0),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(aliased_store.contains("v = [a, b];"), "{aliased_store}");
        assert!(aliased_store.contains("s[0] = 9;"), "{aliased_store}");

        // 7. Out-of-bounds constant index `v[2]` on 2-element array
        let oob = split(
            &["v"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(2.0)))),
            ],
        );
        assert!(oob.contains("v = [a, b];"), "{oob}");

        // 8. Own-lane array self-update `v = [v[0] + 1, v[1] + 2]` IS allowed
        let own_update = split(
            &["v"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![
                        jsast::binary(
                            BinOp::Add,
                            jsast::index(jsast::id("v"), jsast::num(0.0)),
                            jsast::num(1.0),
                        ),
                        jsast::binary(
                            BinOp::Add,
                            jsast::index(jsast::id("v"), jsast::num(1.0)),
                            jsast::num(2.0),
                        ),
                    ]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(own_update.contains("v$0 = v$0 + 1"), "{own_update}");
        assert!(own_update.contains("v$1 = v$1 + 2"), "{own_update}");
    }

    #[test]
    fn speed_priority_accepts_partial_loop_allocation_reduction() {
        // Loop contains BOTH an un-splittable escaping allocation `escape({ k: i })` AND a
        // splittable tuple `t = [a, b]` whose split slightly increases compact byte length.
        let make_decl = || {
            jsast::function(
                "hot",
                vec!["n".to_owned(), "a".to_owned(), "b".to_owned()],
                vec![
                    Stmt::Lets(vec![
                        ("t".to_owned(), None),
                        ("u".to_owned(), None),
                        ("i".to_owned(), Some(jsast::num(0.0))),
                    ]),
                    Stmt::While(
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                        vec![
                            Stmt::ExprStmt(jsast::call(
                                jsast::id("escape"),
                                vec![jsast::object(vec![("k".to_owned(), jsast::id("i"))])],
                            )),
                            jsast::assign_stmt(
                                AssignTarget::ident("t"),
                                jsast::array(vec![
                                    jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("i")),
                                    jsast::binary(BinOp::Add, jsast::id("b"), jsast::id("i")),
                                ]),
                            ),
                            jsast::assign_stmt(AssignTarget::ident("u"), jsast::id("t")),
                            jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("u")),
                            jsast::assign_stmt(
                                AssignTarget::ident("a"),
                                jsast::index(jsast::id("t"), jsast::num(0.0)),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("b"),
                                jsast::index(jsast::id("t"), jsast::num(1.0)),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("i"),
                                jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                            ),
                        ],
                    ),
                    jsast::ret(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
                ],
            )
        };
        let speed_out = optimize_jir_for_speed_tracked(
            make_decl(),
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            true,
        )
        .0;
        let size_out = optimize_jir_for_speed_tracked(
            make_decl(),
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            false,
        )
        .0;
        assert_eq!(FreshAllocations::of(&speed_out).in_loop, 1, "{speed_out}");
        assert!(
            FreshAllocations::of(&speed_out).in_loop < FreshAllocations::of(&make_decl()).in_loop,
            "speed_priority must eliminate splittable loop tuple even when another loop alloc remains: {speed_out}"
        );
        assert!(
            FreshAllocations::of(&size_out).in_loop >= FreshAllocations::of(&speed_out).in_loop
        );
    }

    #[test]
    fn try_catch_scoped_opacity_splits_safe_locals_and_preserves_observed_writes() {
        // 1. Safe locals: before try, after try, read-only across try, strictly inside try.
        let safe_printed = split(
            &["before", "across", "inside", "after", "ok"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("before"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("across"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::ExprStmt(jsast::call(
                    jsast::id("sink"),
                    vec![jsast::index(jsast::id("before"), jsast::num(0.0))],
                )),
                Stmt::TryCatch {
                    body: vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("inside"),
                            jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                        ),
                        Stmt::ExprStmt(jsast::call(
                            jsast::id("may_throw"),
                            vec![jsast::index(jsast::id("inside"), jsast::num(1.0))],
                        )),
                        jsast::assign_stmt(AssignTarget::ident("ok"), jsast::num(1.0)),
                    ],
                    binding: "e".to_owned(),
                    handler: vec![jsast::assign_stmt(
                        AssignTarget::ident("ok"),
                        jsast::num(0.0),
                    )],
                },
                jsast::assign_stmt(
                    AssignTarget::ident("after"),
                    jsast::array(vec![
                        jsast::index(jsast::id("across"), jsast::num(0.0)),
                        jsast::id("ok"),
                    ]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("after"), jsast::num(0.0)))),
            ],
        );
        assert!(
            !safe_printed.contains('['),
            "all 4 safe arrays must split: {safe_printed}"
        );

        // 2. Unsafe: read in catch handler MUST stay whole.
        let read_in_catch = split(
            &["v"],
            &[],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
                ),
                Stmt::TryCatch {
                    body: vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::array(vec![
                            jsast::call(jsast::id("f"), vec![]),
                            jsast::call(jsast::id("g"), vec![]),
                        ]),
                    )],
                    binding: "e".to_owned(),
                    handler: vec![Stmt::Return(Some(jsast::index(
                        jsast::id("v"),
                        jsast::num(0.0),
                    )))],
                },
                Stmt::Return(Some(jsast::num(0.0))),
            ],
        );
        assert!(read_in_catch.contains("v = [f(), g()];"), "{read_in_catch}");

        // 3. Unsafe: written inside try AND read after try MUST stay whole.
        let written_try_read_after = split(
            &["v"],
            &[],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
                ),
                Stmt::TryCatch {
                    body: vec![jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::array(vec![
                            jsast::call(jsast::id("f"), vec![]),
                            jsast::call(jsast::id("g"), vec![]),
                        ]),
                    )],
                    binding: "e".to_owned(),
                    handler: Vec::new(),
                },
                Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
            ],
        );
        assert!(
            written_try_read_after.contains("v = [f(), g()];"),
            "{written_try_read_after}"
        );

        // 4. Unsafe: written inside try inside a loop where subsequent iteration reads v.
        let loop_try = split(
            &["v"],
            &["cond"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
                ),
                Stmt::While(
                    jsast::id("cond"),
                    vec![Stmt::TryCatch {
                        body: vec![
                            Stmt::ExprStmt(jsast::call(
                                jsast::id("use"),
                                vec![jsast::index(jsast::id("v"), jsast::num(0.0))],
                            )),
                            jsast::assign_stmt(
                                AssignTarget::ident("v"),
                                jsast::array(vec![
                                    jsast::call(jsast::id("f"), vec![]),
                                    jsast::call(jsast::id("g"), vec![]),
                                ]),
                            ),
                        ],
                        binding: "e".to_owned(),
                        handler: Vec::new(),
                    }],
                ),
            ],
        );
        assert!(loop_try.contains("v = [f(), g()];"), "{loop_try}");
    }

    #[test]
    fn value_position_alias_assignment_substitutes_source_not_undefined() {
        // Repro for `117_overflow_arith`: `m = [$t26 = Math.imul($t25 = cur[0], x), $t26 !== $t25 * x]`
        // after round-1 splits `cur` into `cur$0`/`cur$1` must substitute `cur$0` (NOT `undefined`)
        // in `Math.imul(...)`.
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["a".to_owned(), "x".to_owned()],
            body: vec![
                Stmt::Lets(
                    ["cur", "m", "$t25", "$t26"]
                        .map(|n| (n.to_owned(), None))
                        .to_vec(),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("cur"),
                    jsast::array(vec![
                        jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("x")),
                        jsast::boolean(false),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::array(vec![
                        jsast::assign(
                            AssignTarget::ident("$t26"),
                            jsast::imul(
                                jsast::assign(
                                    AssignTarget::ident("$t25"),
                                    jsast::index(jsast::id("cur"), jsast::num(0.0)),
                                ),
                                jsast::id("x"),
                            ),
                        ),
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::id("$t26"),
                            jsast::binary(BinOp::Mul, jsast::id("$t25"), jsast::id("x")),
                        ),
                    ]),
                ),
                Stmt::Return(Some(jsast::index(jsast::id("m"), jsast::num(0.0)))),
            ],
        };
        let printed = analyze_jir(decl, OptimizerMode::On).decl.to_string();
        assert!(
            !printed.contains("undefined"),
            "value-position alias assignment must never produce `undefined`: {printed}"
        );
        assert!(
            printed.contains("Math.imul(cur$0, x)"),
            "expected forwarded source inside Math.imul: {printed}"
        );
    }

    #[test]
    fn split_avoids_colliding_with_unreferenced_declared_local() {
        // Repro for `441_slice_rotate_vecdeque`: an unused `tmp$1` already declared in `let`
        // must be reserved in `allocated` so splitting `tmp` does not emit duplicate `let tmp$1`.
        let printed = split(
            &["tmp", "tmp$1"],
            &["a", "b"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("tmp"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Add,
                    jsast::index(jsast::id("tmp"), jsast::num(0.0)),
                    jsast::index(jsast::id("tmp"), jsast::num(1.0)),
                ))),
            ],
        );
        assert!(
            printed.contains("tmp$1$"),
            "split lane must disambiguate against unreferenced `let tmp$1`: {printed}"
        );
    }

    #[test]
    fn distinct_buffer_pointer_eq_keeps_rt_ptr_eq_call() {
        // Repro for `417_array_subslice_mut_aliasing`: comparing pointers backed by two distinct
        // JS buffers (`c = __rt.array_ref(...)` vs `a`) must NOT fold to `c === a && 0 === 1`.
        let printed = split(
            &["p", "q"],
            &["a", "c"],
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("p"),
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id("c")),
                        ("$o".to_owned(), jsast::num(0.0)),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("q"),
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id("a")),
                        ("$o".to_owned(), jsast::num(1.0)),
                    ]),
                ),
                Stmt::Return(Some(jsast::rt_call(
                    "ptr_eq",
                    vec![jsast::id("p"), jsast::id("q")],
                ))),
            ],
        );
        assert!(
            printed.contains("__rt.ptr_eq(p, q)"),
            "distinct-buffer ptr_eq must keep __rt.ptr_eq call: {printed}"
        );
    }

    #[test]
    fn scalarizes_pod_init_slot_copy_struct_slice_swap() {
        let dag = || {
            jsast::array(vec![
                jsast::num(0.0),
                jsast::array(vec![
                    jsast::string("s"),
                    jsast::array(vec![]),
                    jsast::array(vec![
                        jsast::num(0.0),
                        jsast::string("x"),
                        jsast::num(0.0),
                        jsast::num(1.0),
                    ]),
                    jsast::array(vec![
                        jsast::num(1.0),
                        jsast::string("y"),
                        jsast::num(0.0),
                        jsast::num(1.0),
                    ]),
                    jsast::array(vec![
                        jsast::num(2.0),
                        jsast::string("r"),
                        jsast::num(0.0),
                        jsast::num(1.0),
                    ]),
                ]),
            ])
        };
        let slot_of = |name: &str| {
            jsast::index(
                jsast::member(jsast::id(name), crate::ptr::BUF),
                jsast::member(jsast::id(name), crate::ptr::OFF),
            )
        };
        let circle_copy = |src: &str| {
            jsast::object(vec![
                ("x".to_owned(), jsast::member(jsast::id(src), "x")),
                ("y".to_owned(), jsast::member(jsast::id(src), "y")),
                ("r".to_owned(), jsast::member(jsast::id(src), "r")),
            ])
        };
        let bg_slot = || {
            jsast::object(vec![
                (crate::ptr::BUF.to_owned(), jsast::id("bg")),
                (crate::ptr::OFF.to_owned(), jsast::num(0.0)),
            ])
        };
        let func = Stmt::FunctionDecl {
            name: "swap_circles".to_owned(),
            params: vec!["C".to_owned(), "D".to_owned()],
            body: vec![
                Stmt::Lets(vec![
                    ("bg".to_owned(), Some(jsast::array(vec![]))),
                    ("bn".to_owned(), None),
                    ("bo".to_owned(), None),
                    ("Y".to_owned(), None),
                    ("Z".to_owned(), None),
                    ("T".to_owned(), None),
                ]),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("bg"), jsast::num(0.0)),
                        Expr::Undefined,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("bn"),
                        jsast::rt_call("pod_init_slot", vec![bg_slot(), dag()]),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("Y"), slot_of("C")),
                    jsast::assign_stmt(
                        AssignTarget::try_from_expr(slot_of("bn")).unwrap(),
                        circle_copy("Y"),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("Z"), slot_of("D")),
                    jsast::assign_stmt(
                        AssignTarget::try_from_expr(slot_of("C")).unwrap(),
                        circle_copy("Z"),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("bo"),
                        jsast::rt_call("pod_init_slot", vec![bg_slot(), dag()]),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("T"), slot_of("bo")),
                    jsast::assign_stmt(
                        AssignTarget::try_from_expr(slot_of("D")).unwrap(),
                        circle_copy("T"),
                    ),
                    Stmt::Break(None),
                ]),
            ],
        };
        let optimized = optimize_jir_for_speed_tracked(
            func,
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            true,
        )
        .0;
        let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
        assert!(
            !printed.contains("pod_init_slot"),
            "swap pod_init_slot must be eliminated:\n{printed}"
        );
        assert!(
            !printed.contains("bg = []"),
            "temp array slot must be scalarized:\n{printed}"
        );
        assert!(
            printed.contains("bg$0$x") && printed.contains("bg$0$y") && printed.contains("bg$0$r"),
            "temp Copy struct must split into scalar lanes:\n{printed}"
        );
    }

    #[test]
    fn refuses_pod_init_slot_elision_when_read_before_write() {
        let dag = jsast::array(vec![jsast::num(0.0)]);
        let bg_slot = jsast::object(vec![
            (crate::ptr::BUF.to_owned(), jsast::id("bg")),
            (crate::ptr::OFF.to_owned(), jsast::num(0.0)),
        ]);
        let func = Stmt::FunctionDecl {
            name: "read_uninit".to_owned(),
            params: vec![],
            body: vec![
                Stmt::Lets(vec![
                    ("bg".to_owned(), Some(jsast::array(vec![]))),
                    ("bn".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("bg"), jsast::num(0.0)),
                    Expr::Undefined,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("bn"),
                    jsast::rt_call("pod_init_slot", vec![bg_slot, dag]),
                ),
                // Mutating a field reads the zero-initialized object first — MUST keep pod_init_slot!
                jsast::assign_stmt(
                    AssignTarget::member(
                        jsast::index(
                            jsast::member(jsast::id("bn"), crate::ptr::BUF),
                            jsast::member(jsast::id("bn"), crate::ptr::OFF),
                        ),
                        "x",
                    ),
                    jsast::num(1.0),
                ),
            ],
        };
        let optimized = optimize_jir_for_speed_tracked(
            func,
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            true,
        )
        .0;
        let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
        assert!(
            printed.contains("pod_init_slot"),
            "pod_init_slot whose zero-init value is read MUST be preserved:\n{printed}"
        );
    }

    #[test]
    fn sinks_cold_panic_boxed_arrays_and_keeps_loop_carried_boxes_hoisted() {
        let func = Stmt::FunctionDecl {
            name: "scan".to_owned(),
            params: vec!["bad".to_owned(), "v".to_owned()],
            body: vec![
                Stmt::Lets(vec![
                    ("cold".to_owned(), Some(jsast::array(vec![]))),
                    ("dead".to_owned(), Some(jsast::array(vec![]))),
                    ("hot".to_owned(), Some(jsast::array(vec![]))),
                ]),
                Stmt::LoopForever(vec![
                    jsast::if_(
                        jsast::id("bad"),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("cold"), jsast::num(0.0)),
                                jsast::id("v"),
                            ),
                            jsast::expr_stmt(jsast::call(
                                jsast::id("panic_fmt"),
                                vec![jsast::id("cold")],
                            )),
                            Stmt::Throw(jsast::call(jsast::id("abort"), vec![])),
                        ],
                    ),
                    jsast::if_(
                        jsast::id("v"),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("hot"), jsast::num(0.0)),
                                jsast::id("v"),
                            ),
                            jsast::expr_stmt(jsast::call(
                                jsast::id("use_box"),
                                vec![jsast::id("hot")],
                            )),
                        ],
                    ),
                    Stmt::Break(None),
                ]),
            ],
        };
        let optimized = optimize_jir_for_speed_tracked(
            func,
            OptimizerMode::On,
            EcmaTarget::Es2018,
            StrRepr::Bytes,
            true,
        )
        .0;
        let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
        assert!(
            !printed.contains("cold = []") && printed.contains("cold = [v]"),
            "cold diverging panic box must sink and fold into cold = [v]:\n{printed}"
        );
        assert!(
            !printed.contains("dead = []"),
            "unused boxed slot must drop = []:\n{printed}"
        );
        assert!(
            printed.contains("hot = []"),
            "non-diverging loop-body box must remain hoisted out of loop:\n{printed}"
        );
    }
}
