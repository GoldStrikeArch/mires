//! Object/array literal freshness, fresh-literal element forwarding, and stable local alias
//! resolution.

use std::collections::BTreeSet;

use crate::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, ArgOrElem, ArrowBody, AssignTarget,
    BinOp, Expr, Stmt, Visit, VisitMut,
};

use super::analyze::{
    collect_stmts_with_try_opaque, declared_local_names, split_shapes, walk_expr_ref,
    walk_stmt_ref, LocalIndex, LocalUse, OwnedStrMap, RawShape, TryCatchOpaqueCache, VisitRef,
};
use super::{is_fixed_path, is_split_literal_rhs, SnapshotSink};

/// Allocation-site weight for a finished JavaScript declaration.
pub(super) struct FreshAllocations {
    depth: u32,
    pub(super) in_loop: u64,
}

impl FreshAllocations {
    pub(super) fn of(stmt: &Stmt) -> FreshAllocations {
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

struct RewriteLiterals {
    changed: bool,
}

impl VisitMut for RewriteLiterals {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
        if matches!(expr, Expr::Call(..)) {
            let cur = std::mem::replace(expr, Expr::Undefined);
            let (cur, dropped) = drop_literal_copy(cur);
            let (cur, forwarded) = forward_elements(cur);
            self.changed |= dropped || forwarded;
            *expr = cur;
        }
    }
}

pub(super) fn rewrite_stmt_tracked(mut stmt: Stmt) -> (Stmt, bool) {
    let mut visitor = RewriteLiterals { changed: false };
    visitor.visit_stmt_mut(&mut stmt);
    (stmt, visitor.changed)
}

#[cfg(test)]
pub(super) fn rewrite_stmt(stmt: Stmt) -> Stmt {
    rewrite_stmt_tracked(stmt).0
}

#[cfg(test)]
pub(super) fn rewrite_expr(mut expr: Expr) -> Expr {
    RewriteLiterals { changed: false }.visit_expr_mut(&mut expr);
    expr
}

/// `[a, b].slice()` is `[a, b]`: a copy of a value nothing else holds.
///
/// `Array.prototype.slice` with no arguments answers a fresh array with the same elements, which
/// is what the literal already is. This is how a `[T; N]` operand reaches an operation that takes
/// its argument by value ([`crate::value::clone_expr`]).
fn drop_literal_copy(expr: Expr) -> (Expr, bool) {
    let Expr::Call(callee, args) = &expr else {
        return (expr, false);
    };
    if !args.is_empty() {
        return (expr, false);
    }
    let Expr::Member(receiver, name) = callee.as_ref() else {
        return (expr, false);
    };
    if name != "slice" || !matches!(receiver.as_ref(), Expr::Array(_)) {
        return (expr, false);
    }
    let Expr::Call(callee, _) = expr else {
        unreachable!("the callee shape was matched above")
    };
    match *callee {
        Expr::Member(receiver, _) => (*receiver, true),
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
fn forward_elements(expr: Expr) -> (Expr, bool) {
    let Expr::Call(callee, args) = &expr else {
        return (expr, false);
    };
    let [ArgOrElem::Value(Expr::Array(items))] = args.as_slice() else {
        return (expr, false);
    };
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return (expr, false);
    };
    let [param] = params.as_slice() else {
        return (expr, false);
    };
    if items.iter().any(|item| item.as_value().is_none()) {
        return (expr, false);
    }
    let mut reads = Vec::with_capacity(items.len());
    if !indexed_reads_in_order(body, param, &mut reads) {
        return (expr, false);
    }
    if reads.len() != items.len() || reads.iter().copied().ne(0..items.len()) {
        return (expr, false);
    }
    let Expr::Call(callee, mut args) = expr else {
        unreachable!("matched above")
    };
    let Expr::Arrow(params, ArrowBody::Expr(mut body)) = *callee else {
        unreachable!("matched above")
    };
    let Some(ArgOrElem::Value(Expr::Array(items))) = args.pop() else {
        unreachable!("matched above")
    };
    let mut plain_items: Vec<Option<Expr>> = items
        .into_iter()
        .map(|item| match item {
            ArgOrElem::Value(e) => Some(e),
            ArgOrElem::Spread(_) => unreachable!("checked above"),
        })
        .collect();
    substitute(&mut body, &params[0], &mut plain_items);
    (*body, true)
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
fn substitute(expr: &mut Expr, param: &str, replacements: &mut [Option<Expr>]) {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            let Expr::Num(index) = index.as_ref() else {
                return;
            };
            let slot = &mut replacements[*index as usize];
            if let Some(replacement) = slot.take() {
                *expr = replacement;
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
    field: Option<String>,
}

/// Compact zero-allocation fixed-path target for borrowed alias analysis.
///
/// Paths with 2+ fields can never be forwarded (single-field snapshots only), so `Deep` records
/// their existence without allocating a `Vec`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AliasTarget<'a> {
    Ident(Option<u32>),
    Field(Option<u32>, &'a str),
    Deep,
}

impl<'a> AliasTarget<'a> {
    fn to_owned(self, index: &LocalIndex<'a>) -> FixedPath {
        match self {
            Self::Ident(Some(id)) => FixedPath {
                root: index.name(id).to_owned(),
                field: None,
            },
            Self::Field(Some(id), field) => FixedPath {
                root: index.name(id).to_owned(),
                field: Some(field.to_owned()),
            },
            Self::Ident(None) | Self::Field(None, _) | Self::Deep => {
                unreachable!("only resolved index targets are forwarded")
            }
        }
    }
}

#[derive(Default)]
enum AliasList<'a> {
    #[default]
    Empty,
    One(AliasTarget<'a>),
    Many(Vec<AliasTarget<'a>>),
}

impl<'a> AliasList<'a> {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Many(v) => v.len(),
        }
    }

    #[inline]
    fn push(&mut self, target: AliasTarget<'a>) {
        match self {
            Self::Empty => *self = Self::One(target),
            Self::One(prev) => {
                let prev = *prev;
                *self = Self::Many(vec![prev, target]);
            }
            Self::Many(v) => v.push(target),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[AliasTarget<'a>] {
        match self {
            Self::Empty => &[],
            Self::One(t) => std::slice::from_ref(t),
            Self::Many(v) => v.as_slice(),
        }
    }
}

const FLAG_LOCAL: u8 = 1 << 0;
const FLAG_PARAM: u8 = 1 << 1;
const FLAG_SHADOWED: u8 = 1 << 2;

#[derive(Default)]
struct LocalAliasInfo<'a> {
    flags: u8,
    whole_writes: u32,
    literal_writes: u32,
    aliases: AliasList<'a>,
}

impl LocalAliasInfo<'_> {
    #[inline]
    const fn is_local(&self) -> bool {
        (self.flags & FLAG_LOCAL) != 0
    }

    #[inline]
    const fn is_param(&self) -> bool {
        (self.flags & FLAG_PARAM) != 0
    }

    #[inline]
    const fn is_shadowed(&self) -> bool {
        (self.flags & FLAG_SHADOWED) != 0
    }
}

struct AliasFacts<'a, 'b> {
    index: &'b LocalIndex<'a>,
    infos: Vec<LocalAliasInfo<'a>>,
    member_writes: BTreeSet<&'a str>,
    any_local_alias: bool,
    has_split_literal_write: bool,
    opaque: bool,
}

/// Outcome of [`forward_stable_aliases_in_place`].
pub(super) struct AliasPassOutcome {
    /// Whether any statement or expression in `decl` was modified.
    pub(super) changed: bool,
    /// `true` when `decl` was untouched and this pass already proved `split_locals_in_place`
    /// would find no splittable aggregate shapes for the same body.
    pub(super) known_no_split: bool,
    /// `true` if the alias rewrite could expose new alias candidates in a subsequent round even
    /// without `split_locals` firing (copy components, collapsed sequences, value-position assigns).
    pub(super) may_retrigger: bool,
}

impl AliasPassOutcome {
    pub(super) const UNCHANGED: Self = Self {
        changed: false,
        known_no_split: false,
        may_retrigger: false,
    };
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
pub(super) fn forward_stable_aliases(mut decl: Stmt) -> Stmt {
    let mut try_cache = TryCatchOpaqueCache::for_decl(&decl);
    forward_stable_aliases_in_place(&mut decl, true, &mut try_cache, &mut SnapshotSink::Skip);
    decl
}

struct FieldShapes<'a> {
    local_index: LocalIndex<'a>,
    uses: Vec<LocalUse<'a>>,
    shapes: Vec<Option<RawShape<'a>>>,
}

enum AliasPlanResult {
    Unchanged {
        known_no_split: bool,
    },
    Apply {
        forwarded: Vec<(String, FixedPath)>,
        used_copy_components: bool,
        known_no_split_if_unchanged: bool,
    },
}

#[inline]
fn compose_alias_target<'a>(
    parent: AliasTarget<'a>,
    source: AliasTarget<'a>,
) -> Option<AliasTarget<'a>> {
    match source {
        AliasTarget::Ident(_) => Some(parent),
        AliasTarget::Field(_, field) => match parent {
            AliasTarget::Ident(Some(parent_root)) => {
                Some(AliasTarget::Field(Some(parent_root), field))
            }
            _ => None,
        },
        AliasTarget::Deep => None,
    }
}

/// O(A) path-compressed resolution over single-write alias chains (out-degree <= 1).
fn resolve_single_write_aliases<'a>(
    body: &'a [Stmt],
    facts: &AliasFacts<'a, '_>,
    stable_roots: &[bool],
    stable_values: &[bool],
    cand_ids: &[u32],
    try_opaque: &BTreeSet<String>,
) -> (Vec<Option<AliasTarget<'a>>>, usize, Option<FieldShapes<'a>>) {
    #[derive(Clone, Copy)]
    enum ResolveState<'a> {
        Unvisited,
        Visiting,
        Unresolvable,
        Resolved(AliasTarget<'a>),
    }

    let n = facts.infos.len();
    let mut field_shapes: Option<FieldShapes<'a>> = None;
    let mut states: Vec<ResolveState<'a>> = vec![ResolveState::Unvisited; n];
    let mut chain: Vec<(u32, AliasTarget<'a>)> = Vec::new();
    let mut forwarded_count = 0usize;

    for &start_id in cand_ids {
        if !matches!(states[start_id as usize], ResolveState::Unvisited) {
            continue;
        }
        chain.clear();
        let mut cur = start_id;
        let mut terminal_direct: Option<AliasTarget<'a>> = None;
        let mut parent_base: Option<AliasTarget<'a>> = None;
        loop {
            match states[cur as usize] {
                ResolveState::Unvisited => {}
                ResolveState::Resolved(target) => {
                    parent_base = Some(target);
                    break;
                }
                ResolveState::Visiting | ResolveState::Unresolvable => break,
            }
            let info = &facts.infos[cur as usize];
            if !info.is_local() || info.is_shadowed() || info.whole_writes != 1 {
                break;
            }
            let AliasList::One(source) = info.aliases else {
                break;
            };
            states[cur as usize] = ResolveState::Visiting;
            chain.push((cur, source));
            match source {
                AliasTarget::Ident(Some(root)) => {
                    if stable_roots[root as usize] || stable_values[root as usize] {
                        terminal_direct = Some(source);
                        break;
                    }
                    cur = root;
                }
                AliasTarget::Field(Some(root), _) => {
                    if stable_roots[root as usize] {
                        terminal_direct = Some(source);
                        break;
                    }
                    cur = root;
                }
                AliasTarget::Deep | AliasTarget::Ident(None) | AliasTarget::Field(None, _) => {
                    break;
                }
            }
        }

        let mut cur_parent = parent_base;
        let mut first = true;
        for (alias_id, source) in chain.drain(..).rev() {
            let canonical = if first {
                first = false;
                if let Some(direct) = terminal_direct.take() {
                    Some(direct)
                } else {
                    cur_parent.and_then(|parent| compose_alias_target(parent, source))
                }
            } else {
                cur_parent.and_then(|parent| compose_alias_target(parent, source))
            };
            let valid_canonical = canonical.filter(|&canonical| {
                let AliasTarget::Field(Some(root_id), field) = canonical else {
                    return true;
                };
                if !stable_roots[root_id as usize] || facts.member_writes.contains(field) {
                    return false;
                }
                let fs = field_shapes.get_or_insert_with(|| {
                    let local_only: Vec<&str> = facts
                        .index
                        .names()
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| facts.infos[i].is_local())
                        .map(|(_, &name)| name)
                        .collect();
                    let local_index = LocalIndex::from_sorted_deduped(local_only);
                    let mut uses: Vec<LocalUse<'a>> = (0..local_index.len())
                        .map(|_| LocalUse::default())
                        .collect();
                    collect_stmts_with_try_opaque(body, &local_index, &mut uses, try_opaque);
                    let shapes = split_shapes(body, &local_index, &uses, true);
                    FieldShapes {
                        local_index,
                        uses,
                        shapes,
                    }
                });
                let Some(local_id) = fs.local_index.get(facts.index.name(root_id)) else {
                    return false;
                };
                matches!(fs.shapes[local_id as usize], Some(RawShape::Object(_)))
                    && fs.uses[local_id as usize]
                        .as_object()
                        .is_some_and(|obj| obj.written.iter().all(|fields| fields.contains(&field)))
            });
            if let Some(canonical) = valid_canonical {
                cur_parent = Some(canonical);
                states[alias_id as usize] = ResolveState::Resolved(canonical);
                forwarded_count += 1;
            } else {
                cur_parent = None;
                states[alias_id as usize] = ResolveState::Unresolvable;
            }
        }
    }

    let forwarded_ref = states
        .into_iter()
        .map(|state| match state {
            ResolveState::Resolved(target) => Some(target),
            ResolveState::Unvisited | ResolveState::Visiting | ResolveState::Unresolvable => None,
        })
        .collect();
    (forwarded_ref, forwarded_count, field_shapes)
}

fn compute_alias_plan(
    params: &[String],
    body: &[Stmt],
    allow_copy_components: bool,
    try_cache: &mut TryCatchOpaqueCache,
) -> AliasPlanResult {
    const COPY_COMPONENT_MIN_COMPACT_SAVING: isize = 32;

    let local_names = declared_local_names(body);
    if local_names.is_empty() {
        return AliasPlanResult::Unchanged {
            known_no_split: true,
        };
    }
    let mut all_names: Vec<&str> = Vec::with_capacity(local_names.len() + params.len());
    all_names.extend_from_slice(&local_names);
    all_names.extend(params.iter().map(String::as_str));
    let index = LocalIndex::from_unsorted(all_names);
    let n = index.len();
    let mut infos: Vec<LocalAliasInfo<'_>> = (0..n).map(|_| LocalAliasInfo::default()).collect();
    for &name in &local_names {
        if let Some(id) = index.get(name) {
            infos[id as usize].flags |= FLAG_LOCAL;
        }
    }
    let mut param_overlaps_local = false;
    for param in params {
        if let Some(id) = index.get(param.as_str()) {
            let info = &mut infos[id as usize];
            if info.is_local() {
                param_overlaps_local = true;
            }
            info.flags |= FLAG_PARAM;
        }
    }
    let mut facts = AliasFacts {
        index: &index,
        infos,
        member_writes: BTreeSet::new(),
        any_local_alias: false,
        has_split_literal_write: false,
        opaque: false,
    };
    facts.visit_stmts(body);
    if facts.opaque {
        return AliasPlanResult::Unchanged {
            known_no_split: true,
        };
    }
    if !facts.any_local_alias {
        return AliasPlanResult::Unchanged {
            known_no_split: !facts.has_split_literal_write,
        };
    }
    let try_opaque = try_cache.get(body);
    for name in try_opaque {
        if let Some(id) = index.get(name.as_str()) {
            facts.infos[id as usize].flags |= FLAG_SHADOWED;
        }
    }

    let mut stable_roots = vec![false; n];
    let mut stable_values = vec![false; n];
    let mut cand_ids: Vec<u32> = Vec::new();
    for (idx, info) in facts.infos.iter().enumerate() {
        if info.is_shadowed() {
            continue;
        }
        if info.is_local() && info.whole_writes == 1 {
            if info.literal_writes == 1 {
                stable_roots[idx] = true;
            }
            if info.aliases.is_empty() {
                stable_values[idx] = true;
            } else if matches!(info.aliases, AliasList::One(_)) {
                cand_ids.push(idx as u32);
            }
        }
        if info.is_param() && info.whole_writes == 0 {
            stable_values[idx] = true;
        }
    }

    let (forwarded_ref, forwarded_count, field_shapes) = resolve_single_write_aliases(
        body,
        &facts,
        &stable_roots,
        &stable_values,
        &cand_ids,
        try_opaque,
    );

    let extra_ids = if allow_copy_components {
        forward_copy_components(&facts, &stable_values, &forwarded_ref)
    } else {
        Vec::new()
    };
    let mut used_copy_components = false;
    if !extra_ids.is_empty() {
        let mut extra_ref: Vec<Option<AliasTarget<'_>>> = vec![None; n];
        for &(id, target) in &extra_ids {
            extra_ref[id as usize] = Some(target);
        }
        let saving =
            estimate_copy_component_saving(params, body, &facts, &forwarded_ref, &extra_ref);
        // Small raw substitutions can grow once the complete artifact is compressed.
        if saving >= COPY_COMPONENT_MIN_COMPACT_SAVING {
            used_copy_components = true;
        }
    }

    let known_no_split_if_unchanged = !facts.has_split_literal_write
        || field_shapes.as_ref().is_some_and(|fs| {
            !param_overlaps_local
                && fs
                    .shapes
                    .iter()
                    .all(|s| s.as_ref().is_none_or(RawShape::is_empty))
        });

    if forwarded_count == 0 && !used_copy_components {
        return AliasPlanResult::Unchanged {
            known_no_split: known_no_split_if_unchanged,
        };
    }

    let extra_cap = if used_copy_components {
        extra_ids.len()
    } else {
        0
    };
    let mut forwarded = Vec::with_capacity(forwarded_count + extra_cap);
    for (id, target) in forwarded_ref.into_iter().enumerate() {
        if let Some(target) = target {
            forwarded.push((index.name(id as u32).to_owned(), target.to_owned(&index)));
        }
    }
    if used_copy_components {
        for (id, target) in extra_ids {
            forwarded.push((index.name(id).to_owned(), target.to_owned(&index)));
        }
    }
    AliasPlanResult::Apply {
        forwarded,
        used_copy_components,
        known_no_split_if_unchanged,
    }
}

pub(super) fn forward_stable_aliases_in_place(
    decl: &mut Stmt,
    allow_copy_components: bool,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> AliasPassOutcome {
    let plan = {
        let Stmt::FunctionDecl { params, body, .. } = &*decl else {
            return AliasPassOutcome::UNCHANGED;
        };
        compute_alias_plan(params, body, allow_copy_components, try_cache)
    };

    let AliasPlanResult::Apply {
        forwarded,
        used_copy_components,
        known_no_split_if_unchanged,
    } = plan
    else {
        let AliasPlanResult::Unchanged { known_no_split } = plan else {
            unreachable!("matched Apply above");
        };
        return AliasPassOutcome {
            changed: false,
            known_no_split,
            may_retrigger: false,
        };
    };

    let map = OwnedStrMap::from_entries(forwarded);
    let Stmt::FunctionDecl { name, params, body } = decl else {
        unreachable!("decl was matched as FunctionDecl above");
    };
    snapshot.capture_fn(name, params, body);
    let rewrite = rewrite_alias_stmts_in_place(body, &map);
    AliasPassOutcome {
        changed: rewrite.changed,
        known_no_split: !rewrite.changed && known_no_split_if_unchanged,
        may_retrigger: rewrite.changed && (rewrite.may_retrigger || used_copy_components),
    }
}

struct AliasRewriteStats {
    changed: bool,
    may_retrigger: bool,
}

/// Analytic compact-byte saving from extending `forwarded` with `extra` copy-component aliases,
/// computed in a single read-only `O(AST)` pass without cloning or pretty-printing the function.
fn estimate_copy_component_saving<'a>(
    params: &[String],
    body: &[Stmt],
    facts: &AliasFacts<'a, '_>,
    forwarded: &[Option<AliasTarget<'a>>],
    extra: &[Option<AliasTarget<'a>>],
) -> isize {
    /// Number of valid 1-char local identifier spellings (`LOCAL_FIRST` in `minify.rs`).
    const SINGLE_CHAR_SLOTS: usize = 53;

    let local_count = facts.infos.iter().filter(|info| info.is_local()).count();
    let total_locals = local_count + params.len();
    let default_local_len = if total_locals <= SINGLE_CHAR_SLOTS {
        1
    } else {
        2
    };

    struct Estimator<'a, 'b, 'c> {
        params: &'b [String],
        facts: &'b AliasFacts<'a, 'c>,
        forwarded: &'b [Option<AliasTarget<'a>>],
        extra: &'b [Option<AliasTarget<'a>>],
        default_local_len: usize,
        saving: isize,
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum DiscardOutcome {
        DroppedInBoth,
        DroppedInExtraOnly,
        KeptInBoth,
    }

    impl<'a> Estimator<'a, '_, '_> {
        fn ident_len_by_id(&self, id: u32) -> usize {
            let info = &self.facts.infos[id as usize];
            if info.is_param() {
                let name = self.facts.index.name(id);
                if let Some(pos) = self.params.iter().position(|p| p == name) {
                    return if pos < SINGLE_CHAR_SLOTS { 1 } else { 2 };
                }
            }
            if info.is_local() {
                self.default_local_len
            } else {
                self.facts.index.name(id).len()
            }
        }

        fn target_len(&self, target: AliasTarget<'a>) -> usize {
            match target {
                AliasTarget::Ident(Some(root)) => self.ident_len_by_id(root),
                AliasTarget::Field(Some(root), field) => {
                    self.ident_len_by_id(root) + 1 + field.len()
                }
                AliasTarget::Ident(None) | AliasTarget::Field(None, _) | AliasTarget::Deep => {
                    unreachable!("only resolved index targets are forwarded")
                }
            }
        }

        fn rhs_len_under_forwarded(&self, rhs: &Expr) -> usize {
            match rhs {
                Expr::Ident(src) => match self.facts.index.get(src.as_str()) {
                    Some(id) => match self.forwarded[id as usize] {
                        Some(target) => self.target_len(target),
                        None => self.ident_len_by_id(id),
                    },
                    None => src.len(),
                },
                _ => self.default_local_len,
            }
        }

        fn measure_discarded_expr(&mut self, expr: &Expr) -> DiscardOutcome {
            if let Expr::Assign(AssignTarget::Ident(name), rhs) = expr {
                if let Some(id) = self.facts.index.get(name.as_str()) {
                    if self.forwarded[id as usize].is_some() {
                        return DiscardOutcome::DroppedInBoth;
                    }
                    if self.extra[id as usize].is_some() {
                        // Dropping `name=rhs;` (or `name=rhs,` inside a sequence) saves the
                        // assignment tokens plus one separator byte (`;` or `,`).
                        let bytes =
                            self.ident_len_by_id(id) + 1 + self.rhs_len_under_forwarded(rhs) + 1;
                        self.saving += bytes as isize;
                        return DiscardOutcome::DroppedInExtraOnly;
                    }
                }
            }
            if let Expr::Seq(items) = expr {
                let mut kept_direct = 0usize;
                let mut kept_with = 0usize;
                for item in items {
                    match self.measure_discarded_expr(item) {
                        DiscardOutcome::DroppedInBoth => {}
                        DiscardOutcome::DroppedInExtraOnly => kept_direct += 1,
                        DiscardOutcome::KeptInBoth => {
                            kept_direct += 1;
                            kept_with += 1;
                        }
                    }
                }
                return if kept_direct == 0 {
                    DiscardOutcome::DroppedInBoth
                } else if kept_with == 0 {
                    DiscardOutcome::DroppedInExtraOnly
                } else {
                    DiscardOutcome::KeptInBoth
                };
            }
            self.visit_expr(expr);
            DiscardOutcome::KeptInBoth
        }

        fn walk_block(&mut self, stmts: &[Stmt]) {
            for stmt in stmts {
                if let Stmt::ExprStmt(expr) = stmt {
                    let _ = self.measure_discarded_expr(expr);
                } else {
                    self.visit_stmt(stmt);
                }
            }
        }
    }

    impl Visit for Estimator<'_, '_, '_> {
        fn visit_stmts(&mut self, stmts: &[Stmt]) {
            self.walk_block(stmts);
        }

        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::ExprStmt(expr) = stmt {
                // Single-statement `ExprStmt` (e.g. direct child of `Labeled`) becomes `{}` when
                // completely dropped, costing 2 bytes relative to full statement deletion.
                if self.measure_discarded_expr(expr) == DiscardOutcome::DroppedInExtraOnly {
                    self.saving -= 2;
                }
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(name) => {
                    if let Some(id) = self.facts.index.get(name.as_str()) {
                        if self.forwarded[id as usize].is_some() {
                            return;
                        }
                        if let Some(anchor) = self.extra[id as usize] {
                            self.saving += self.ident_len_by_id(id) as isize
                                - self.target_len(anchor) as isize;
                        }
                    }
                }
                Expr::Assign(AssignTarget::Ident(name), rhs) => {
                    if let Some(id) = self.facts.index.get(name.as_str()) {
                        if self.forwarded[id as usize].is_some() {
                            return;
                        }
                        if let Some(anchor) = self.extra[id as usize] {
                            let before =
                                self.ident_len_by_id(id) + 1 + self.rhs_len_under_forwarded(rhs);
                            let after = self.target_len(anchor);
                            self.saving += before as isize - after as isize;
                            return;
                        }
                    }
                    self.visit_expr(rhs);
                }
                Expr::Seq(items) => {
                    if let Some((last, prefix)) = items.split_last() {
                        for item in prefix {
                            let _ = self.measure_discarded_expr(item);
                        }
                        self.visit_expr(last);
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }

    let mut est = Estimator {
        params,
        facts,
        forwarded,
        extra,
        default_local_len,
        saving: 0,
    };
    est.walk_block(body);
    est.saving
}

/// Finds additional locals (not already in `forwarded`) whose every write copies one value from
/// a single stable source.
///
/// Splitting a pointer record exposes invariant lanes such as `buf` and `sc`, but loop phis can
/// copy those lanes through a cycle. Every value in such a component remains equal to its one
/// external anchor. A component with a non-copy write, an unknown source, or multiple anchors is
/// kept.
fn forward_copy_components<'a>(
    facts: &AliasFacts<'a, '_>,
    stable_values: &[bool],
    forwarded: &[Option<AliasTarget<'a>>],
) -> Vec<(u32, AliasTarget<'a>)> {
    let n = facts.infos.len();
    let mut eligible = vec![false; n];
    let mut any_eligible = false;
    for (id, info) in facts.infos.iter().enumerate() {
        if info.is_local()
            && !info.is_shadowed()
            && info.whole_writes > 0
            && info.whole_writes as usize == info.aliases.len()
            && info
                .aliases
                .as_slice()
                .iter()
                .all(|s| matches!(s, AliasTarget::Ident(_)))
        {
            eligible[id] = true;
            any_eligible = true;
        }
    }
    if !any_eligible {
        return Vec::new();
    }
    let mut graph: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (id, info) in facts.infos.iter().enumerate() {
        if !eligible[id] {
            continue;
        }
        let id_u32 = id as u32;
        for &source in info.aliases.as_slice() {
            if let AliasTarget::Ident(Some(src_id)) = source {
                if eligible[src_id as usize] {
                    if !graph[id].contains(&src_id) {
                        graph[id].push(src_id);
                    }
                    if !graph[src_id as usize].contains(&id_u32) {
                        graph[src_id as usize].push(id_u32);
                    }
                }
            }
        }
    }

    let mut extra = Vec::new();
    let mut seen = vec![false; n];
    let mut component = Vec::new();
    let mut work = Vec::new();
    for start in 0..n {
        if !eligible[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        component.clear();
        work.clear();
        work.push(start as u32);
        while let Some(id) = work.pop() {
            component.push(id);
            for &peer in &graph[id as usize] {
                if !seen[peer as usize] {
                    seen[peer as usize] = true;
                    work.push(peer);
                }
            }
        }

        let mut anchor: Option<AliasTarget<'a>> = None;
        let mut valid = true;
        'check: for &id in &component {
            for &source in facts.infos[id as usize].aliases.as_slice() {
                let AliasTarget::Ident(Some(src_id)) = source else {
                    valid = false;
                    break 'check;
                };
                if eligible[src_id as usize] {
                    continue;
                }
                let cand = if let Some(fwd) = forwarded[src_id as usize] {
                    fwd
                } else if stable_values[src_id as usize] {
                    source
                } else {
                    valid = false;
                    break 'check;
                };
                match anchor {
                    None => anchor = Some(cand),
                    Some(prev) if prev == cand => {}
                    Some(_) => {
                        valid = false;
                        break 'check;
                    }
                }
            }
        }
        if valid {
            if let Some(anchor) = anchor {
                for &id in &component {
                    if forwarded[id as usize].is_none() {
                        extra.push((id, anchor));
                    }
                }
            }
        }
    }
    extra
}

#[inline]
fn classify_fixed_path<'a>(expr: &'a Expr, index: &LocalIndex<'a>) -> Option<AliasTarget<'a>> {
    match expr {
        Expr::Ident(root) => Some(AliasTarget::Ident(index.get(root.as_str()))),
        Expr::Member(obj, field) => match obj.as_ref() {
            Expr::Ident(root) => Some(AliasTarget::Field(index.get(root.as_str()), field.as_str())),
            Expr::Member(..) if is_fixed_path(obj) => Some(AliasTarget::Deep),
            _ => None,
        },
        _ => None,
    }
}

impl<'a> VisitRef<'a> for AliasFacts<'a, '_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Let(name, Some(init)) => {
                note_binding(name.as_str(), init, false, self);
                self.visit_expr(init);
            }
            Stmt::Lets(declarations) => {
                for (name, init) in declarations {
                    if let Some(init) = init {
                        note_binding(name.as_str(), init, false, self);
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Const(name, init) => {
                note_binding(name.as_str(), init, false, self);
                self.visit_expr(init);
            }
            Stmt::FunctionDecl { name, params, body } => {
                if let Some(id) = self.index.get(name.as_str()) {
                    self.infos[id as usize].flags |= FLAG_SHADOWED;
                }
                for p in params {
                    if let Some(id) = self.index.get(p.as_str()) {
                        self.infos[id as usize].flags |= FLAG_SHADOWED;
                    }
                }
                self.visit_stmts(body);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if let Some(id) = self.index.get(binding.as_str()) {
                    self.infos[id as usize].flags |= FLAG_SHADOWED;
                }
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            _ => walk_stmt_ref(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Assign(target, value) => {
                match target {
                    AssignTarget::Ident(root) => note_binding(root.as_str(), value, true, self),
                    AssignTarget::Member(object, field) => {
                        if is_fixed_path(object) {
                            self.member_writes.insert(field.as_str());
                        }
                    }
                    AssignTarget::Index(..) => {}
                }
                walk_expr_ref(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                match target {
                    AssignTarget::Ident(root) => {
                        if let Some(id) = self.index.get(root.as_str()) {
                            self.infos[id as usize].whole_writes += 1;
                        }
                    }
                    AssignTarget::Member(object, field) => {
                        if is_fixed_path(object) {
                            self.member_writes.insert(field.as_str());
                        }
                    }
                    AssignTarget::Index(..) => {}
                }
                walk_expr_ref(self, expr);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    if let Some(id) = self.index.get(p.as_str()) {
                        self.infos[id as usize].flags |= FLAG_SHADOWED;
                    }
                }
                walk_expr_ref(self, expr);
            }
            Expr::Raw(_) => self.opaque = true,
            _ => walk_expr_ref(self, expr),
        }
    }
}

#[inline]
fn note_binding<'a>(
    name: &'a str,
    value: &'a Expr,
    is_assign: bool,
    facts: &mut AliasFacts<'a, '_>,
) {
    let Some(id) = facts.index.get(name) else {
        return;
    };
    let info = &mut facts.infos[id as usize];
    info.whole_writes += 1;
    if matches!(value, Expr::Object(_)) {
        info.literal_writes += 1;
    }
    if is_assign && info.is_local() && !facts.has_split_literal_write && is_split_literal_rhs(value)
    {
        facts.has_split_literal_write = true;
    }
    if let Some(source) = classify_fixed_path(value, facts.index) {
        info.aliases.push(source);
        if info.is_local() {
            facts.any_local_alias = true;
        }
    }
}

fn path_expr(path: &FixedPath) -> Expr {
    let root = jsast::id(path.root.clone());
    match &path.field {
        Some(field) => jsast::member(root, field.clone()),
        None => root,
    }
}

struct AliasRewriter<'a> {
    aliases: &'a OwnedStrMap<FixedPath>,
    changed: bool,
    may_retrigger: bool,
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
            let mut write = 0usize;
            for read in 0..items.len() {
                if read != write {
                    items.swap(write, read);
                }
                if !self.rewrite_discarded_expr(&mut items[write]) {
                    write += 1;
                }
            }
            if write < items.len() {
                items.truncate(write);
                self.changed = true;
            }
            match items.len() {
                0 => return true,
                1 => {
                    *expr = items.pop().expect("the sequence has one item");
                    self.changed = true;
                    self.may_retrigger = true;
                }
                _ => {}
            }
            return false;
        }
        self.visit_expr_mut(expr);
        false
    }
}

impl VisitMut for AliasRewriter<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut write = 0usize;
        for read in 0..stmts.len() {
            if read != write {
                stmts.swap(write, read);
            }
            if let Stmt::ExprStmt(expr) = &mut stmts[write] {
                if self.rewrite_discarded_expr(expr) {
                    continue;
                }
                write += 1;
                continue;
            }
            self.visit_stmt_mut(&mut stmts[write]);
            write += 1;
        }
        stmts.truncate(write);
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
                    if path.field.is_some() || path.root != *name {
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
                        self.may_retrigger = true;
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
                let mut write = 0usize;
                for read in 0..=last_idx {
                    if read != write {
                        items.swap(write, read);
                    }
                    if read < last_idx {
                        if !self.rewrite_discarded_expr(&mut items[write]) {
                            write += 1;
                        }
                    } else {
                        self.visit_expr_mut(&mut items[write]);
                        write += 1;
                    }
                }
                items.truncate(write);
                if items.len() == 1 {
                    self.changed = true;
                    self.may_retrigger = true;
                    *expr = items.pop().expect("the sequence has one item");
                }
            }
            _ => walk_expr_mut(self, expr),
        }
    }
}

fn rewrite_alias_stmts_in_place(
    stmts: &mut Vec<Stmt>,
    aliases: &OwnedStrMap<FixedPath>,
) -> AliasRewriteStats {
    let mut rewriter = AliasRewriter {
        aliases,
        changed: false,
        may_retrigger: false,
    };
    rewriter.visit_block_mut(stmts);
    AliasRewriteStats {
        changed: rewriter.changed,
        may_retrigger: rewriter.may_retrigger,
    }
}
