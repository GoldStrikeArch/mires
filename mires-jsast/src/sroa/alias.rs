//! Object/array literal freshness, fresh-literal element forwarding, and stable local alias
//! resolution.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, ArgOrElem, ArrowBody, AssignTarget,
    BinOp, Expr, Stmt, Visit, VisitMut,
};

use super::analyze::{
    collect_stmts_with_try_opaque, declared_locals, split_shapes, LocalUse, RawShape,
    TryCatchOpaqueCache, MAX_ARRAY_LEN,
};
use super::SnapshotSink;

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

struct RewriteLiterals;

impl VisitMut for RewriteLiterals {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        walk_expr_mut(self, expr);
        let cur = std::mem::replace(expr, Expr::Undefined);
        *expr = forward_elements(drop_literal_copy(cur));
    }
}

pub(super) fn rewrite_stmt(mut stmt: Stmt) -> Stmt {
    RewriteLiterals.visit_stmt_mut(&mut stmt);
    stmt
}

#[cfg(test)]
pub(super) fn rewrite_expr(mut expr: Expr) -> Expr {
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

struct AliasFacts<'a> {
    locals: &'a BTreeSet<String>,
    whole_writes: BTreeMap<String, usize>,
    literal_writes: BTreeMap<String, usize>,
    aliases: BTreeMap<String, Vec<FixedPath>>,
    member_writes: BTreeSet<String>,
    shadowed: BTreeSet<String>,
    has_split_literal_write: bool,
    opaque: bool,
}

impl<'a> AliasFacts<'a> {
    fn new(locals: &'a BTreeSet<String>) -> Self {
        Self {
            locals,
            whole_writes: BTreeMap::new(),
            literal_writes: BTreeMap::new(),
            aliases: BTreeMap::new(),
            member_writes: BTreeSet::new(),
            shadowed: BTreeSet::new(),
            has_split_literal_write: false,
            opaque: false,
        }
    }

    #[inline]
    fn inc_whole_write(&mut self, name: &str) {
        if let Some(count) = self.whole_writes.get_mut(name) {
            *count += 1;
        } else {
            self.whole_writes.insert(name.to_owned(), 1);
        }
    }

    #[inline]
    fn inc_literal_write(&mut self, name: &str) {
        if let Some(count) = self.literal_writes.get_mut(name) {
            *count += 1;
        } else {
            self.literal_writes.insert(name.to_owned(), 1);
        }
    }

    #[inline]
    fn record_member_write(&mut self, field: &str) {
        if !self.member_writes.contains(field) {
            self.member_writes.insert(field.to_owned());
        }
    }

    #[inline]
    fn record_shadowed(&mut self, name: &str) {
        if !self.shadowed.contains(name) {
            self.shadowed.insert(name.to_owned());
        }
    }
}

/// Outcome of [`forward_stable_aliases_in_place`].
pub(super) struct AliasPassOutcome {
    /// Whether any statement or expression in `decl` was modified.
    pub(super) changed: bool,
    /// Whether multi-write copy-component forwarding (`extra`) was applied.
    pub(super) used_copy_components: bool,
    /// `true` when `decl` was untouched and this pass already proved `split_locals_in_place`
    /// would find no splittable aggregate shapes for the same body.
    pub(super) known_no_split: bool,
    /// Reused `split_shapes` result when `decl` was untouched and `field_shapes` was computed.
    pub(super) precomputed_shapes: Option<BTreeMap<String, RawShape>>,
}

impl AliasPassOutcome {
    const UNCHANGED: Self = Self {
        changed: false,
        used_copy_components: false,
        known_no_split: false,
        precomputed_shapes: None,
    };

    const UNCHANGED_NO_SPLIT: Self = Self {
        changed: false,
        used_copy_components: false,
        known_no_split: true,
        precomputed_shapes: None,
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

pub(super) fn forward_stable_aliases_in_place(
    decl: &mut Stmt,
    allow_copy_components: bool,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> AliasPassOutcome {
    const COPY_COMPONENT_MIN_COMPACT_SAVING: isize = 32;

    let (
        mut forwarded,
        extra,
        known_no_split_if_unchanged,
        precomputed_shapes_if_unchanged,
        locals,
    ) = {
        let Stmt::FunctionDecl { params, body, .. } = &*decl else {
            return AliasPassOutcome::UNCHANGED;
        };
        let locals = declared_locals(body);
        if locals.is_empty() {
            return AliasPassOutcome::UNCHANGED_NO_SPLIT;
        }
        let mut facts = AliasFacts::new(&locals);
        collect_alias_stmts(body, &mut facts);
        if facts.opaque {
            return AliasPassOutcome::UNCHANGED_NO_SPLIT;
        }
        if facts.aliases.is_empty() {
            return if facts.has_split_literal_write {
                AliasPassOutcome::UNCHANGED
            } else {
                AliasPassOutcome::UNCHANGED_NO_SPLIT
            };
        }
        let try_opaque = try_cache.get(body);
        let is_shadowed =
            |ident: &str| facts.shadowed.contains(ident) || try_opaque.contains(ident);

        let stable_roots: BTreeSet<&str> = locals
            .iter()
            .filter(|local| {
                !is_shadowed(local)
                    && facts.whole_writes.get(*local) == Some(&1)
                    && facts.literal_writes.get(*local) == Some(&1)
            })
            .map(String::as_str)
            .collect();
        let stable_values: BTreeSet<&str> = locals
            .iter()
            .filter(|local| {
                !is_shadowed(local)
                    && facts.whole_writes.get(*local) == Some(&1)
                    && !facts.aliases.contains_key(*local)
            })
            .map(String::as_str)
            .chain(
                params
                    .iter()
                    .filter(|param| !is_shadowed(param) && !facts.whole_writes.contains_key(*param))
                    .map(String::as_str),
            )
            .collect();

        // Lazily run `collect_stmts` + `split_shapes` only if a single-field alias actually
        // reaches the private-root shape check, skipping it entirely for functions with no
        // eligible field-snapshot aliases.
        let mut field_shapes: Option<(BTreeMap<String, LocalUse>, BTreeMap<String, RawShape>)> =
            None;
        let mut forwarded: BTreeMap<String, FixedPath> = BTreeMap::new();

        // O(A) path-compressed resolution over single-write alias chains (out-degree <= 1).
        enum ResolveState {
            Visiting,
            Unresolvable,
            Resolved(FixedPath),
        }
        let mut resolved: BTreeMap<&str, ResolveState> = BTreeMap::new();
        let mut chain: Vec<(&str, &FixedPath)> = Vec::new();
        for start in facts.aliases.keys() {
            let start_str = start.as_str();
            if resolved.contains_key(start_str) {
                continue;
            }
            chain.clear();
            let mut cur = start_str;
            let mut terminal_direct: Option<FixedPath> = None;
            let mut parent_base: Option<FixedPath> = None;
            loop {
                if let Some(state) = resolved.get(cur) {
                    if let ResolveState::Resolved(path) = state {
                        parent_base = Some(path.clone());
                    }
                    break;
                }
                if !locals.contains(cur)
                    || is_shadowed(cur)
                    || facts.whole_writes.get(cur) != Some(&1)
                {
                    break;
                }
                let Some(sources) = facts.aliases.get(cur) else {
                    break;
                };
                let [source] = sources.as_slice() else {
                    break;
                };
                resolved.insert(cur, ResolveState::Visiting);
                chain.push((cur, source));
                if stable_roots.contains(source.root.as_str())
                    || (source.fields.is_empty() && stable_values.contains(source.root.as_str()))
                {
                    terminal_direct = Some(source.clone());
                    break;
                }
                cur = source.root.as_str();
            }

            let mut cur_parent = parent_base;
            let mut first = true;
            for (alias, source) in chain.drain(..).rev() {
                let canonical = if first {
                    first = false;
                    if let Some(direct) = terminal_direct.take() {
                        Some(direct)
                    } else {
                        cur_parent.as_ref().map(|parent| {
                            let mut c = parent.clone();
                            c.fields.extend(source.fields.iter().cloned());
                            c
                        })
                    }
                } else {
                    cur_parent.as_ref().map(|parent| {
                        let mut c = parent.clone();
                        c.fields.extend(source.fields.iter().cloned());
                        c
                    })
                };
                let valid_canonical = canonical.and_then(|canonical| {
                    if !canonical.fields.is_empty() {
                        let [field] = canonical.fields.as_slice() else {
                            return None;
                        };
                        if !stable_roots.contains(canonical.root.as_str())
                            || facts.member_writes.contains(field)
                        {
                            return None;
                        }
                        let (uses, private_shapes) = field_shapes.get_or_insert_with(|| {
                            let mut uses: BTreeMap<String, LocalUse> = locals
                                .iter()
                                .map(|local| (local.clone(), LocalUse::default()))
                                .collect();
                            collect_stmts_with_try_opaque(body, &mut uses, try_opaque);
                            let private_shapes = split_shapes(body, &uses, true);
                            (uses, private_shapes)
                        });
                        if !matches!(
                            private_shapes.get(&canonical.root),
                            Some(RawShape::Object(_))
                        ) || !uses[&canonical.root]
                            .as_object()
                            .is_some_and(|obj| obj.written.iter().all(|fs| fs.contains(field)))
                        {
                            return None;
                        }
                    }
                    Some(canonical)
                });
                if let Some(canonical) = valid_canonical {
                    cur_parent = Some(canonical.clone());
                    forwarded.insert(alias.to_owned(), canonical.clone());
                    resolved.insert(alias, ResolveState::Resolved(canonical));
                } else {
                    cur_parent = None;
                    resolved.insert(alias, ResolveState::Unresolvable);
                }
            }
        }

        let extra = if allow_copy_components {
            forward_copy_components(&locals, &facts, try_opaque, &stable_values, &forwarded)
        } else {
            BTreeMap::new()
        };
        let params_disjoint = params.iter().all(|p| !locals.contains(p));
        let precomputed_shapes = if params_disjoint {
            field_shapes.map(|(_, shapes)| shapes)
        } else {
            None
        };
        let known_no_split = !facts.has_split_literal_write
            || precomputed_shapes
                .as_ref()
                .is_some_and(|shapes| shapes.values().all(RawShape::is_empty));
        let precomputed_shapes = if known_no_split {
            None
        } else {
            precomputed_shapes
        };
        (forwarded, extra, known_no_split, precomputed_shapes, locals)
    };

    let mut used_copy_components = false;
    if !extra.is_empty() {
        let Stmt::FunctionDecl { params, body, .. } = &*decl else {
            unreachable!("decl was matched as FunctionDecl above");
        };
        let saving = estimate_copy_component_saving(params, body, &locals, &forwarded, &extra);
        // Small raw substitutions can grow once the complete artifact is compressed.
        if saving >= COPY_COMPONENT_MIN_COMPACT_SAVING {
            forwarded.extend(extra);
            used_copy_components = true;
        }
    }
    if forwarded.is_empty() {
        return AliasPassOutcome {
            changed: false,
            used_copy_components: false,
            known_no_split: known_no_split_if_unchanged,
            precomputed_shapes: precomputed_shapes_if_unchanged,
        };
    }
    let Stmt::FunctionDecl { name, params, body } = decl else {
        unreachable!("decl was matched as FunctionDecl above");
    };
    snapshot.capture_fn(name, params, body);
    let changed = rewrite_alias_stmts_in_place(body, &forwarded);
    AliasPassOutcome {
        changed,
        used_copy_components: changed && used_copy_components,
        known_no_split: !changed && known_no_split_if_unchanged,
        precomputed_shapes: if changed {
            None
        } else {
            precomputed_shapes_if_unchanged
        },
    }
}

/// Analytic compact-byte saving from extending `forwarded` with `extra` copy-component aliases,
/// computed in a single read-only `O(AST)` pass without cloning or pretty-printing the function.
fn estimate_copy_component_saving(
    params: &[String],
    body: &[Stmt],
    locals: &BTreeSet<String>,
    forwarded: &BTreeMap<String, FixedPath>,
    extra: &BTreeMap<String, FixedPath>,
) -> isize {
    /// Number of valid 1-char local identifier spellings (`LOCAL_FIRST` in `minify.rs`).
    const SINGLE_CHAR_SLOTS: usize = 53;

    let total_locals = locals.len() + params.len();
    let default_local_len = if total_locals <= SINGLE_CHAR_SLOTS {
        1
    } else {
        2
    };

    struct Estimator<'a> {
        params: &'a [String],
        locals: &'a BTreeSet<String>,
        forwarded: &'a BTreeMap<String, FixedPath>,
        extra: &'a BTreeMap<String, FixedPath>,
        default_local_len: usize,
        saving: isize,
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum DiscardOutcome {
        DroppedInBoth,
        DroppedInExtraOnly,
        KeptInBoth,
    }

    impl Estimator<'_> {
        fn ident_len(&self, name: &str) -> usize {
            if let Some(pos) = self.params.iter().position(|p| p == name) {
                if pos < SINGLE_CHAR_SLOTS {
                    1
                } else {
                    2
                }
            } else if self.locals.contains(name) {
                self.default_local_len
            } else {
                name.len()
            }
        }

        fn path_len(&self, path: &FixedPath) -> usize {
            self.ident_len(&path.root) + path.fields.iter().map(|f| 1 + f.len()).sum::<usize>()
        }

        fn rhs_len_under_forwarded(&self, rhs: &Expr) -> usize {
            match rhs {
                Expr::Ident(src) => match self.forwarded.get(src) {
                    Some(path) => self.path_len(path),
                    None => self.ident_len(src),
                },
                _ => self.default_local_len,
            }
        }

        fn measure_discarded_expr(&mut self, expr: &Expr) -> DiscardOutcome {
            if let Expr::Assign(AssignTarget::Ident(name), rhs) = expr {
                if self.forwarded.contains_key(name) {
                    return DiscardOutcome::DroppedInBoth;
                }
                if self.extra.contains_key(name) {
                    // Dropping `name=rhs;` (or `name=rhs,` inside a sequence) saves the assignment
                    // tokens plus one separator byte (`;` or `,`).
                    let bytes = self.ident_len(name) + 1 + self.rhs_len_under_forwarded(rhs) + 1;
                    self.saving += bytes as isize;
                    return DiscardOutcome::DroppedInExtraOnly;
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

    impl Visit for Estimator<'_> {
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
                    if self.forwarded.contains_key(name) {
                        return;
                    }
                    if let Some(anchor) = self.extra.get(name) {
                        self.saving +=
                            self.ident_len(name) as isize - self.path_len(anchor) as isize;
                    }
                }
                Expr::Assign(AssignTarget::Ident(name), rhs) => {
                    if self.forwarded.contains_key(name) {
                        return;
                    }
                    if let Some(anchor) = self.extra.get(name) {
                        let before = self.ident_len(name) + 1 + self.rhs_len_under_forwarded(rhs);
                        let after = self.path_len(anchor);
                        self.saving += before as isize - after as isize;
                        return;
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
        locals,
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
fn forward_copy_components(
    locals: &BTreeSet<String>,
    facts: &AliasFacts<'_>,
    try_opaque: &BTreeSet<String>,
    stable_values: &BTreeSet<&str>,
    forwarded: &BTreeMap<String, FixedPath>,
) -> BTreeMap<String, FixedPath> {
    let eligible: BTreeSet<&str> = facts
        .aliases
        .iter()
        .filter(|(name, sources)| {
            locals.contains(*name)
                && !facts.shadowed.contains(*name)
                && !try_opaque.contains(*name)
                && facts.whole_writes.get(*name) == Some(&sources.len())
                && sources.iter().all(|source| source.fields.is_empty())
        })
        .map(|(name, _)| name.as_str())
        .collect();
    if eligible.is_empty() {
        return BTreeMap::new();
    }
    let mut graph: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for &name in &eligible {
        for source in &facts.aliases[name] {
            let root = source.root.as_str();
            if eligible.contains(root) {
                graph.entry(name).or_default().push(root);
                graph.entry(root).or_default().push(name);
            }
        }
    }

    let mut extra = BTreeMap::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for &start in &eligible {
        if !seen.insert(start) {
            continue;
        }
        let mut component = Vec::new();
        let mut work = vec![start];
        while let Some(name) = work.pop() {
            component.push(name);
            if let Some(peers) = graph.get(name) {
                for &peer in peers {
                    if seen.insert(peer) {
                        work.push(peer);
                    }
                }
            }
        }

        let mut anchors = BTreeSet::new();
        let mut valid = true;
        for &name in &component {
            for source in &facts.aliases[name] {
                if eligible.contains(source.root.as_str()) {
                    continue;
                }
                if let Some(anchor) = forwarded.get(&source.root) {
                    anchors.insert(anchor.clone());
                } else if stable_values.contains(source.root.as_str()) {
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
                if !forwarded.contains_key(name) {
                    extra.insert(name.to_owned(), anchor.clone());
                }
            }
        }
    }
    extra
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

impl Visit for AliasFacts<'_> {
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
                self.record_shadowed(name);
                for p in params {
                    self.record_shadowed(p);
                }
                self.visit_stmts(body);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.record_shadowed(binding);
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Assign(target, value) => {
                if let Some(path) = fixed_path_target(target) {
                    if let Some(field) = path.fields.last() {
                        self.record_member_write(field);
                    } else {
                        if !self.has_split_literal_write
                            && self.locals.contains(&path.root)
                            && is_split_literal_expr(value)
                        {
                            self.has_split_literal_write = true;
                        }
                        note_binding(&path.root, value, self);
                    }
                }
                walk_expr(self, expr);
            }
            Expr::CompoundAssign(_, target, _) => {
                if let Some(path) = fixed_path_target(target) {
                    if let Some(field) = path.fields.last() {
                        self.record_member_write(field);
                    } else {
                        self.inc_whole_write(&path.root);
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    self.record_shadowed(p);
                }
                walk_expr(self, expr);
            }
            Expr::Raw(_) => self.opaque = true,
            _ => walk_expr(self, expr),
        }
    }
}

fn is_split_literal_expr(value: &Expr) -> bool {
    match value {
        Expr::Object(_) => true,
        Expr::Array(elems) => {
            !elems.is_empty()
                && elems.len() <= MAX_ARRAY_LEN
                && !elems.iter().any(ArgOrElem::is_spread)
        }
        _ => false,
    }
}

fn collect_alias_stmts(stmts: &[Stmt], facts: &mut AliasFacts<'_>) {
    facts.visit_stmts(stmts);
}

fn note_binding(name: &str, value: &Expr, facts: &mut AliasFacts<'_>) {
    facts.inc_whole_write(name);
    if matches!(value, Expr::Object(_)) {
        facts.inc_literal_write(name);
    }
    if let Some(source) = fixed_path(value) {
        if let Some(list) = facts.aliases.get_mut(name) {
            list.push(source);
        } else {
            facts.aliases.insert(name.to_owned(), vec![source]);
        }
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
