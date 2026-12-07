//! Object/array literal freshness, fresh-literal element forwarding, and stable local alias
//! resolution.

use std::collections::{BTreeMap, BTreeSet};

use crate::jsast::{
    self, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut, ArgOrElem, ArrowBody, AssignTarget,
    BinOp, Expr, Stmt, Visit, VisitMut,
};
use rcgjs_object::opts::{EcmaTarget, StrRepr};

use super::analyze::{
    collect_stmts_with_try_opaque, declared_locals, split_shapes, LocalUse, RawShape,
    TryCatchOpaqueCache,
};
use super::{sroa_compact_len_consumed, sroa_compact_len_ref, SnapshotSink};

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

/// Outcome of [`forward_stable_aliases_in_place`].
pub(super) struct AliasPassOutcome {
    /// Whether any statement or expression in `decl` was modified.
    pub(super) changed: bool,
    /// `true` when `decl` was untouched and this pass already proved `split_locals_in_place`
    /// would find no splittable aggregate shapes for the same body.
    pub(super) known_no_split: bool,
}

impl AliasPassOutcome {
    const UNCHANGED: Self = Self {
        changed: false,
        known_no_split: false,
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
    forward_stable_aliases_in_place(
        &mut decl,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
        &mut try_cache,
        &mut SnapshotSink::Skip,
    );
    decl
}

pub(super) fn forward_stable_aliases_in_place(
    decl: &mut Stmt,
    target: EcmaTarget,
    str_repr: StrRepr,
    allow_copy_components: bool,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> AliasPassOutcome {
    const COPY_COMPONENT_MIN_COMPACT_SAVING: u64 = 32;

    let (mut forwarded, extra, empty_split_shapes) = {
        let Stmt::FunctionDecl { params, body, .. } = &*decl else {
            return AliasPassOutcome::UNCHANGED;
        };
        let locals = declared_locals(body);
        if locals.is_empty() {
            return AliasPassOutcome::UNCHANGED;
        }
        let mut facts = AliasFacts::default();
        collect_alias_stmts(body, &mut facts);
        if facts.opaque || facts.aliases.is_empty() {
            return AliasPassOutcome::UNCHANGED;
        }
        let try_opaque = try_cache.get(body);
        let is_shadowed =
            |ident: &str| facts.shadowed.contains(ident) || try_opaque.contains(ident);

        let stable_roots: BTreeSet<String> = locals
            .iter()
            .filter(|local| {
                !is_shadowed(local)
                    && facts.whole_writes.get(*local) == Some(&1)
                    && facts.literal_writes.get(*local) == Some(&1)
            })
            .cloned()
            .collect();
        let stable_values: BTreeSet<String> = locals
            .iter()
            .filter(|local| {
                !is_shadowed(local)
                    && facts.whole_writes.get(*local) == Some(&1)
                    && !facts.aliases.contains_key(*local)
            })
            .cloned()
            .chain(
                params
                    .iter()
                    .filter(|param| !is_shadowed(param) && !facts.whole_writes.contains_key(*param))
                    .cloned(),
            )
            .collect();

        // Lazily run `collect_stmts` + `split_shapes` only if a single-field alias actually
        // reaches the private-root shape check, skipping it entirely for functions with no
        // eligible field-snapshot aliases.
        let mut field_shapes: Option<(BTreeMap<String, LocalUse>, BTreeMap<String, RawShape>)> =
            None;
        let mut forwarded: BTreeMap<String, FixedPath> = BTreeMap::new();
        for _ in 0..facts.aliases.len() {
            let mut changed = false;
            for (alias, sources) in &facts.aliases {
                if forwarded.contains_key(alias)
                    || !locals.contains(alias)
                    || is_shadowed(alias)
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
                        || facts.member_writes.contains(field)
                    {
                        continue;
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
                        .is_some_and(|obj| obj.written.iter().all(|fields| fields.contains(field)))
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
        let extra = if allow_copy_components {
            forward_copy_components(&locals, &facts, try_opaque, &stable_values, &forwarded)
        } else {
            BTreeMap::new()
        };
        let empty_split_shapes = field_shapes.as_ref().is_some_and(|(_, shapes)| {
            shapes.values().all(RawShape::is_empty) && params.iter().all(|p| !locals.contains(p))
        });
        (forwarded, extra, empty_split_shapes)
    };

    if !extra.is_empty() {
        let direct_cost = if forwarded.is_empty() {
            sroa_compact_len_ref(decl, target, str_repr)
        } else {
            let Stmt::FunctionDecl { name, params, body } = &*decl else {
                unreachable!("decl was matched as FunctionDecl above");
            };
            alias_compact_cost(name, params, body, &forwarded, target, str_repr)
        };
        let mut with_components = forwarded.clone();
        with_components.extend(extra);
        let component_cost = {
            let Stmt::FunctionDecl { name, params, body } = &*decl else {
                unreachable!("decl was matched as FunctionDecl above");
            };
            alias_compact_cost(name, params, body, &with_components, target, str_repr)
        };
        // Small raw substitutions can grow once the complete artifact is compressed.
        if direct_cost >= component_cost.saturating_add(COPY_COMPONENT_MIN_COMPACT_SAVING) {
            forwarded = with_components;
        }
    }
    if forwarded.is_empty() {
        return AliasPassOutcome {
            changed: false,
            known_no_split: empty_split_shapes,
        };
    }
    let Stmt::FunctionDecl { name, params, body } = decl else {
        unreachable!("decl was matched as FunctionDecl above");
    };
    snapshot.capture_fn(name, params, body);
    let changed = rewrite_alias_stmts_in_place(body, &forwarded);
    AliasPassOutcome {
        changed,
        known_no_split: !changed && empty_split_shapes,
    }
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
    sroa_compact_len_consumed(candidate, target, str_repr)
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
    facts: &AliasFacts,
    try_opaque: &BTreeSet<String>,
    stable_values: &BTreeSet<String>,
    forwarded: &BTreeMap<String, FixedPath>,
) -> BTreeMap<String, FixedPath> {
    let eligible: BTreeSet<String> = facts
        .aliases
        .iter()
        .filter(|(name, sources)| {
            locals.contains(*name)
                && !facts.shadowed.contains(*name)
                && !try_opaque.contains(*name)
                && facts.whole_writes.get(*name) == Some(&sources.len())
                && sources.iter().all(|source| source.fields.is_empty())
        })
        .map(|(name, _)| name.clone())
        .collect();
    if eligible.is_empty() {
        return BTreeMap::new();
    }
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

    let mut extra = BTreeMap::new();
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
                if !forwarded.contains_key(&name) {
                    extra.insert(name, anchor.clone());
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
