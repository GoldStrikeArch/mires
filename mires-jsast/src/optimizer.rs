//! Conservative item-local JavaScript simplification.
//!
//! This pass only uses facts visible in the backend's own AST. Raw JavaScript, calls, property
//! reads, allocation, and mutation are opaque and effectful.

use std::ops::ControlFlow;

use crate::jsast::{
    try_walk_assign_target, try_walk_expr, try_walk_stmt, walk_expr_mut, ArrowBody, AssignTarget,
    BinOp, Expr, Stmt, SwitchCase, TryVisit, UnOp, VisitMut,
};
use rcgjs_object::opts::OptimizerMode;

struct SimplifyCtx {
    structural_changed: bool,
    decls_changed: bool,
    saw_kept_tail_after_terminal: bool,
}

impl SimplifyCtx {
    fn new() -> Self {
        Self {
            structural_changed: false,
            decls_changed: false,
            saw_kept_tail_after_terminal: false,
        }
    }

    #[inline]
    fn any_changed(&self) -> bool {
        self.structural_changed || self.decls_changed
    }
}

/// Simplifies `decl` when optimization is enabled and reports whether any rule fired, without
/// cloning the AST.
pub fn optimize_tracked(mut decl: Stmt, mode: OptimizerMode) -> (Stmt, bool) {
    if mode == OptimizerMode::Off {
        return (decl, false);
    }

    let mut any_changed = false;
    loop {
        let mut ctx = SimplifyCtx::new();
        if !simplify_stmt_in_place(&mut decl, false, &mut ctx) {
            decl = Stmt::Block(Vec::new());
            ctx.structural_changed = true;
        }
        if !ctx.any_changed() {
            return (decl, any_changed);
        }
        any_changed = true;
        // `remove_unused_decls` only deletes declarations with zero-identifier droppable
        // initializers. When no structural simplification fired and no terminal statement kept a
        // trailing scope-binding tail, a second full-AST pass cannot unlock any further change.
        if !ctx.structural_changed && !ctx.saw_kept_tail_after_terminal {
            return (decl, true);
        }
    }
}

#[inline]
fn stmt_has_droppable_decl(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let(_, None) => true,
        Stmt::Let(_, Some(init)) | Stmt::Const(_, init) => strictly_droppable(init),
        Stmt::Lets(decls) => decls
            .iter()
            .any(|(_, init)| init.as_ref().is_none_or(strictly_droppable)),
        _ => false,
    }
}

fn simplify_stmts_in_place(stmts: &mut Vec<Stmt>, locals: bool, ctx: &mut SimplifyCtx) {
    // Declarations after a terminal statement can still be observed. Functions are hoisted, and
    // `let`/`const` establish a temporal dead zone for earlier reads. Keep walking such a tail;
    // unused-declaration cleanup may remove a binding only after seeing every use in the scope.
    let len = stmts.len();
    let mut write = 0usize;
    let mut pending_loc = None;
    let mut has_droppable_decl = false;
    let mut read = 0usize;
    while read < len {
        if matches!(stmts[read], Stmt::Loc(_)) {
            let Stmt::Loc(loc) = std::mem::replace(&mut stmts[read], Stmt::Block(Vec::new()))
            else {
                unreachable!()
            };
            if pending_loc.replace(loc).is_some() {
                ctx.structural_changed = true;
            }
            read += 1;
            continue;
        }
        if !simplify_stmt_in_place(&mut stmts[read], locals, ctx) {
            ctx.structural_changed = true;
            pending_loc = None;
            read += 1;
            continue;
        }
        if let Some(loc) = pending_loc.take() {
            // `write < read` is guaranteed because at least one `Stmt::Loc` was consumed before
            // `read`.
            stmts[write] = Stmt::Loc(loc);
            write += 1;
        }
        if read != write {
            stmts.swap(write, read);
        }
        let terminal = terminates(&stmts[write]);
        if locals && !has_droppable_decl && stmt_has_droppable_decl(&stmts[write]) {
            has_droppable_decl = true;
        }
        write += 1;
        read += 1;
        if terminal && read < len {
            if stmts[read..].iter().any(contains_scope_binding) {
                ctx.saw_kept_tail_after_terminal = true;
            } else {
                ctx.structural_changed = true;
                break;
            }
        }
    }
    if pending_loc.is_some() {
        ctx.structural_changed = true;
    }
    stmts.truncate(write);
    if locals && has_droppable_decl {
        remove_unused_decls_in_place(stmts, ctx);
    }
}

/// Walks statements only (ignoring expressions) to check a statement-level predicate.
fn any_stmt_shallow(stmt: &Stmt, pred: fn(&Stmt) -> bool, recurse_try: bool) -> bool {
    struct Check {
        pred: fn(&Stmt) -> bool,
        recurse_try: bool,
    }
    impl TryVisit for Check {
        type Break = ();

        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if (self.pred)(stmt) {
                return ControlFlow::Break(());
            }
            match stmt {
                Stmt::TryCatch { body, handler, .. } if self.recurse_try => {
                    self.visit_stmts(body)?;
                    self.visit_stmts(handler)
                }
                Stmt::If(_, then, els) => {
                    self.visit_stmts(then)?;
                    if let Some(els) = els {
                        self.visit_stmts(els)?;
                    }
                    ControlFlow::Continue(())
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        self.visit_stmts(case.body())?;
                    }
                    ControlFlow::Continue(())
                }
                Stmt::Labeled(_, inner) => self.visit_stmt(inner),
                Stmt::LoopForever(body) | Stmt::Block(body) | Stmt::While(_, body) => {
                    self.visit_stmts(body)
                }
                _ => ControlFlow::Continue(()),
            }
        }

        fn visit_expr(&mut self, _: &Expr) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }
    Check { pred, recurse_try }.visit_stmt(stmt).is_break()
}

/// Whether removing this statement could remove a binding visible before it executes.
fn contains_scope_binding(stmt: &Stmt) -> bool {
    any_stmt_shallow(
        stmt,
        |s| {
            matches!(
                s,
                Stmt::TryCatch { .. }
                    | Stmt::Let(..)
                    | Stmt::Lets(..)
                    | Stmt::Const(..)
                    | Stmt::FunctionDecl { .. }
            )
        },
        false,
    )
}

/// Simplifies `stmt` in place. Returns `false` if the statement should be deleted.
fn simplify_stmt_in_place(stmt: &mut Stmt, locals: bool, ctx: &mut SimplifyCtx) -> bool {
    match stmt {
        Stmt::ExprStmt(expr) => {
            simplify_expr_in_place(expr, ctx);
            if matches!(expr, Expr::Array(_) | Expr::Object(_)) && strictly_droppable(expr) {
                ctx.structural_changed = true;
                return false;
            }
        }
        Stmt::Let(_, Some(init)) | Stmt::Const(_, init) | Stmt::Throw(init) => {
            simplify_expr_in_place(init, ctx);
        }
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(expr) = init {
                    simplify_expr_in_place(expr, ctx);
                }
            }
        }
        Stmt::Return(Some(value)) => simplify_expr_in_place(value, ctx),
        Stmt::If(test, then, els) => {
            simplify_expr_in_place(test, ctx);
            // Check `literal_truthiness` first so non-literal `if` chains never walk subtrees
            // checking Annex B bindings.
            if let Some(taken) = literal_truthiness(test) {
                // In a classic script, Annex B gives a block-level function declaration an
                // enclosing var-like binding even when its branch never executes. Removing the
                // surrounding control flow can therefore turn `undefined` into a ReferenceError.
                // Raw syntax is equally opaque, so keep the statement whenever either branch may
                // carry such a binding.
                let annex_b = then.iter().any(contains_annex_b_binding)
                    || els.iter().flatten().any(contains_annex_b_binding);
                if !annex_b {
                    ctx.structural_changed = true;
                    return match (taken, els.take()) {
                        // Keep the branch's lexical scope: flattening a `let` into its parent can
                        // collide with a declaration that was valid outside the original block.
                        (true, _) => {
                            let mut taken_then = std::mem::take(then);
                            simplify_stmts_in_place(&mut taken_then, true, ctx);
                            *stmt = Stmt::Block(taken_then);
                            true
                        }
                        (false, Some(mut taken_els)) => {
                            simplify_stmts_in_place(&mut taken_els, true, ctx);
                            *stmt = Stmt::Block(taken_els);
                            true
                        }
                        (false, None) => false,
                    };
                }
            }
            simplify_stmts_in_place(then, true, ctx);
            if let Some(els) = els {
                simplify_stmts_in_place(els, true, ctx);
            }
        }
        Stmt::Switch(disc, cases) => {
            simplify_expr_in_place(disc, ctx);
            for case in cases.iter_mut() {
                match case {
                    SwitchCase::Cases { first, rest, body } => {
                        simplify_expr_in_place(first, ctx);
                        for test in rest.iter_mut() {
                            simplify_expr_in_place(test, ctx);
                        }
                        simplify_stmts_in_place(body, true, ctx);
                    }
                    SwitchCase::Default { body } => {
                        simplify_stmts_in_place(body, true, ctx);
                    }
                }
            }
            if let Some(selected) = select_switch(disc, cases) {
                ctx.structural_changed = true;
                *stmt = selected;
            }
        }
        Stmt::Labeled(_, inner) => {
            if !simplify_stmt_in_place(inner, locals, ctx) {
                ctx.structural_changed = true;
                **inner = Stmt::Block(Vec::new());
            }
        }
        Stmt::LoopForever(body) => simplify_stmts_in_place(body, true, ctx),
        Stmt::While(test, body) => {
            simplify_expr_in_place(test, ctx);
            if literal_truthiness(test) == Some(false) && !body.iter().any(contains_annex_b_binding)
            {
                ctx.structural_changed = true;
                return false;
            }
            simplify_stmts_in_place(body, true, ctx);
        }
        Stmt::FunctionDecl { body, .. } => simplify_stmts_in_place(body, true, ctx),
        Stmt::TryCatch { body, handler, .. } => {
            simplify_stmts_in_place(body, locals, ctx);
            simplify_stmts_in_place(handler, locals, ctx);
        }
        Stmt::Block(body) => simplify_stmts_in_place(body, locals, ctx),
        Stmt::Let(_, None)
        | Stmt::Return(None)
        | Stmt::Continue(_)
        | Stmt::Break(_)
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Loc(_) => {}
    }
    true
}

/// Whether removing this syntax could remove a classic-script Annex-B binding.
fn contains_annex_b_binding(stmt: &Stmt) -> bool {
    any_stmt_shallow(stmt, |s| matches!(s, Stmt::FunctionDecl { .. }), true)
}

fn simplify_expr_in_place(expr: &mut Expr, ctx: &mut SimplifyCtx) {
    struct ExprSimplifier<'a>(&'a mut SimplifyCtx);
    impl VisitMut for ExprSimplifier<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Arrow(_, ArrowBody::Block(body)) = expr {
                simplify_stmts_in_place(body, true, self.0);
                return;
            }
            walk_expr_mut(self, expr);
            match expr {
                Expr::Unary(UnOp::Not, operand) => {
                    if let Some(value) = literal_truthiness(operand) {
                        self.0.structural_changed = true;
                        *expr = Expr::Bool(!value);
                    }
                }
                Expr::Unary(UnOp::Neg, operand) => {
                    if let Expr::Num(value) = &**operand {
                        if value.is_finite() {
                            let folded = -*value;
                            self.0.structural_changed = true;
                            *expr = Expr::Num(folded);
                        }
                    }
                }
                Expr::Unary(UnOp::Pos, operand) => {
                    if let Expr::Num(value) = &**operand {
                        if value.is_finite() {
                            let folded = *value;
                            self.0.structural_changed = true;
                            *expr = Expr::Num(folded);
                        }
                    }
                }
                Expr::Binary(op @ (BinOp::And | BinOp::Or), lhs, _) => {
                    let take_rhs = match (*op, literal_truthiness(lhs)) {
                        (BinOp::And, Some(true)) | (BinOp::Or, Some(false)) => Some(true),
                        (BinOp::And, Some(false)) | (BinOp::Or, Some(true)) => Some(false),
                        _ => None,
                    };
                    if let Some(take_rhs) = take_rhs {
                        let Expr::Binary(_, lhs, rhs) = std::mem::replace(expr, Expr::Undefined)
                        else {
                            unreachable!()
                        };
                        self.0.structural_changed = true;
                        *expr = if take_rhs { *rhs } else { *lhs };
                    }
                }
                Expr::Binary(op, lhs, rhs) => {
                    if let Some(folded) = fold_binary_literals(*op, lhs, rhs) {
                        self.0.structural_changed = true;
                        *expr = folded;
                    }
                }
                Expr::Cond(test, _, _) => {
                    if let Some(taken) = literal_truthiness(test) {
                        let Expr::Cond(_, consequent, alternate) =
                            std::mem::replace(expr, Expr::Undefined)
                        else {
                            unreachable!()
                        };
                        self.0.structural_changed = true;
                        *expr = if taken { *consequent } else { *alternate };
                    }
                }
                _ => {}
            }
        }
    }
    ExprSimplifier(ctx).visit_expr_mut(expr);
}

/// Folds operations whose JavaScript result follows directly from two primitive literals.
///
/// Number arithmetic is limited to finite results. This deliberately leaves `NaN`, infinities,
/// integer coercions, loose equality, mixed string coercions, and BigInt to JavaScript.
fn fold_binary_literals(op: BinOp, lhs: &Expr, rhs: &Expr) -> Option<Expr> {
    if let (Expr::Num(lhs), Expr::Num(rhs)) = (lhs, rhs) {
        let number = match op {
            BinOp::Add => Some(lhs + rhs),
            BinOp::Sub => Some(lhs - rhs),
            BinOp::Mul => Some(lhs * rhs),
            BinOp::Div => Some(lhs / rhs),
            BinOp::Rem => Some(lhs % rhs),
            _ => None,
        };
        if let Some(number) = number.filter(|number| number.is_finite()) {
            return Some(Expr::Num(number));
        }
        let comparison = match op {
            BinOp::StrictEq => Some(!lhs.is_nan() && !rhs.is_nan() && lhs == rhs),
            BinOp::StrictNe => Some(lhs.is_nan() || rhs.is_nan() || lhs != rhs),
            BinOp::Lt => Some(lhs < rhs),
            BinOp::Le => Some(lhs <= rhs),
            BinOp::Gt => Some(lhs > rhs),
            BinOp::Ge => Some(lhs >= rhs),
            _ => None,
        };
        return comparison.map(Expr::Bool);
    }

    match (op, lhs, rhs) {
        (BinOp::Add, Expr::Str(lhs), Expr::Str(rhs)) => {
            let mut value = String::with_capacity(lhs.len() + rhs.len());
            value.push_str(lhs);
            value.push_str(rhs);
            Some(Expr::Str(value))
        }
        (BinOp::StrictEq | BinOp::StrictNe, lhs, rhs) => {
            let (Some(lv), Some(rv)) = (literal_value(lhs), literal_value(rhs)) else {
                return None;
            };
            let equal = lv == rv;
            Some(Expr::Bool(if op == BinOp::StrictEq {
                equal
            } else {
                !equal
            }))
        }
        _ => None,
    }
}

/// JavaScript truthiness for syntax that is guaranteed to evaluate without an observable effect.
fn literal_truthiness(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Bool(value) => Some(*value),
        Expr::Num(value) => Some(*value != 0.0 && !value.is_nan()),
        Expr::Str(value) => Some(!value.is_empty()),
        Expr::Null | Expr::Undefined => Some(false),
        // Raw numbers may be valid non-decimal literals, and BigInt parsing is deliberately left
        // to JavaScript. Guessing at either would make this pass less conservative than its name.
        _ => None,
    }
}

/// Selects one switch group only when strict equality is unambiguous and no fallthrough exists.
///
/// A grouped [`SwitchCase`] may represent several fallthrough labels with one body, but bodies
/// themselves may also fall through into the next group. The latter is declined because replacing
/// the switch would have to concatenate scopes and rewrite an unlabeled `break`.
fn select_switch(disc: &Expr, cases: &[SwitchCase]) -> Option<Stmt> {
    let disc = literal_value(disc)?;
    // All case clauses share one lexical environment. Removing the unselected clauses could
    // remove a TDZ or shadowing effect even though their bodies never run.
    if cases.iter().any(|case| {
        case.body()
            .iter()
            .any(|stmt| is_case_scope_declaration(stmt) || contains_annex_b_binding(stmt))
    }) {
        return None;
    }
    let mut default = None;
    for case in cases {
        if case.is_default() {
            default = Some(case);
            continue;
        }
        if case.tests().any(|test| literal_value(test).is_none()) {
            return None;
        }
        if case
            .tests()
            .any(|test| literal_value(test).as_ref() == Some(&disc))
        {
            return switch_body(case);
        }
    }
    match default {
        Some(case) => switch_body(case),
        None => Some(Stmt::Block(Vec::new())),
    }
}

fn is_case_scope_declaration(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) | Stmt::FunctionDecl { .. }
    )
}

fn has_unlabeled_switch_break(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Break(None) => return true,
            Stmt::If(_, then_b, else_b) => {
                if has_unlabeled_switch_break(then_b)
                    || else_b
                        .as_ref()
                        .is_some_and(|b| has_unlabeled_switch_break(b))
                {
                    return true;
                }
            }
            Stmt::Block(inner) => {
                if has_unlabeled_switch_break(inner) {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if has_unlabeled_switch_break(std::slice::from_ref(inner.as_ref())) {
                    return true;
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                if has_unlabeled_switch_break(body) || has_unlabeled_switch_break(handler) {
                    return true;
                }
            }
            // Inner loops and switches capture their own unlabeled `break`.
            Stmt::LoopForever(..) | Stmt::While(..) | Stmt::Switch(..) => {}
            _ => {}
        }
    }
    false
}

fn switch_body(case: &SwitchCase) -> Option<Stmt> {
    let last = case.body().last()?;
    if !matches!(last, Stmt::Break(None) | Stmt::Return(_) | Stmt::Throw(_)) {
        return None;
    }
    let mut body = case.body().to_vec();
    if matches!(body.last(), Some(Stmt::Break(None))) {
        body.pop();
    }
    if has_unlabeled_switch_break(&body) {
        return None;
    }
    Some(Stmt::Block(body))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Literal<'a> {
    Number(f64),
    String(&'a str),
    Bool(bool),
    Null,
    Undefined,
}

fn literal_value(expr: &Expr) -> Option<Literal<'_>> {
    match expr {
        Expr::Num(value) if !value.is_nan() => Some(Literal::Number(*value)),
        Expr::Str(value) => Some(Literal::String(value.as_str())),
        Expr::Bool(value) => Some(Literal::Bool(*value)),
        Expr::Null => Some(Literal::Null),
        Expr::Undefined => Some(Literal::Undefined),
        _ => None,
    }
}

#[inline]
fn hash_str(s: &str) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32) ^ (h >> 16)) as usize
}

/// Zero-clone O(1) borrowed candidate-use tracker for `remove_unused_decls_in_place`.
struct UnusedCandTracker<'a> {
    names: Vec<&'a str>,
    slots: Vec<u32>,
    mask: usize,
    used: Vec<bool>,
    remaining: usize,
}

impl<'a> UnusedCandTracker<'a> {
    fn from_unsorted(mut names: Vec<&'a str>) -> Self {
        names.sort_unstable();
        names.dedup();
        let n = names.len();
        let (slots, mask) = if n <= 8 {
            (Vec::new(), 0)
        } else {
            let cap = (n * 2).next_power_of_two();
            let mask = cap - 1;
            let mut slots = vec![0u32; cap];
            for (idx, &name) in names.iter().enumerate() {
                let mut pos = hash_str(name) & mask;
                while slots[pos] != 0 {
                    pos = (pos + 1) & mask;
                }
                slots[pos] = (idx as u32) + 1;
            }
            (slots, mask)
        };
        Self {
            names,
            slots,
            mask,
            used: vec![false; n],
            remaining: n,
        }
    }

    #[inline]
    fn mark_used(&mut self, s: &str) -> bool {
        let id = if self.slots.is_empty() {
            let Some(i) = self.names.iter().position(|&n| n == s) else {
                return false;
            };
            i
        } else {
            let mut pos = hash_str(s) & self.mask;
            loop {
                let entry = self.slots[pos];
                if entry == 0 {
                    return false;
                }
                let i = (entry - 1) as usize;
                if self.names[i] == s {
                    break i;
                }
                pos = (pos + 1) & self.mask;
            }
        };
        if !self.used[id] {
            self.used[id] = true;
            self.remaining -= 1;
        }
        self.remaining == 0
    }
}

/// Removes unused declarations from one lexical block when evaluating the initializer is inert.
fn remove_unused_decls_in_place(stmts: &mut Vec<Stmt>, ctx: &mut SimplifyCtx) {
    let unused: Vec<String> = {
        let mut raw_names: Vec<&str> = Vec::new();
        for stmt in stmts.iter() {
            match stmt {
                Stmt::Let(name, None) => {
                    raw_names.push(name.as_str());
                }
                Stmt::Let(name, Some(init)) | Stmt::Const(name, init)
                    if strictly_droppable(init) =>
                {
                    raw_names.push(name.as_str());
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if init.as_ref().is_none_or(strictly_droppable) {
                            raw_names.push(name.as_str());
                        }
                    }
                }
                _ => {}
            }
        }
        if raw_names.is_empty() {
            return;
        }
        // Single fused walk: abort immediately on either an opaque scope construct (`raw`,
        // `try`/`catch`, direct `eval`) or once every candidate binding has been observed as used.
        struct UnusedScan<'a> {
            tracker: UnusedCandTracker<'a>,
        }
        impl TryVisit for UnusedScan<'_> {
            type Break = ();

            fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
                if matches!(stmt, Stmt::TryCatch { .. }) {
                    return ControlFlow::Break(());
                }
                try_walk_stmt(self, stmt)
            }

            fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
                match expr {
                    Expr::Raw(_) => ControlFlow::Break(()),
                    Expr::Call(callee, _) if matches!(&**callee, Expr::Ident(name) if name == "eval") => {
                        ControlFlow::Break(())
                    }
                    Expr::Ident(name) => {
                        if self.tracker.mark_used(name.as_str()) {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    }
                    _ => try_walk_expr(self, expr),
                }
            }

            fn visit_assign_target(&mut self, target: &AssignTarget) -> ControlFlow<()> {
                if let AssignTarget::Ident(name) = target {
                    if self.tracker.mark_used(name.as_str()) {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                } else {
                    try_walk_assign_target(self, target)
                }
            }
        }
        let mut scan = UnusedScan {
            tracker: UnusedCandTracker::from_unsorted(raw_names),
        };
        if scan.visit_stmts(stmts).is_break() {
            return;
        }
        scan.tracker
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| !scan.tracker.used[i])
            .map(|(_, &name)| name.to_owned())
            .collect()
    };
    ctx.decls_changed = true;
    let is_unused = |name: &str| {
        if unused.len() <= 8 {
            unused.iter().any(|u| u == name)
        } else {
            unused.binary_search_by(|u| u.as_str().cmp(name)).is_ok()
        }
    };
    let len = stmts.len();
    let mut write = 0usize;
    let mut pending_loc = None;
    for read in 0..len {
        if matches!(stmts[read], Stmt::Loc(_)) {
            let Stmt::Loc(loc) = std::mem::replace(&mut stmts[read], Stmt::Block(Vec::new()))
            else {
                unreachable!()
            };
            pending_loc = Some(loc);
            continue;
        }
        let drop_stmt = match &mut stmts[read] {
            Stmt::Let(name, Some(init)) => is_unused(name) && strictly_droppable(init),
            Stmt::Let(name, None) => is_unused(name),
            Stmt::Const(name, init) => is_unused(name) && strictly_droppable(init),
            Stmt::Lets(decls) => {
                decls.retain(|(name, init)| {
                    !is_unused(name) || init.as_ref().is_some_and(|init| !strictly_droppable(init))
                });
                decls.is_empty()
            }
            _ => false,
        };
        if drop_stmt {
            pending_loc = None;
            continue;
        }
        if let Some(loc) = pending_loc.take() {
            stmts[write] = Stmt::Loc(loc);
            write += 1;
        }
        if read != write {
            stmts.swap(write, read);
        }
        write += 1;
    }
    stmts.truncate(write);
}

/// Expressions whose evaluation cannot call user code, trigger a getter, throw, or mutate.
fn strictly_droppable(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Array(items) => items
            .iter()
            .all(|item| item.as_value().is_some_and(strictly_droppable)),
        Expr::Object(fields) => fields.iter().all(|(_, value)| strictly_droppable(value)),
        _ => false,
    }
}

#[cfg(test)]
fn node_count_stmt(stmt: &Stmt) -> usize {
    use crate::jsast::{walk_expr, walk_stmt, Visit};
    struct Count(usize);
    impl Visit for Count {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            self.0 += 1;
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            self.0 += 1;
            walk_expr(self, expr);
        }
    }
    let mut c = Count(0);
    c.visit_stmt(stmt);
    c.0
}

fn terminates(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_) => true,
        Stmt::Block(body) => body.last().is_some_and(terminates),
        Stmt::If(_, then, Some(els)) => {
            then.last().is_some_and(terminates) && els.last().is_some_and(terminates)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jsast;

    fn function(body: Vec<Stmt>) -> Stmt {
        jsast::function("entry", Vec::new(), body)
    }

    struct Analysis {
        decl: Stmt,
        changed: bool,
    }

    fn analyze(decl: Stmt, mode: OptimizerMode) -> Analysis {
        let (decl, changed) = optimize_tracked(decl, mode);
        Analysis { decl, changed }
    }

    fn optimize(decl: Stmt, mode: OptimizerMode) -> Stmt {
        optimize_tracked(decl, mode).0
    }

    #[test]
    fn on_drops_a_literal_dead_branch_before_reference_collection() {
        let decl = function(vec![
            jsast::if_(
                jsast::boolean(false),
                vec![jsast::expr_stmt(jsast::call(jsast::id("dead"), vec![]))],
            ),
            jsast::ret(jsast::num(1)),
        ]);

        let analysis = analyze(decl, OptimizerMode::On);
        let text = jsast::stmt_to_string(&analysis.decl);

        assert!(analysis.changed);
        assert!(!text.contains("dead"), "{text}");
    }

    #[test]
    fn off_preserves_the_declaration_unchanged() {
        let decl = function(vec![jsast::if_(
            jsast::boolean(false),
            vec![jsast::expr_stmt(jsast::call(jsast::id("dead"), vec![]))],
        )]);

        let analysis = analyze(decl.clone(), OptimizerMode::Off);

        assert!(!analysis.changed);
        assert_eq!(analysis.decl, decl);
    }

    #[test]
    fn effects_are_not_folded_or_moved() {
        let decl = function(vec![jsast::if_(
            jsast::call(jsast::id("getter"), vec![]),
            vec![jsast::ret(jsast::num(1))],
        )]);

        assert!(!analyze(decl, OptimizerMode::On).changed);
    }

    #[test]
    fn primitive_literal_operations_fold_without_coercion() {
        let decl = function(vec![
            jsast::expr_stmt(jsast::binary(BinOp::Mul, jsast::num(6), jsast::num(7))),
            jsast::expr_stmt(jsast::binary(
                BinOp::Add,
                jsast::string("host"),
                jsast::string(" value"),
            )),
            jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::num(0),
                jsast::num(-0.0),
            )),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(text.contains("42;"), "{text}");
        assert!(text.contains("\"host value\";"), "{text}");
        assert!(text.contains("return true;"), "{text}");
    }

    #[test]
    fn coercing_and_non_finite_literal_operations_stay_in_javascript() {
        let decl = function(vec![
            jsast::expr_stmt(jsast::binary(BinOp::Add, jsast::string("1"), jsast::num(2))),
            jsast::ret(jsast::binary(BinOp::Div, jsast::num(1), jsast::num(0))),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(text.contains("\"1\" + 2"), "{text}");
        assert!(text.contains("1 / 0"), "{text}");
    }

    #[test]
    fn statements_after_an_unconditional_return_are_removed() {
        let decl = function(vec![
            jsast::ret(jsast::num(1)),
            jsast::expr_stmt(jsast::call(jsast::id("dead"), vec![])),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(!text.contains("dead"), "{text}");
    }

    #[test]
    fn declarations_after_a_return_keep_hoisting_and_tdz_semantics() {
        let hoisted = function(vec![
            jsast::ret(jsast::call(jsast::id("later"), vec![])),
            jsast::function("later", Vec::new(), vec![jsast::ret(jsast::num(1))]),
        ]);
        let hoisted = jsast::stmt_to_string(&analyze(hoisted, OptimizerMode::On).decl);
        assert!(hoisted.contains("function later"), "{hoisted}");

        let tdz = function(vec![
            jsast::expr_stmt(jsast::call(jsast::id("observe"), vec![jsast::id("later")])),
            Stmt::Return(None),
            jsast::let_("later", jsast::num(1)),
        ]);
        let tdz = jsast::stmt_to_string(&analyze(tdz, OptimizerMode::On).decl);
        assert!(tdz.contains("let later"), "{tdz}");
    }

    #[test]
    fn classic_script_annex_b_bindings_keep_literal_control_flow() {
        let nested_function = || {
            Stmt::Block(vec![jsast::function(
                "annex_b",
                Vec::new(),
                vec![jsast::ret(jsast::num(1))],
            )])
        };

        let conditional = function(vec![jsast::if_(
            jsast::boolean(false),
            vec![nested_function()],
        )]);
        let conditional = jsast::stmt_to_string(&analyze(conditional, OptimizerMode::On).decl);
        assert!(conditional.contains("if (false)"), "{conditional}");
        assert!(conditional.contains("function annex_b"), "{conditional}");

        let looped = function(vec![Stmt::While(
            jsast::boolean(false),
            vec![nested_function()],
        )]);
        let looped = jsast::stmt_to_string(&analyze(looped, OptimizerMode::On).decl);
        assert!(looped.contains("while (false)"), "{looped}");

        let switched = function(vec![jsast::switch(
            jsast::num(1),
            vec![
                jsast::case(
                    jsast::num(1),
                    vec![jsast::expr_stmt(jsast::num(1)), Stmt::Break(None)],
                ),
                jsast::case(jsast::num(2), vec![nested_function(), Stmt::Break(None)]),
            ],
        )]);
        let switched = jsast::stmt_to_string(&analyze(switched, OptimizerMode::On).decl);
        assert!(switched.contains("switch (1)"), "{switched}");
        assert!(switched.contains("function annex_b"), "{switched}");
    }

    #[test]
    fn selecting_a_branch_keeps_its_lexical_scope() {
        let decl = function(vec![
            jsast::if_(
                jsast::boolean(true),
                vec![
                    jsast::let_("value", jsast::num(1)),
                    jsast::expr_stmt(jsast::call(
                        jsast::id("use_value"),
                        vec![jsast::id("value")],
                    )),
                ],
            ),
            jsast::let_(
                "value",
                jsast::call(jsast::id("keep_parent_declaration"), vec![]),
            ),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(
            text.contains("{\n    let value = 1;\n    use_value(value);\n  }"),
            "{text}"
        );
        assert!(
            text.contains("let value = keep_parent_declaration();"),
            "{text}"
        );
    }

    #[test]
    fn a_literal_switch_is_selected_only_when_the_arm_terminates() {
        let selected = function(vec![jsast::switch(
            jsast::num(2),
            vec![
                jsast::case(
                    jsast::num(1),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("one"), vec![])),
                        Stmt::Break(None),
                    ],
                ),
                jsast::case(
                    jsast::num(2),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("two"), vec![])),
                        Stmt::Break(None),
                    ],
                ),
            ],
        )]);
        let text = jsast::stmt_to_string(&analyze(selected, OptimizerMode::On).decl);
        assert!(!text.contains("switch"), "{text}");
        assert!(text.contains("two()"), "{text}");
        assert!(!text.contains("one()"), "{text}");

        let fallthrough = function(vec![jsast::switch(
            jsast::num(1),
            vec![jsast::case(
                jsast::num(1),
                vec![jsast::expr_stmt(jsast::call(jsast::id("one"), vec![]))],
            )],
        )]);
        assert!(
            jsast::stmt_to_string(&analyze(fallthrough, OptimizerMode::On).decl).contains("switch")
        );

        let interior_break = function(vec![jsast::switch(
            jsast::num(1),
            vec![jsast::case(
                jsast::num(1),
                vec![
                    jsast::if_(
                        jsast::id("ok"),
                        vec![
                            jsast::expr_stmt(jsast::call(jsast::id("done"), vec![])),
                            Stmt::Break(None),
                        ],
                    ),
                    Stmt::Throw(jsast::call(jsast::id("fail"), vec![])),
                ],
            )],
        )]);
        let interior_text = jsast::stmt_to_string(&analyze(interior_break, OptimizerMode::On).decl);
        assert!(
            interior_text.contains("switch"),
            "must not unwrap switch case with interior unlabeled break:\n{interior_text}"
        );

        let default_interior_break = function(vec![jsast::switch(
            jsast::num(9),
            vec![
                jsast::case(
                    jsast::num(1),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("one"), vec![])),
                        Stmt::Break(None),
                    ],
                ),
                jsast::default_case(vec![
                    jsast::if_(
                        jsast::id("ok"),
                        vec![
                            jsast::expr_stmt(jsast::call(jsast::id("fallback"), vec![])),
                            Stmt::Break(None),
                        ],
                    ),
                    Stmt::Throw(jsast::call(jsast::id("fail"), vec![])),
                ]),
            ],
        )]);
        let default_text =
            jsast::stmt_to_string(&analyze(default_interior_break, OptimizerMode::On).decl);
        assert!(
            default_text.contains("switch") && default_text.contains("fallback()"),
            "must not drop default arm when switch_body declines:\n{default_text}"
        );
    }

    #[test]
    fn an_unused_literal_local_is_removed_but_a_getter_is_not() {
        let decl = function(vec![
            jsast::let_("literal", jsast::num(1)),
            jsast::let_("possibly_unbound", jsast::id("other")),
            jsast::let_("getter", jsast::member(jsast::id("object"), "value")),
            jsast::ret(jsast::num(0)),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(!text.contains("literal"), "{text}");
        assert!(text.contains("possibly_unbound"), "{text}");
        assert!(text.contains("object.value"), "{text}");
    }

    #[test]
    fn an_unused_sequence_is_kept_without_typed_effect_proof() {
        let decl = function(vec![
            jsast::let_(
                "sequence",
                jsast::seq(vec![jsast::num(1), jsast::id("possibly_in_tdz")]),
            ),
            jsast::ret(jsast::num(0)),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(text.contains("possibly_in_tdz"), "{text}");
    }

    #[test]
    fn orphan_and_duplicate_locations_are_removed_with_dead_statements() {
        let decl = function(vec![
            jsast::loc("source.rs", 1, 0),
            jsast::loc("source.rs", 2, 0),
            jsast::if_(
                jsast::boolean(false),
                vec![jsast::expr_stmt(jsast::call(jsast::id("dead"), vec![]))],
            ),
            jsast::loc("source.rs", 3, 0),
            jsast::ret(jsast::num(1)),
            jsast::loc("source.rs", 4, 0),
        ]);
        let optimized = analyze(decl, OptimizerMode::On).decl;
        let text = jsast::stmt_to_string(&optimized);

        assert_eq!(
            text.matches("source.rs").count(),
            0,
            "locations print no text: {text}"
        );
        assert_eq!(node_count_stmt(&optimized), 4);
    }

    #[test]
    fn optimize_matches_analyze_and_trims_unused_lets_bindings() {
        let decl = function(vec![
            Stmt::Lets(vec![
                ("dead".to_owned(), None),
                ("live".to_owned(), Some(jsast::num(1))),
            ]),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::num(2), jsast::num(2)),
                vec![jsast::ret(jsast::id("live"))],
            ),
            jsast::expr_stmt(jsast::call(jsast::id("unreachable"), vec![])),
        ]);
        let opt = optimize(decl.clone(), OptimizerMode::On);
        let ana = analyze(decl, OptimizerMode::On);
        assert_eq!(opt, ana.decl);
        assert!(ana.changed);
        let text = jsast::stmt_to_string(&opt);
        assert!(!text.contains("dead"), "{text}");
        assert!(!text.contains("unreachable"), "{text}");
        assert!(text.contains("return live;"), "{text}");
    }

    #[test]
    fn dead_pure_array_and_object_literals_are_dropped_while_impure_ones_stay() {
        let decl = function(vec![
            jsast::expr_stmt(jsast::array(vec![
                jsast::num(1),
                jsast::string("a"),
                jsast::boolean(true),
                Expr::Object(vec![("k".to_owned(), Expr::Null)]),
            ])),
            jsast::expr_stmt(Expr::Object(vec![
                ("x".to_owned(), jsast::num(2)),
                ("y".to_owned(), jsast::array(vec![Expr::Undefined])),
            ])),
            jsast::let_(
                "unused_arr",
                jsast::array(vec![jsast::num(10), jsast::num(20)]),
            ),
            jsast::let_(
                "unused_obj",
                Expr::Object(vec![("a".to_owned(), jsast::string("ok"))]),
            ),
            jsast::expr_stmt(jsast::array(vec![jsast::call(jsast::id("effect"), vec![])])),
            jsast::expr_stmt(Expr::Object(vec![(
                "v".to_owned(),
                jsast::id("possibly_unbound"),
            )])),
            jsast::ret(jsast::num(0)),
        ]);

        let text = jsast::stmt_to_string(&analyze(decl, OptimizerMode::On).decl);

        assert!(!text.contains("unused_arr"), "{text}");
        assert!(!text.contains("unused_obj"), "{text}");
        assert!(!text.contains("\"a\""), "{text}");
        assert!(!text.contains("k:"), "{text}");
        assert!(text.contains("effect()"), "{text}");
        assert!(text.contains("possibly_unbound"), "{text}");
    }

    #[test]
    fn analyze_reports_unchanged_for_nan_literal_without_rewrite() {
        let decl = function(vec![jsast::ret(Expr::Num(f64::NAN))]);
        let analysis = analyze(decl, OptimizerMode::On);
        assert!(!analysis.changed);
    }

    #[test]
    fn nested_block_decls_and_opaque_scope_uses_remain_exact() {
        let decl = function(vec![
            jsast::if_(
                jsast::id("cond"),
                vec![
                    jsast::let_("nested_dead", jsast::num(1)),
                    jsast::let_("nested_live", jsast::num(2)),
                    jsast::expr_stmt(jsast::call(
                        jsast::id("use_it"),
                        vec![jsast::id("nested_live")],
                    )),
                ],
            ),
            Stmt::While(
                jsast::id("cond"),
                vec![
                    jsast::const_("loop_dead", jsast::string("unused")),
                    jsast::expr_stmt(jsast::call(jsast::id("step"), vec![])),
                ],
            ),
            // Opaque scope via `eval(...)`: unused literal binding must be preserved.
            Stmt::Block(vec![
                jsast::let_("eval_visible", jsast::num(7)),
                jsast::expr_stmt(jsast::call(
                    jsast::id("eval"),
                    vec![jsast::string("eval_visible")],
                )),
            ]),
            // Opaque scope via `TryCatch`: unused literal binding must be preserved.
            Stmt::Block(vec![
                jsast::let_("try_visible", jsast::num(8)),
                Stmt::TryCatch {
                    body: vec![jsast::expr_stmt(jsast::call(jsast::id("work"), vec![]))],
                    binding: "e".to_owned(),
                    handler: vec![],
                },
            ]),
        ]);
        let text = jsast::stmt_to_string(&optimize(decl, OptimizerMode::On));
        assert!(!text.contains("nested_dead"), "{text}");
        assert!(text.contains("nested_live"), "{text}");
        assert!(!text.contains("loop_dead"), "{text}");
        assert!(text.contains("eval_visible"), "{text}");
        assert!(text.contains("try_visible"), "{text}");
    }
}
