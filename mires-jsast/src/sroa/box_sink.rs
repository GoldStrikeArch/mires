//! Cold-panic and branch-local boxed-cell (`let x = [];`) allocation sinking.

use std::collections::BTreeSet;

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, AssignTarget, Expr, Stmt, Visit,
};

use super::analyze::{collect_try_catch_opaque, mentions};
use super::pod_slot::{match_index_zero_target, ScanScope};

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
pub(super) fn sink_boxed_array_inits_in_place(decl: &mut Stmt) -> bool {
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
