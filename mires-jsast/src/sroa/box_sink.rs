//! Cold-panic and branch-local boxed-cell (`let x = [];`) allocation sinking.

use std::collections::BTreeMap;

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, AssignTarget, Expr, Stmt, Visit,
};

use super::analyze::{mentions, LocalIndex, TryCatchOpaqueCache};
use super::pod_slot::{match_index_zero_target, ScanScope};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BlockStep {
    IfThen(usize),
    IfElse(usize),
    SwitchCase(usize, usize),
    Block(usize),
    LabeledBlock(usize),
    WhileBody(usize),
    LoopBody(usize),
}

impl BlockStep {
    const fn stmt_idx(self) -> usize {
        match self {
            Self::IfThen(i)
            | Self::IfElse(i)
            | Self::SwitchCase(i, _)
            | Self::Block(i)
            | Self::LabeledBlock(i)
            | Self::WhileBody(i)
            | Self::LoopBody(i) => i,
        }
    }

    const fn is_loop(self) -> bool {
        matches!(self, Self::WhileBody(_) | Self::LoopBody(_))
    }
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

/// Fast borrowed candidate-name lookup preserving original declaration order (`cand_idx`).
struct CandLookup<'a> {
    candidates: Vec<&'a str>,
    index: Option<(LocalIndex<'a>, Vec<usize>)>,
}

impl<'a> CandLookup<'a> {
    fn new(candidates: Vec<&'a str>) -> Self {
        if candidates.len() <= 8 {
            return Self {
                candidates,
                index: None,
            };
        }
        let sorted = LocalIndex::from_unsorted(candidates.clone());
        let mut sorted_to_cand = vec![usize::MAX; sorted.len()];
        for (cand_idx, &name) in candidates.iter().enumerate() {
            if let Some(sid) = sorted.get(name) {
                if sorted_to_cand[sid as usize] == usize::MAX {
                    sorted_to_cand[sid as usize] = cand_idx;
                }
            }
        }
        Self {
            candidates,
            index: Some((sorted, sorted_to_cand)),
        }
    }

    #[inline]
    fn get(&self, name: &str) -> Option<usize> {
        if let Some((sorted, map)) = &self.index {
            let sid = sorted.get(name)?;
            Some(map[sid as usize])
        } else {
            self.candidates.iter().position(|&c| c == name)
        }
    }
}

struct NodeScanner<'s, 'a> {
    scan: &'s mut BoxSinkScan<'a>,
    stmt_idx: usize,
}

impl Visit for NodeScanner<'_, '_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.scan.saw_raw {
            return;
        }
        match stmt {
            Stmt::Let(n, init) => {
                if !self.scan.scope.is_top_level() {
                    self.scan.mark_bad(n);
                }
                if let Some(init) = init {
                    self.visit_expr(init);
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if !self.scan.scope.is_top_level() {
                        self.scan.mark_bad(n);
                    }
                    if let Some(init) = init {
                        self.visit_expr(init);
                    }
                }
            }
            Stmt::Const(n, init) => {
                self.scan.mark_bad(n);
                self.visit_expr(init);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.scan.mark_bad(name);
                for p in params {
                    self.scan.mark_bad(p);
                }
                let prev = self.scan.scope;
                self.scan.scope = ScanScope::Closure;
                self.visit_stmts(body);
                self.scan.scope = prev;
            }
            _ => {
                let prev = self.scan.scope;
                self.scan.scope = prev.enter_block();
                walk_stmt(self, stmt);
                self.scan.scope = prev;
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.scan.saw_raw {
            return;
        }
        match expr {
            Expr::Raw(_) => self.scan.saw_raw = true,
            Expr::Ident(n) => {
                self.scan.record_ident(n, self.stmt_idx);
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(n) = lhs {
                    self.scan.mark_bad(n);
                } else {
                    self.visit_assign_target(lhs);
                }
                self.visit_expr(rhs);
            }
            Expr::Arrow(params, _) => {
                for p in params {
                    self.scan.mark_bad(p);
                }
                let prev = self.scan.scope;
                self.scan.scope = ScanScope::Closure;
                walk_expr(self, expr);
                self.scan.scope = prev;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.scan.saw_raw {
            return;
        }
        if let AssignTarget::Ident(n) = target {
            self.scan.record_ident(n, self.stmt_idx);
            return;
        }
        walk_assign_target(self, target);
    }
}

/// Single fused `O(AST)` safety + pre-order LCA scan over all boxed-array candidates.
struct BoxSinkScan<'a> {
    lookup: &'a CandLookup<'a>,
    bad: Vec<bool>,
    lcas: Vec<Option<BlockPos>>,
    cur_path: Vec<BlockStep>,
    scope: ScanScope,
    saw_raw: bool,
}

impl<'a> BoxSinkScan<'a> {
    fn new(lookup: &'a CandLookup<'a>) -> Self {
        let n = lookup.candidates.len();
        Self {
            lookup,
            bad: vec![false; n],
            lcas: (0..n).map(|_| None).collect(),
            cur_path: Vec::new(),
            scope: ScanScope::TopLevel,
            saw_raw: false,
        }
    }

    #[inline]
    fn mark_bad(&mut self, name: &str) {
        if let Some(id) = self.lookup.get(name) {
            self.bad[id] = true;
        }
    }

    #[inline]
    fn record_ident(&mut self, name: &str, stmt_idx: usize) {
        let Some(id) = self.lookup.get(name) else {
            return;
        };
        if self.bad[id] {
            return;
        }
        if self.scope.is_closure() {
            self.bad[id] = true;
            return;
        }
        match &mut self.lcas[id] {
            None => {
                self.lcas[id] = Some(BlockPos {
                    path: self.cur_path.clone(),
                    index: stmt_idx,
                });
            }
            Some(acc) => {
                if acc.path.is_empty() {
                    return;
                }
                let common = acc
                    .path
                    .iter()
                    .zip(self.cur_path.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common < acc.path.len() {
                    acc.index = acc.path[common].stmt_idx();
                    acc.path.truncate(common);
                }
            }
        }
    }

    fn scan_expr(&mut self, expr: &Expr, stmt_idx: usize) {
        NodeScanner {
            scan: self,
            stmt_idx,
        }
        .visit_expr(expr);
    }

    fn scan_stmt_at(&mut self, stmt: &Stmt, stmt_idx: usize) {
        NodeScanner {
            scan: self,
            stmt_idx,
        }
        .visit_stmt(stmt);
    }

    fn walk_block(&mut self, stmts: &[Stmt], top_level: bool) {
        for (idx, stmt) in stmts.iter().enumerate() {
            if self.saw_raw {
                return;
            }
            if top_level && matches!(stmt, Stmt::Let(_, _) | Stmt::Lets(_)) {
                match stmt {
                    Stmt::Let(n, Some(init)) => {
                        if self.lookup.get(n.as_str()).is_none() {
                            self.scan_expr(init, idx);
                        }
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(init) = init {
                                if self.lookup.get(n.as_str()).is_none() {
                                    self.scan_expr(init, idx);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match stmt {
                Stmt::If(test, then_b, else_b) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    self.scan_expr(test, idx);
                    self.cur_path.push(BlockStep::IfThen(idx));
                    self.walk_block(then_b, false);
                    self.cur_path.pop();
                    if let Some(eb) = else_b {
                        self.cur_path.push(BlockStep::IfElse(idx));
                        self.walk_block(eb, false);
                        self.cur_path.pop();
                    }
                    self.scope = prev;
                }
                Stmt::Switch(disc, cases) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    self.scan_expr(disc, idx);
                    for (ci, case) in cases.iter().enumerate() {
                        for t in case.tests() {
                            self.scan_expr(t, idx);
                        }
                        self.cur_path.push(BlockStep::SwitchCase(idx, ci));
                        self.walk_block(case.body(), false);
                        self.cur_path.pop();
                    }
                    self.scope = prev;
                }
                Stmt::Block(inner) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    self.cur_path.push(BlockStep::Block(idx));
                    self.walk_block(inner, false);
                    self.cur_path.pop();
                    self.scope = prev;
                }
                Stmt::Labeled(_, inner) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    match inner.as_ref() {
                        Stmt::Block(block) => {
                            self.cur_path.push(BlockStep::LabeledBlock(idx));
                            self.walk_block(block, false);
                            self.cur_path.pop();
                        }
                        Stmt::LoopForever(body) => {
                            self.cur_path.push(BlockStep::LoopBody(idx));
                            self.walk_block(body, false);
                            self.cur_path.pop();
                        }
                        Stmt::While(test, body) => {
                            self.scan_expr(test, idx);
                            self.cur_path.push(BlockStep::WhileBody(idx));
                            self.walk_block(body, false);
                            self.cur_path.pop();
                        }
                        other => self.scan_stmt_at(other, idx),
                    }
                    self.scope = prev;
                }
                Stmt::While(test, body) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    self.scan_expr(test, idx);
                    self.cur_path.push(BlockStep::WhileBody(idx));
                    self.walk_block(body, false);
                    self.cur_path.pop();
                    self.scope = prev;
                }
                Stmt::LoopForever(body) => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    self.cur_path.push(BlockStep::LoopBody(idx));
                    self.walk_block(body, false);
                    self.cur_path.pop();
                    self.scope = prev;
                }
                other => self.scan_stmt_at(other, idx),
            }
        }
    }
}

fn classify_enclosing(pos: BlockPos) -> EnclosingBlock {
    match pos.path.iter().position(|step| step.is_loop()) {
        None => EnclosingBlock::StraightLine(pos),
        Some(first_loop) => {
            let pre_loop = (first_loop > 0).then(|| BlockPos {
                path: pos.path[..first_loop].to_vec(),
                index: pos.path[first_loop].stmt_idx(),
            });
            EnclosingBlock::InLoop {
                deepest: pos,
                pre_loop,
            }
        }
    }
}

fn block_at_path<'a>(root: &'a [Stmt], path: &[BlockStep]) -> Option<&'a [Stmt]> {
    let mut cur = root;
    for step in path {
        match *step {
            BlockStep::IfThen(idx) => {
                let Stmt::If(_, then_b, _) = cur.get(idx)? else {
                    return None;
                };
                cur = then_b;
            }
            BlockStep::IfElse(idx) => {
                let Stmt::If(_, _, Some(else_b)) = cur.get(idx)? else {
                    return None;
                };
                cur = else_b;
            }
            BlockStep::SwitchCase(idx, ci) => {
                let Stmt::Switch(_, cases) = cur.get(idx)? else {
                    return None;
                };
                cur = cases.get(ci)?.body();
            }
            BlockStep::Block(idx) => {
                let Stmt::Block(inner) = cur.get(idx)? else {
                    return None;
                };
                cur = inner;
            }
            BlockStep::LabeledBlock(idx) => {
                let Stmt::Labeled(_, inner) = cur.get(idx)? else {
                    return None;
                };
                let Stmt::Block(block) = inner.as_ref() else {
                    return None;
                };
                cur = block;
            }
            BlockStep::WhileBody(idx) => match cur.get(idx)? {
                Stmt::While(_, body) => cur = body,
                Stmt::Labeled(_, inner) => {
                    let Stmt::While(_, body) = inner.as_ref() else {
                        return None;
                    };
                    cur = body;
                }
                _ => return None,
            },
            BlockStep::LoopBody(idx) => match cur.get(idx)? {
                Stmt::LoopForever(body) => cur = body,
                Stmt::Labeled(_, inner) => {
                    let Stmt::LoopForever(body) = inner.as_ref() else {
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

#[derive(Clone, Copy)]
struct BlockEdit {
    stmt_idx: usize,
    cand_idx: usize,
}

/// Sinks prelude `let x = [];` boxed-cell allocations into the deepest branch/switch-case or cold
/// diverging panic block (even inside a loop when the target block unconditionally diverges),
/// folds `x = []; x[0] = v;` -> `x = [v];`, and strips `= []` from unused boxed cells.
pub(super) fn sink_boxed_array_inits_in_place(
    decl: &mut Stmt,
    try_cache: &mut TryCatchOpaqueCache,
) -> bool {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return false;
    };

    let (owned_candidates, mut stripped_prelude, blocks) = {
        let mut candidates: Vec<&str> = Vec::new();
        for stmt in body.iter() {
            match stmt {
                Stmt::Let(n, Some(Expr::Array(elems)))
                    if elems.is_empty() && !params.contains(n) =>
                {
                    candidates.push(n.as_str());
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if matches!(init, Some(Expr::Array(elems)) if elems.is_empty())
                            && !params.contains(n)
                        {
                            candidates.push(n.as_str());
                        }
                    }
                }
                _ => {}
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let try_opaque = try_cache.get(body);
        if !try_opaque.is_empty() {
            candidates.retain(|&n| !try_opaque.contains(n));
            if candidates.is_empty() {
                return false;
            }
        }

        let lookup = CandLookup::new(candidates);
        let mut scan = BoxSinkScan::new(&lookup);
        scan.walk_block(body, true);
        if scan.saw_raw || scan.bad.iter().all(|&b| b) {
            return false;
        }

        let mut stripped_prelude: Vec<String> = Vec::new();
        let mut edits_by_path: BTreeMap<Vec<BlockStep>, Vec<BlockEdit>> = BTreeMap::new();
        for (cand_idx, &var) in lookup.candidates.iter().enumerate() {
            if scan.bad[cand_idx] {
                continue;
            }
            let sink = match scan.lcas[cand_idx].take().map(classify_enclosing) {
                None => Some(InitSink::DropDeadInit),
                Some(EnclosingBlock::InLoop { deepest, pre_loop }) => {
                    let diverges = block_at_path(body, &deepest.path)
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
            match sink {
                None => {}
                Some(InitSink::DropDeadInit) => {
                    stripped_prelude.push(var.to_owned());
                }
                Some(InitSink::MoveTo(pos)) => {
                    edits_by_path.entry(pos.path).or_default().push(BlockEdit {
                        stmt_idx: pos.index,
                        cand_idx,
                    });
                }
            }
        }
        if stripped_prelude.is_empty() && edits_by_path.is_empty() {
            return false;
        }
        let owned_candidates: Vec<String> = if edits_by_path.is_empty() {
            Vec::new()
        } else {
            lookup.candidates.into_iter().map(str::to_owned).collect()
        };
        let mut blocks: Vec<(Vec<BlockStep>, Vec<BlockEdit>)> = edits_by_path.into_iter().collect();
        blocks.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
        (owned_candidates, stripped_prelude, blocks)
    };

    let mut changed = !stripped_prelude.is_empty();
    // Apply edits deepest-path-first so inserting statements into a child block never shifts
    // statement indices in any ancestor block whose path has yet to be resolved.
    for (path, mut edits) in blocks {
        let Some(target) = block_at_path_mut(body, &path) else {
            continue;
        };
        edits.sort_by_key(|edit| (edit.stmt_idx, edit.cand_idx));
        let mut out = Vec::with_capacity(target.len() + edits.len());
        let mut edit_iter = edits.into_iter().peekable();
        for (idx, mut stmt) in std::mem::take(target).into_iter().enumerate() {
            let mut folded = false;
            while let Some(&edit) = edit_iter.peek().filter(|e| e.stmt_idx == idx) {
                edit_iter.next();
                let var = &owned_candidates[edit.cand_idx];
                let can_fold = !folded
                    && matches!(
                        &stmt,
                        Stmt::ExprStmt(Expr::Assign(lhs, rhs))
                            if match_index_zero_target(lhs) == Some(var.as_str())
                                && !mentions(rhs, var)
                    );
                if can_fold {
                    if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &mut stmt {
                        let val = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                        *lhs = AssignTarget::ident(var.clone());
                        **rhs = jsast::array(vec![val]);
                    }
                    folded = true;
                } else {
                    out.push(jsast::assign_stmt(
                        AssignTarget::ident(var.clone()),
                        jsast::array(Vec::new()),
                    ));
                }
                stripped_prelude.push(var.clone());
                changed = true;
            }
            out.push(stmt);
        }
        *target = out;
    }

    if !stripped_prelude.is_empty() {
        let strip_idx =
            LocalIndex::from_unsorted(stripped_prelude.iter().map(String::as_str).collect());
        for stmt in body.iter_mut() {
            match stmt {
                Stmt::Let(n, init) if strip_idx.contains(n.as_str()) => {
                    *init = None;
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls.iter_mut() {
                        if strip_idx.contains(n.as_str()) {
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
