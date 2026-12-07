//! Cold-panic and branch-local boxed-cell (`let x = [];`) allocation sinking.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::jsast::{
    self, walk_assign_target, walk_expr, walk_stmt, AssignTarget, Expr, Stmt, Visit,
};

use super::analyze::{mentions, TryCatchOpaqueCache};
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

/// Single `O(AST)` pre-order LCA scan that computes the deepest enclosing block path and first
/// statement index for every surviving boxed-array candidate simultaneously.
struct LcaScan<'a> {
    cand_to_idx: &'a HashMap<&'a str, usize>,
    bad: &'a [bool],
    cur_path: Vec<BlockStep>,
    lcas: Vec<Option<BlockPos>>,
}

impl<'a> LcaScan<'a> {
    fn new(cand_to_idx: &'a HashMap<&'a str, usize>, bad: &'a [bool]) -> Self {
        Self {
            cand_to_idx,
            bad,
            cur_path: Vec::new(),
            lcas: (0..bad.len()).map(|_| None).collect(),
        }
    }

    #[inline]
    fn record_ident(&mut self, name: &str, stmt_idx: usize, skip: Option<&str>) {
        if skip == Some(name) {
            return;
        }
        let Some(&id) = self.cand_to_idx.get(name) else {
            return;
        };
        if self.bad[id] {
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

    fn record_expr(&mut self, expr: &Expr, stmt_idx: usize, skip: Option<&str>) {
        struct ExprRecorder<'s, 'a> {
            scan: &'s mut LcaScan<'a>,
            stmt_idx: usize,
            skip: Option<&'s str>,
        }
        impl Visit for ExprRecorder<'_, '_> {
            fn visit_expr(&mut self, expr: &Expr) {
                if let Expr::Ident(n) = expr {
                    self.scan.record_ident(n, self.stmt_idx, self.skip);
                    return;
                }
                walk_expr(self, expr);
            }
            fn visit_assign_target(&mut self, target: &AssignTarget) {
                if let AssignTarget::Ident(n) = target {
                    self.scan.record_ident(n, self.stmt_idx, self.skip);
                    return;
                }
                walk_assign_target(self, target);
            }
        }
        ExprRecorder {
            scan: self,
            stmt_idx,
            skip,
        }
        .visit_expr(expr);
    }

    fn record_stmt(&mut self, stmt: &Stmt, stmt_idx: usize) {
        struct StmtRecorder<'s, 'a> {
            scan: &'s mut LcaScan<'a>,
            stmt_idx: usize,
        }
        impl Visit for StmtRecorder<'_, '_> {
            fn visit_expr(&mut self, expr: &Expr) {
                if let Expr::Ident(n) = expr {
                    self.scan.record_ident(n, self.stmt_idx, None);
                    return;
                }
                walk_expr(self, expr);
            }
            fn visit_assign_target(&mut self, target: &AssignTarget) {
                if let AssignTarget::Ident(n) = target {
                    self.scan.record_ident(n, self.stmt_idx, None);
                    return;
                }
                walk_assign_target(self, target);
            }
        }
        StmtRecorder {
            scan: self,
            stmt_idx,
        }
        .visit_stmt(stmt);
    }

    fn walk_block(&mut self, stmts: &[Stmt], top_level: bool) {
        for (idx, stmt) in stmts.iter().enumerate() {
            if top_level && matches!(stmt, Stmt::Let(_, _) | Stmt::Lets(_)) {
                match stmt {
                    Stmt::Let(n, Some(init)) => {
                        self.record_expr(init, idx, Some(n.as_str()));
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(init) = init {
                                self.record_expr(init, idx, Some(n.as_str()));
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match stmt {
                Stmt::If(test, then_b, else_b) => {
                    self.record_expr(test, idx, None);
                    self.cur_path.push(BlockStep::IfThen(idx));
                    self.walk_block(then_b, false);
                    self.cur_path.pop();
                    if let Some(eb) = else_b {
                        self.cur_path.push(BlockStep::IfElse(idx));
                        self.walk_block(eb, false);
                        self.cur_path.pop();
                    }
                }
                Stmt::Switch(disc, cases) => {
                    self.record_expr(disc, idx, None);
                    for (ci, case) in cases.iter().enumerate() {
                        for t in case.tests() {
                            self.record_expr(t, idx, None);
                        }
                        self.cur_path.push(BlockStep::SwitchCase(idx, ci));
                        self.walk_block(case.body(), false);
                        self.cur_path.pop();
                    }
                }
                Stmt::Block(inner) => {
                    self.cur_path.push(BlockStep::Block(idx));
                    self.walk_block(inner, false);
                    self.cur_path.pop();
                }
                Stmt::Labeled(_, inner) => match inner.as_ref() {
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
                        self.record_expr(test, idx, None);
                        self.cur_path.push(BlockStep::WhileBody(idx));
                        self.walk_block(body, false);
                        self.cur_path.pop();
                    }
                    other => self.record_stmt(other, idx),
                },
                Stmt::While(test, body) => {
                    self.record_expr(test, idx, None);
                    self.cur_path.push(BlockStep::WhileBody(idx));
                    self.walk_block(body, false);
                    self.cur_path.pop();
                }
                Stmt::LoopForever(body) => {
                    self.cur_path.push(BlockStep::LoopBody(idx));
                    self.walk_block(body, false);
                    self.cur_path.pop();
                }
                other => self.record_stmt(other, idx),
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
    let mut candidates: Vec<String> = Vec::new();
    for stmt in body.iter() {
        match stmt {
            Stmt::Let(n, Some(Expr::Array(elems))) if elems.is_empty() && !params.contains(n) => {
                candidates.push(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if matches!(init, Some(Expr::Array(elems)) if elems.is_empty())
                        && !params.contains(n)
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
    let try_opaque = try_cache.get(body);
    if !try_opaque.is_empty() {
        candidates.retain(|n| !try_opaque.contains(n));
        if candidates.is_empty() {
            return false;
        }
    }

    let mut cand_to_idx: HashMap<&str, usize> = HashMap::with_capacity(candidates.len());
    for (idx, name) in candidates.iter().enumerate() {
        cand_to_idx.entry(name.as_str()).or_insert(idx);
    }

    struct SafetyScan<'a> {
        cand_to_idx: &'a HashMap<&'a str, usize>,
        bad: Vec<bool>,
        scope: ScanScope,
        saw_raw: bool,
    }
    impl SafetyScan<'_> {
        #[inline]
        fn mark_bad(&mut self, name: &str) {
            if let Some(&id) = self.cand_to_idx.get(name) {
                self.bad[id] = true;
            }
        }
    }
    impl Visit for SafetyScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.saw_raw {
                return;
            }
            match stmt {
                Stmt::Raw(_) => self.saw_raw = true,
                Stmt::Let(n, init) => {
                    if !self.scope.is_top_level() {
                        self.mark_bad(n);
                    }
                    if let Some(init) = init {
                        if !(self.scope.is_top_level() && self.cand_to_idx.contains_key(n.as_str()))
                        {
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
                            if !(self.scope.is_top_level()
                                && self.cand_to_idx.contains_key(n.as_str()))
                            {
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
                _ => {
                    let prev = self.scope;
                    self.scope = prev.enter_block();
                    walk_stmt(self, stmt);
                    self.scope = prev;
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.saw_raw {
                return;
            }
            match expr {
                Expr::Raw(_) => self.saw_raw = true,
                Expr::Ident(n) if self.scope.is_closure() => {
                    self.mark_bad(n);
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        self.mark_bad(n);
                    }
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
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
    }

    let mut scan = SafetyScan {
        cand_to_idx: &cand_to_idx,
        bad: vec![false; candidates.len()],
        scope: ScanScope::TopLevel,
        saw_raw: false,
    };
    scan.visit_stmts(body);
    if scan.saw_raw || scan.bad.iter().all(|&b| b) {
        return false;
    }

    let mut lca_scan = LcaScan::new(&cand_to_idx, &scan.bad);
    lca_scan.walk_block(body, true);

    #[derive(Clone, Copy)]
    struct BlockEdit {
        stmt_idx: usize,
        cand_idx: usize,
    }

    let mut stripped_prelude: BTreeSet<String> = BTreeSet::new();
    let mut edits_by_path: BTreeMap<Vec<BlockStep>, Vec<BlockEdit>> = BTreeMap::new();
    let mut changed = false;

    for (cand_idx, var) in candidates.iter().enumerate() {
        if scan.bad[cand_idx] {
            continue;
        }
        let sink = match lca_scan.lcas[cand_idx].take().map(classify_enclosing) {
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
                stripped_prelude.insert(var.clone());
                changed = true;
            }
            Some(InitSink::MoveTo(pos)) => {
                edits_by_path.entry(pos.path).or_default().push(BlockEdit {
                    stmt_idx: pos.index,
                    cand_idx,
                });
            }
        }
    }

    // Apply edits deepest-path-first so inserting statements into a child block never shifts
    // statement indices in any ancestor block whose path has yet to be resolved.
    let mut blocks: Vec<(Vec<BlockStep>, Vec<BlockEdit>)> = edits_by_path.into_iter().collect();
    blocks.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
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
                let var = &candidates[edit.cand_idx];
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
                stripped_prelude.insert(var.clone());
                changed = true;
            }
            out.push(stmt);
        }
        *target = out;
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
