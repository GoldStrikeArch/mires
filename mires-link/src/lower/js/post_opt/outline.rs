//! Giant `switch`-arm and large straight-line sequence outlining for `ReleaseSpeed` /
//! `OptimizerMode::On`.
//!
//! 1. **Switch-arm outlining**: Large Rust `match` dispatchers can accumulate hundreds of locals
//!    and multiple `try/catch` blocks across cold/heavy arms, inflating V8 Ignition bytecode
//!    frames and delaying TurboFan tier-up even for tiny hot arms. Outlining self-contained heavy
//!    or `try/catch`-bearing switch arms into module-level helpers (`hoisted_consts`) shrinks the
//!    dispatcher's frame and lets each arm tier up independently.
//! 2. **Straight-line sequence outlining**: V8 enforces a hard `--max-optimized-bytecode-size`
//!    ceiling (~61 KB); any huge straight-line JS statement run (`> 24 KB`) can stall in Maglev
//!    forever. Splitting maximal straight-line runs into ~14 KB chunks at minimum-liveness cuts
//!    lets every chunk compile cleanly in TurboFan while keeping strictly signed `i32` live state
//!    in a zero-allocation `Int32Array` (or function-local `Int32Array` when re-entrant/throwing).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit,
};
use mires_object::item::JsName;

use super::super::ast_util::{
    collect_fn_locals, tally_ident_mentions, visit_local_writes_stmts, FunctionSafetyScan,
    LocalWrite,
};
use super::super::i64_pair::{HELPER_HI, HELPER_OVF, HELPER_RH, HELPER_RL};
use super::coalesce::{coalesce_disjoint_locals_decl, CoalescePolicy};

const MIN_PARENT_LOCALS: usize = 80;
const MIN_SWITCH_CASES: usize = 4;
const MIN_ARM_EXCLUSIVE_LOCALS: usize = 14;
/// Minimum exclusive locals required to outline a `try/catch`-bearing switch arm outside a loop:
/// prevents emitting a separate module-level arrow wrapper + argument list for tiny drop-cleanup
/// arms that barely shrink the parent frame.
const MIN_TRY_ARM_EXCLUSIVE_LOCALS: usize = 4;
/// Higher exclusive-local bar for loop-nested switches (e.g. parser/renderer token loops): keeps
/// small/medium hot arms inline on JSC/V8 while still outlining genuinely heavy cold arms.
const MIN_LOOP_ARM_EXCLUSIVE_LOCALS: usize = 20;
const MIN_CASES_FOR_TRY_OUTLINE: usize = 6;
const MAX_OUTLINE_PARAMS: usize = 8;

/// Compact JS byte size above which a contiguous straight-line statement run is outlined into
/// chunks to stay well under V8's `--max-optimized-bytecode-size` TurboFan cliff.
const STRAIGHT_LINE_TRIGGER_BYTES: usize = 24_000;
/// Target compact JS byte size per outlined straight-line chunk.
const STRAIGHT_LINE_TARGET_CHUNK_BYTES: usize = 14_000;
const STRAIGHT_LINE_MIN_CHUNKS: usize = 2;
const STRAIGHT_LINE_MAX_CHUNKS: usize = 16;
const STRAIGHT_LINE_MAX_DIRECT_VAL_PARAMS: usize = 8;

/// Upper bound on `collect_fn_locals(params, body).0.len()` computed without allocating sets.
fn count_top_level_local_decls(params: &[String], body: &[Stmt]) -> usize {
    let mut count = params.len();
    for stmt in body {
        match stmt {
            Stmt::Let(_, _) | Stmt::Const(_, _) => count += 1,
            Stmt::Lets(decls) => count += decls.len(),
            _ => break,
        }
    }
    count
}

/// Mirrors [`visit_blocks_for_switches`] to cheaply reject functions with no `switch` meeting
/// `min_cases` before allocating `local_names` / `fn_mentions` hash tables.
fn has_switch_with_min_cases(stmts: &[Stmt], min_cases: usize) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Switch(_, cases) => {
                if cases.len() >= min_cases {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::Block(inner_stmts)
                | Stmt::While(_, inner_stmts)
                | Stmt::LoopForever(inner_stmts) => {
                    if has_switch_with_min_cases(inner_stmts, min_cases) {
                        return true;
                    }
                }
                Stmt::Switch(_, cases) if cases.len() >= min_cases => {
                    return true;
                }
                _ => {}
            },
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                if has_switch_with_min_cases(inner, min_cases) {
                    return true;
                }
            }
            Stmt::If(_, tb, eb) => {
                if has_switch_with_min_cases(tb, min_cases)
                    || eb
                        .as_ref()
                        .is_some_and(|e| has_switch_with_min_cases(e, min_cases))
                {
                    return true;
                }
            }
            Stmt::TryCatch { body, handler, .. }
                if has_switch_with_min_cases(body, min_cases)
                    || has_switch_with_min_cases(handler, min_cases) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Outlines heavy or `try/catch`-bearing `switch` arms and huge (`> 24 KB`) straight-line
/// statement runs of a function into module-level `const` arrow helpers stored in
/// `hoisted_consts`.
#[cfg(test)]
pub(crate) fn outline_large_switch_arms(
    decl: &mut Stmt,
    fn_name: &str,
    hoisted_consts: &mut BTreeMap<JsName, Expr>,
) {
    outline_large_switch_arms_with_spills(decl, fn_name, &[], hoisted_consts);
}

/// Like [`outline_large_switch_arms`], passing the authoritative flat-ABI spill register names
/// (`$r1..$rN`, including any renamed spills) so outlined helpers never lift live-in scratch reads.
pub(crate) fn outline_large_switch_arms_with_spills(
    decl: &mut Stmt,
    fn_name: &str,
    spills: &[JsName],
    hoisted_consts: &mut BTreeMap<JsName, Expr>,
) {
    let mut helper_idx = 0usize;
    if let Stmt::FunctionDecl { params, body, .. } = decl {
        if count_top_level_local_decls(params, body) >= MIN_PARENT_LOCALS
            && has_switch_with_min_cases(body, MIN_SWITCH_CASES)
        {
            let (local_names, uninit_locals) = collect_fn_locals(params, body);
            if local_names.len() >= MIN_PARENT_LOCALS {
                // Tally identifier mentions across the function body excluding the top-level `let ...;`
                // declaration statement so declared-only variables have 0 mentions.
                let mut fn_mentions: HashMap<String, usize> = HashMap::new();
                for stmt in body.iter() {
                    if matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None)) {
                        continue;
                    }
                    jsast::visit_idents(stmt, &mut |id| {
                        if let Some(cnt) = fn_mentions.get_mut(id) {
                            *cnt += 1;
                        } else {
                            fn_mentions.insert(id.to_owned(), 1);
                        }
                    });
                }

                let mut removed_from_parent: HashSet<String> = HashSet::new();
                let mut ctx = OutlineCtx {
                    fn_name,
                    spills,
                    local_names: &local_names,
                    uninit_locals: &uninit_locals,
                    fn_mentions: &fn_mentions,
                    helper_idx: &mut helper_idx,
                    hoisted_consts,
                    removed_from_parent: &mut removed_from_parent,
                };

                visit_blocks_for_switches(body, None, false, false, &mut ctx);

                if !removed_from_parent.is_empty() {
                    strip_removed_locals_from_decls(body, &removed_from_parent);
                }
            }
        }
    }

    outline_large_straight_line_runs(decl, fn_name, spills, hoisted_consts);
    outline_cold_panic_branches(decl, fn_name, spills, hoisted_consts);
}

struct OutlineCtx<'a> {
    fn_name: &'a str,
    spills: &'a [JsName],
    local_names: &'a HashSet<String>,
    uninit_locals: &'a HashSet<String>,
    fn_mentions: &'a HashMap<String, usize>,
    helper_idx: &'a mut usize,
    hoisted_consts: &'a mut BTreeMap<JsName, Expr>,
    removed_from_parent: &'a mut HashSet<String>,
}

fn strip_removed_locals_from_decls(body: &mut Vec<Stmt>, removed: &HashSet<String>) {
    for stmt in body.iter_mut() {
        if let Stmt::Lets(decls) = stmt {
            decls.retain(|(name, init)| init.is_some() || !removed.contains(name));
        }
    }
    body.retain(|s| !matches!(s, Stmt::Lets(d) if d.is_empty()));
}

fn visit_blocks_for_switches(
    stmts: &mut [Stmt],
    enclosing_label: Option<&str>,
    in_loop: bool,
    in_try: bool,
    ctx: &mut OutlineCtx<'_>,
) {
    for i in 0..stmts.len() {
        // Check if `stmts[i]` is `Stmt::Switch`, optionally followed immediately by `throw k;`.
        let trailing_throw_var = match stmts.get(i + 1) {
            Some(Stmt::Throw(Expr::Ident(k))) => Some(k.clone()),
            _ => None,
        };
        if let Stmt::Switch(_, cases) = &mut stmts[i] {
            outline_switch_cases(
                cases,
                enclosing_label,
                trailing_throw_var.as_deref(),
                in_loop,
                in_try,
                ctx,
            );
            continue;
        }
        match &mut stmts[i] {
            Stmt::Labeled(lbl, inner) => {
                let lbl_name = lbl.clone();
                if let Stmt::Block(inner_stmts) = inner.as_mut() {
                    visit_blocks_for_switches(inner_stmts, Some(&lbl_name), in_loop, in_try, ctx);
                } else if let Stmt::Switch(_, cases) = inner.as_mut() {
                    outline_switch_cases(cases, Some(&lbl_name), None, in_loop, in_try, ctx);
                } else if let Stmt::While(_, b) | Stmt::LoopForever(b) = inner.as_mut() {
                    visit_blocks_for_switches(b, None, true, in_try, ctx);
                }
            }
            Stmt::Block(inner) => visit_blocks_for_switches(inner, None, in_loop, in_try, ctx),
            Stmt::If(_, tb, eb) => {
                visit_blocks_for_switches(tb, None, in_loop, in_try, ctx);
                if let Some(e) = eb {
                    visit_blocks_for_switches(e, None, in_loop, in_try, ctx);
                }
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                visit_blocks_for_switches(b, None, true, in_try, ctx);
            }
            Stmt::TryCatch { body, handler, .. } => {
                visit_blocks_for_switches(body, None, in_loop, true, ctx);
                visit_blocks_for_switches(handler, None, in_loop, in_try, ctx);
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct ArmFlowScan {
    disqualified: bool,
    has_try_catch: bool,
    has_return: bool,
    top_switch_breaks: usize,
    exit_label_breaks: usize,
}

fn scan_arm_flow(stmts: &[Stmt], exit_label: Option<&str>) -> ArmFlowScan {
    struct Scanner<'a> {
        exit_label: Option<&'a str>,
        inner_labels: HashSet<String>,
        loop_depth: usize,
        switch_depth: usize,
        out: ArmFlowScan,
    }
    impl Scanner<'_> {
        fn scan_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                if self.out.disqualified {
                    return;
                }
                self.scan_stmt(s);
            }
        }
        fn scan_stmt(&mut self, stmt: &Stmt) {
            if self.out.disqualified {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } | Stmt::Import { .. } => {
                    self.out.disqualified = true;
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.out.has_try_catch = true;
                    self.scan_stmts(body);
                    self.scan_stmts(handler);
                }
                Stmt::Return(e) => {
                    self.out.has_return = true;
                    if let Some(expr) = e {
                        self.scan_expr(expr);
                    }
                }
                Stmt::Break(None) => {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        self.out.top_switch_breaks += 1;
                    }
                }
                Stmt::Break(Some(lbl)) => {
                    if !self.inner_labels.contains(lbl) {
                        if self.exit_label == Some(lbl.as_str()) {
                            self.out.exit_label_breaks += 1;
                        } else {
                            self.out.disqualified = true;
                        }
                    }
                }
                Stmt::Continue(None) => {
                    if self.loop_depth == 0 {
                        self.out.disqualified = true;
                    }
                }
                Stmt::Continue(Some(lbl)) => {
                    if !self.inner_labels.contains(lbl) {
                        self.out.disqualified = true;
                    }
                }
                Stmt::Labeled(lbl, inner) => {
                    let added = self.inner_labels.insert(lbl.clone());
                    self.scan_stmt(inner);
                    if added {
                        self.inner_labels.remove(lbl);
                    }
                }
                Stmt::While(cond, b) => {
                    self.scan_expr(cond);
                    self.loop_depth += 1;
                    self.scan_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::LoopForever(b) => {
                    self.loop_depth += 1;
                    self.scan_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::Switch(disc, cases) => {
                    self.scan_expr(disc);
                    self.switch_depth += 1;
                    for c in cases {
                        for t in c.tests() {
                            self.scan_expr(t);
                        }
                        self.scan_stmts(c.body());
                    }
                    self.switch_depth -= 1;
                }
                Stmt::If(cond, tb, eb) => {
                    self.scan_expr(cond);
                    self.scan_stmts(tb);
                    if let Some(e) = eb {
                        self.scan_stmts(e);
                    }
                }
                Stmt::Block(b) => self.scan_stmts(b),
                Stmt::ExprStmt(e) | Stmt::Throw(e) => self.scan_expr(e),
                Stmt::Let(_, init) => {
                    if let Some(e) = init {
                        self.scan_expr(e);
                    }
                }
                Stmt::Const(_, e) => self.scan_expr(e),
                Stmt::Lets(decls) => {
                    for (_, init) in decls {
                        if let Some(e) = init {
                            self.scan_expr(e);
                        }
                    }
                }
                Stmt::Comment(_) | Stmt::Loc(_) => {}
            }
        }
        fn scan_expr(&mut self, expr: &Expr) {
            struct ExprCheck(bool);
            impl Visit for ExprCheck {
                fn visit_assign_target(&mut self, target: &AssignTarget) {
                    if self.0 {
                        return;
                    }
                    if let AssignTarget::Ident(id) = target {
                        if id == "arguments" || id == "this" {
                            self.0 = true;
                            return;
                        }
                    }
                    jsast::walk_assign_target(self, target);
                }
                fn visit_expr(&mut self, expr: &Expr) {
                    if self.0 {
                        return;
                    }
                    match expr {
                        Expr::Raw(_) => {
                            self.0 = true;
                        }
                        Expr::Ident(id) if id == "arguments" || id == "this" => {
                            self.0 = true;
                        }
                        _ => jsast::walk_expr(self, expr),
                    }
                }
            }
            let mut c = ExprCheck(false);
            c.visit_expr(expr);
            if c.0 {
                self.out.disqualified = true;
            }
        }
    }
    let mut s = Scanner {
        exit_label,
        inner_labels: HashSet::new(),
        loop_depth: 0,
        switch_depth: 0,
        out: ArmFlowScan::default(),
    };
    s.scan_stmts(stmts);
    s.out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArmExitMode<'a> {
    /// Exits normally via `break exit_label;` (returning optional `ret_var`), and optionally
    /// unwinds via top-level `break;` -> `throw throw_var;`.
    LabeledExit {
        exit_label: &'a str,
        ret_var: Option<&'a str>,
        throw_var: Option<&'a str>,
    },
    /// Exits normally via top-level switch `break;` (returning optional `ret_var`).
    SwitchBreak { ret_var: Option<&'a str> },
    /// Exits exclusively via `return expr;` / `throw expr;`.
    DirectReturn,
}

fn rewrite_arm_exits(
    stmts: &mut [Stmt],
    mode: ArmExitMode<'_>,
    loop_depth: usize,
    switch_depth: usize,
) {
    let ret_stmt = |ret_var: Option<&str>| Stmt::Return(ret_var.map(jsast::id));
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::Break(Some(lbl)) => {
                if let ArmExitMode::LabeledExit {
                    exit_label,
                    ret_var,
                    ..
                } = mode
                {
                    if lbl == exit_label {
                        *stmt = ret_stmt(ret_var);
                    }
                }
            }
            Stmt::Break(None) if loop_depth == 0 && switch_depth == 0 => match mode {
                ArmExitMode::LabeledExit {
                    throw_var: Some(tv),
                    ..
                } => {
                    *stmt = Stmt::Throw(jsast::id(tv));
                }
                ArmExitMode::SwitchBreak { ret_var } => {
                    *stmt = ret_stmt(ret_var);
                }
                ArmExitMode::LabeledExit {
                    throw_var: None, ..
                }
                | ArmExitMode::DirectReturn => {}
            },
            Stmt::If(_, tb, eb) => {
                rewrite_arm_exits(tb, mode, loop_depth, switch_depth);
                if let Some(e) = eb {
                    rewrite_arm_exits(e, mode, loop_depth, switch_depth);
                }
            }
            Stmt::Block(b) => {
                rewrite_arm_exits(b, mode, loop_depth, switch_depth);
            }
            Stmt::Labeled(_, inner) => {
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                rewrite_arm_exits(&mut tmp, mode, loop_depth, switch_depth);
                **inner = tmp.pop().expect("labeled inner");
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                rewrite_arm_exits(b, mode, loop_depth + 1, switch_depth);
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    rewrite_arm_exits(c.body_mut(), mode, loop_depth, switch_depth + 1);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                rewrite_arm_exits(body, mode, loop_depth, switch_depth);
                rewrite_arm_exits(handler, mode, loop_depth, switch_depth);
            }
            _ => {}
        }
    }
}

fn collect_closure_captured_idents(stmts: &[Stmt]) -> HashSet<String> {
    struct CaptureCollector {
        in_nested: bool,
        out: HashSet<String>,
    }
    impl jsast::Visit for CaptureCollector {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if let Stmt::FunctionDecl { .. } = stmt {
                let prev = self.in_nested;
                self.in_nested = true;
                jsast::walk_stmt(self, stmt);
                self.in_nested = prev;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Arrow(..) = expr {
                let prev = self.in_nested;
                self.in_nested = true;
                jsast::walk_expr(self, expr);
                self.in_nested = prev;
                return;
            }
            if self.in_nested {
                if let Expr::Ident(name) = expr {
                    self.out.insert(name.clone());
                }
            }
            jsast::walk_expr(self, expr);
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.in_nested {
                if let AssignTarget::Ident(name) = target {
                    self.out.insert(name.clone());
                }
            }
            jsast::walk_assign_target(self, target);
        }
    }
    let mut collector = CaptureCollector {
        in_nested: false,
        out: HashSet::new(),
    };
    collector.visit_stmts(stmts);
    collector.out
}

fn outline_switch_cases(
    cases: &mut [jsast::SwitchCase],
    enclosing_label: Option<&str>,
    trailing_throw_var: Option<&str>,
    in_loop: bool,
    in_try: bool,
    ctx: &mut OutlineCtx<'_>,
) {
    let total_cases = cases.len();
    if total_cases < MIN_SWITCH_CASES {
        return;
    }
    for case in cases.iter_mut() {
        if case.is_default() || case.body().is_empty() {
            continue;
        }
        // Reject any arm that can fall through to the next case.
        let terminates = matches!(
            case.body().last(),
            Some(Stmt::Break(_) | Stmt::Return(_) | Stmt::Throw(_))
        );
        if !terminates {
            continue;
        }
        let flow = scan_arm_flow(case.body(), enclosing_label);
        if flow.disqualified {
            continue;
        }

        enum ArmExitShape<'a> {
            LabeledExit {
                exit_label: &'a str,
                throw_var: Option<&'a str>,
            },
            SwitchBreak,
            DirectReturn,
        }

        let exit_shape = if !flow.has_return && flow.exit_label_breaks > 0 {
            let Some(exit_label) = enclosing_label else {
                continue;
            };
            let throw_var = if flow.top_switch_breaks > 0 {
                let Some(tv) = trailing_throw_var else {
                    continue;
                };
                Some(tv)
            } else {
                None
            };
            ArmExitShape::LabeledExit {
                exit_label,
                throw_var,
            }
        } else if !flow.has_return && flow.exit_label_breaks == 0 && flow.top_switch_breaks > 0 {
            if trailing_throw_var.is_some() {
                continue;
            }
            ArmExitShape::SwitchBreak
        } else if flow.has_return && flow.exit_label_breaks == 0 && flow.top_switch_breaks == 0 {
            ArmExitShape::DirectReturn
        } else {
            continue;
        };

        let arm_mentions = tally_ident_mentions(case.body());
        if has_live_in_scratch_global(case.body(), &arm_mentions, ctx.local_names, ctx.spills) {
            continue;
        }
        let mut exclusive_locals: BTreeSet<String> = BTreeSet::new();
        for (name, &arm_count) in &arm_mentions {
            if arm_count > 0
                && ctx.uninit_locals.contains(name)
                && ctx.fn_mentions.get(name).copied().unwrap_or(0) == arm_count
            {
                exclusive_locals.insert(name.clone());
            }
        }
        // Inside a loop, a parent `uninit_local` can only move into helper-local `exclusive_locals`
        // if it is NOT live-in at arm entry (every path writes it before reading) and NOT captured
        // by a closure/nested function; otherwise moving it resets loop-carried state each call.
        if in_loop && !exclusive_locals.is_empty() {
            let cand_set: HashSet<String> = exclusive_locals.iter().cloned().collect();
            let tracked = VarIndex::from_set(&cand_set);
            let mut live_in_arm = LiveBitSet::new(tracked.len());
            walk_stmts_live_backward(case.body(), &mut live_in_arm, &tracked, false);
            let captured = collect_closure_captured_idents(case.body());
            exclusive_locals.retain(|name| {
                !tracked.contains_in_slice(live_in_arm.words(), name) && !captured.contains(name)
            });
        }
        let heavy = if in_loop {
            exclusive_locals.len() >= MIN_LOOP_ARM_EXCLUSIVE_LOCALS
                || (total_cases >= MIN_CASES_FOR_TRY_OUTLINE
                    && flow.has_try_catch
                    && exclusive_locals.len() >= MIN_ARM_EXCLUSIVE_LOCALS)
        } else {
            exclusive_locals.len() >= MIN_ARM_EXCLUSIVE_LOCALS
                || (total_cases >= MIN_CASES_FOR_TRY_OUTLINE
                    && flow.has_try_catch
                    && exclusive_locals.len() >= MIN_TRY_ARM_EXCLUSIVE_LOCALS)
        };
        if !heavy {
            continue;
        }

        // Collect all variables written inside this arm (excluding catch bindings).
        let mut arm_written: BTreeSet<String> = BTreeSet::new();
        let mut catch_bindings: HashSet<String> = HashSet::new();
        let scan_res = visit_local_writes_stmts(case.body(), |name, kind, _| match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::CatchBinding => {
                catch_bindings.insert(name.to_owned());
            }
            _ => {
                arm_written.insert(name.to_owned());
            }
        });
        if scan_res.has_raw {
            continue;
        }

        // Only parent locals (`ctx.local_names`) written by the arm need write-back handling;
        // module-level globals (e.g. `$h` multi-return slot) remain directly accessible in module
        // scope from the outlined helper.
        let mut non_excl_writes: Vec<String> = arm_written
            .iter()
            .filter(|n| {
                ctx.local_names.contains(*n)
                    && !exclusive_locals.contains(*n)
                    && !catch_bindings.contains(*n)
            })
            .cloned()
            .collect();

        // Inside `try { ... }`, a throw inside the outlined helper skips the parent's write-back
        // assignment (`rv = $ol(...)`), so the `catch` handler would observe stale parent locals.
        if in_try && !non_excl_writes.is_empty() {
            continue;
        }

        // Allow writing the trailing unwind throw variable `k` inside Mode A arms: `k` becomes a
        // helper-local variable thrown directly on `break;`.
        let helper_throw_var: Option<&str> = match exit_shape {
            ArmExitShape::LabeledExit {
                throw_var: Some(tv),
                ..
            } => {
                non_excl_writes.retain(|n| n != tv);
                Some(tv)
            }
            _ => None,
        };

        let ret_var: Option<String> = match exit_shape {
            ArmExitShape::DirectReturn => {
                if !non_excl_writes.is_empty() {
                    continue;
                }
                None
            }
            ArmExitShape::LabeledExit { .. } | ArmExitShape::SwitchBreak => {
                if non_excl_writes.len() > 1 {
                    continue;
                }
                non_excl_writes.pop()
            }
        };

        let mode = match exit_shape {
            ArmExitShape::LabeledExit {
                exit_label,
                throw_var,
            } => ArmExitMode::LabeledExit {
                exit_label,
                ret_var: ret_var.as_deref(),
                throw_var,
            },
            ArmExitShape::SwitchBreak => ArmExitMode::SwitchBreak {
                ret_var: ret_var.as_deref(),
            },
            ArmExitShape::DirectReturn => ArmExitMode::DirectReturn,
        };

        // Collect live-in parent locals/params read inside the arm. If `ret_var` exists, also
        // pass it in as a parameter so any path that exits without reassigning `ret_var` preserves
        // its incoming value faithfully.
        let mut live_in: BTreeSet<String> = BTreeSet::new();
        for name in arm_mentions.keys() {
            if ctx.local_names.contains(name)
                && !exclusive_locals.contains(name)
                && !catch_bindings.contains(name)
                && helper_throw_var != Some(name.as_str())
            {
                live_in.insert(name.clone());
            }
        }
        if let Some(rv) = &ret_var {
            live_in.insert(rv.clone());
        }
        if live_in.len() > MAX_OUTLINE_PARAMS {
            continue;
        }

        // Build the outlined helper body.
        let mut helper_body = std::mem::take(case.body_mut());
        rewrite_arm_exits(&mut helper_body, mode, 0, 0);
        let mut helper_lets: Vec<(String, Option<Expr>)> =
            exclusive_locals.iter().map(|n| (n.clone(), None)).collect();
        if let Some(tv) = helper_throw_var {
            if !exclusive_locals.contains(tv) && !live_in.contains(tv) {
                helper_lets.push((tv.to_owned(), None));
            }
        }
        if !helper_lets.is_empty() {
            helper_body.insert(0, jsast::lets(helper_lets));
        }

        let param_list: Vec<String> = live_in.iter().cloned().collect();
        let arg_exprs: Vec<Expr> = param_list.iter().map(jsast::id).collect();
        let helper_name = format!("$ol_{}_{}", ctx.fn_name, *ctx.helper_idx);
        *ctx.helper_idx += 1;

        let arrow = Expr::Arrow(param_list, ArrowBody::Block(helper_body));
        ctx.hoisted_consts
            .insert(JsName::new(helper_name.clone()), arrow);
        ctx.removed_from_parent.extend(exclusive_locals);

        let call_expr = jsast::call(jsast::id(&helper_name), arg_exprs);
        *case.body_mut() = match mode {
            ArmExitMode::DirectReturn => vec![Stmt::Return(Some(call_expr))],
            ArmExitMode::LabeledExit {
                exit_label,
                ret_var,
                ..
            } => {
                let mut stmts = Vec::with_capacity(2);
                if let Some(rv) = ret_var {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(rv),
                        call_expr,
                    ));
                } else {
                    stmts.push(Stmt::ExprStmt(call_expr));
                }
                stmts.push(Stmt::Break(Some(exit_label.to_owned())));
                stmts
            }
            ArmExitMode::SwitchBreak { ret_var } => {
                let mut stmts = Vec::with_capacity(2);
                if let Some(rv) = ret_var {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(rv),
                        call_expr,
                    ));
                } else {
                    stmts.push(Stmt::ExprStmt(call_expr));
                }
                stmts.push(Stmt::Break(None));
                stmts
            }
        };
    }
}

// =============================================================================================
// General straight-line sequence outliner (V8 TurboFan bytecode-cliff mitigation)
// =============================================================================================

/// Fast zero-allocation short-circuiting lower-bound check for whether a statement slice's compact
/// JS byte length reaches `limit`, rejecting normal-sized functions before printing any statements
/// and stopping immediately once `limit` is reached on giant functions.
fn estimate_stmts_bytes_reaches(stmts: &[Stmt], limit: usize) -> bool {
    let mut acc = 0usize;
    add_stmts_bytes_capped(stmts, limit, &mut acc)
}

fn estimate_expr_bytes_reaches(expr: &Expr, limit: usize) -> bool {
    let mut acc = 0usize;
    add_expr_bytes_capped(expr, limit, &mut acc)
}

fn add_stmts_bytes_capped(stmts: &[Stmt], limit: usize, acc: &mut usize) -> bool {
    for stmt in stmts {
        if add_stmt_bytes_capped(stmt, limit, acc) {
            return true;
        }
    }
    *acc >= limit
}

fn add_stmt_bytes_capped(stmt: &Stmt, limit: usize, acc: &mut usize) -> bool {
    match stmt {
        Stmt::ExprStmt(e) => {
            *acc += 1;
            add_expr_bytes_capped(e, limit, acc)
        }
        Stmt::Return(Some(e)) => {
            *acc += 7;
            add_expr_bytes_capped(e, limit, acc)
        }
        Stmt::Return(None) => {
            *acc += 7;
            *acc >= limit
        }
        Stmt::Throw(e) => {
            *acc += 6;
            add_expr_bytes_capped(e, limit, acc)
        }
        Stmt::Let(n, Some(e)) => {
            *acc += 5 + n.len();
            add_expr_bytes_capped(e, limit, acc)
        }
        Stmt::Let(n, None) => {
            *acc += 5 + n.len();
            *acc >= limit
        }
        Stmt::Const(n, e) => {
            *acc += 7 + n.len();
            add_expr_bytes_capped(e, limit, acc)
        }
        Stmt::Lets(decls) => {
            *acc += 4;
            for (n, init) in decls {
                *acc += n.len() + 1;
                if let Some(e) = init {
                    *acc += 1;
                    if add_expr_bytes_capped(e, limit, acc) {
                        return true;
                    }
                } else if *acc >= limit {
                    return true;
                }
            }
            *acc >= limit
        }
        Stmt::Block(b) => {
            *acc += 2;
            add_stmts_bytes_capped(b, limit, acc)
        }
        Stmt::If(c, tb, eb) => {
            *acc += 5;
            if add_expr_bytes_capped(c, limit, acc) || add_stmts_bytes_capped(tb, limit, acc) {
                return true;
            }
            if let Some(e) = eb {
                *acc += 6;
                return add_stmts_bytes_capped(e, limit, acc);
            }
            *acc >= limit
        }
        Stmt::While(c, b) => {
            *acc += 8;
            add_expr_bytes_capped(c, limit, acc) || add_stmts_bytes_capped(b, limit, acc)
        }
        Stmt::LoopForever(b) => {
            *acc += 8;
            add_stmts_bytes_capped(b, limit, acc)
        }
        Stmt::Labeled(l, inner) => {
            *acc += l.len() + 1;
            add_stmt_bytes_capped(inner, limit, acc)
        }
        Stmt::Switch(d, cases) => {
            *acc += 10;
            if add_expr_bytes_capped(d, limit, acc) {
                return true;
            }
            for c in cases {
                *acc += 8;
                for t in c.tests() {
                    if add_expr_bytes_capped(t, limit, acc) {
                        return true;
                    }
                }
                if add_stmts_bytes_capped(c.body(), limit, acc) {
                    return true;
                }
            }
            *acc >= limit
        }
        Stmt::TryCatch {
            body,
            binding,
            handler,
        } => {
            *acc += 14 + binding.len();
            add_stmts_bytes_capped(body, limit, acc) || add_stmts_bytes_capped(handler, limit, acc)
        }
        Stmt::Break(l) => {
            *acc += 6 + l.as_ref().map_or(0, String::len);
            *acc >= limit
        }
        Stmt::Continue(l) => {
            *acc += 9 + l.as_ref().map_or(0, String::len);
            *acc >= limit
        }
        Stmt::FunctionDecl { name, params, body } => {
            *acc += 12 + name.len() + params.iter().map(|p| p.len() + 1).sum::<usize>();
            add_stmts_bytes_capped(body, limit, acc)
        }
        Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => *acc >= limit,
    }
}

fn add_assign_target_bytes_capped(target: &AssignTarget, limit: usize, acc: &mut usize) -> bool {
    match target {
        AssignTarget::Ident(n) => {
            *acc += n.len();
            *acc >= limit
        }
        AssignTarget::Member { object: o, prop: p } => {
            *acc += 1 + p.as_str().len();
            add_expr_bytes_capped(o, limit, acc)
        }
        AssignTarget::Index(o, i) => {
            *acc += 2;
            add_expr_bytes_capped(o, limit, acc) || add_expr_bytes_capped(i, limit, acc)
        }
    }
}

fn add_expr_bytes_capped(expr: &Expr, limit: usize, acc: &mut usize) -> bool {
    match expr {
        Expr::Ident(n) => *acc += n.len(),
        Expr::Num(_) => *acc += 1,
        Expr::Raw(s) => *acc += s.len(),
        Expr::BigInt(s) => *acc += s.len() + 1,
        Expr::Str(s) => *acc += s.len() + 2,
        Expr::Bool(b) => *acc += if *b { 4 } else { 5 },
        Expr::Null => *acc += 4,
        Expr::Undefined => *acc += 6,
        Expr::Unary(_, e) => {
            *acc += 1;
            return add_expr_bytes_capped(e, limit, acc);
        }
        Expr::Binary(_, l, r) => {
            *acc += 1;
            return add_expr_bytes_capped(l, limit, acc) || add_expr_bytes_capped(r, limit, acc);
        }
        Expr::Assign(l, r) => {
            *acc += 1;
            return add_assign_target_bytes_capped(l, limit, acc)
                || add_expr_bytes_capped(r, limit, acc);
        }
        Expr::CompoundAssign(_, l, r) => {
            *acc += 2;
            return add_assign_target_bytes_capped(l, limit, acc)
                || add_expr_bytes_capped(r, limit, acc);
        }
        Expr::Cond(c, t, e) => {
            *acc += 2;
            return add_expr_bytes_capped(c, limit, acc)
                || add_expr_bytes_capped(t, limit, acc)
                || add_expr_bytes_capped(e, limit, acc);
        }
        Expr::Member(o, p) => {
            *acc += 1 + p.len();
            return add_expr_bytes_capped(o, limit, acc);
        }
        Expr::Index(o, i) => {
            *acc += 2;
            return add_expr_bytes_capped(o, limit, acc) || add_expr_bytes_capped(i, limit, acc);
        }
        Expr::Call(c, args) => {
            *acc += 2;
            if add_expr_bytes_capped(c, limit, acc) {
                return true;
            }
            for a in args {
                *acc += 1;
                if add_expr_bytes_capped(a.expr(), limit, acc) {
                    return true;
                }
            }
        }
        Expr::New(c, args) => {
            *acc += 6;
            if add_expr_bytes_capped(c, limit, acc) {
                return true;
            }
            for a in args {
                *acc += 1;
                if add_expr_bytes_capped(a.expr(), limit, acc) {
                    return true;
                }
            }
        }
        Expr::Array(items) => {
            *acc += 2;
            for a in items {
                *acc += 1;
                if add_expr_bytes_capped(a.expr(), limit, acc) {
                    return true;
                }
            }
        }
        Expr::Object(entries) => {
            *acc += 2;
            for (k, v) in entries {
                *acc += k.as_str().len() + 2;
                if add_expr_bytes_capped(v, limit, acc) {
                    return true;
                }
            }
        }
        Expr::Seq(items) => {
            for e in items {
                *acc += 1;
                if add_expr_bytes_capped(e, limit, acc) {
                    return true;
                }
            }
        }
        Expr::Arrow(params, body) => {
            *acc += 4 + params.iter().map(|p| p.len() + 1).sum::<usize>();
            return match body {
                ArrowBody::Expr(e) => add_expr_bytes_capped(e, limit, acc),
                ArrowBody::Block(b) => add_stmts_bytes_capped(b, limit, acc),
            };
        }
    }
    *acc >= limit
}

fn is_spill_global_name(name: &str, spills: &[JsName]) -> bool {
    spills.iter().any(|s| s.as_str() == name)
        || name
            .strip_prefix("$r")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn is_scratch_global_name(name: &str, spills: &[JsName]) -> bool {
    matches!(name, HELPER_HI | HELPER_OVF | HELPER_RL | HELPER_RH)
        || is_spill_global_name(name, spills)
}

/// Returns `true` if `stmts` may read a flat-ABI spill register (`$r1..$rN`, including renamed
/// spills) or `i64_pair` scratch global (`$__mires_i64_*`) without a dominating local write inside
/// `stmts`. Outlining such a fragment into a standalone helper would read an unproduced scratch
/// global at helper entry.
fn has_live_in_scratch_global(
    stmts: &[Stmt],
    mentions: &HashMap<String, usize>,
    local_names: &HashSet<String>,
    spills: &[JsName],
) -> bool {
    let mut scratch_set: HashSet<String> = HashSet::new();
    for name in mentions.keys() {
        if !local_names.contains(name) && is_scratch_global_name(name, spills) {
            scratch_set.insert(name.clone());
        }
    }
    if scratch_set.is_empty() {
        return false;
    }
    let tracked = VarIndex::from_set_with_spills(&scratch_set, spills);
    let mut live = LiveBitSet::new(tracked.len());
    walk_stmts_live_backward(stmts, &mut live, &tracked, false);
    !live.is_empty()
}

fn is_i64_helper_callee(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(id) if id.starts_with("$__mires_i64_") || id.starts_with("$__mires_u64_"))
}

#[derive(Clone, Eq, PartialEq)]
struct LiveBitSet {
    words: Vec<u64>,
}

impl LiveBitSet {
    fn new(bits: usize) -> Self {
        Self {
            words: vec![0; bits.div_ceil(64)],
        }
    }

    fn from_slice(words: &[u64]) -> Self {
        Self {
            words: words.to_vec(),
        }
    }

    fn words(&self) -> &[u64] {
        &self.words
    }

    fn set(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    fn clear(&mut self, idx: usize) {
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    fn clear_all(&mut self) {
        self.words.fill(0);
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    fn union_with(&mut self, other: &Self) -> bool {
        self.union_slice(&other.words)
    }

    fn union_slice(&mut self, other: &[u64]) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(other) {
            let next = *a | b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(wi, &word)| BitIter {
                word,
                base: wi << 6,
            })
    }
}

struct BitIter {
    word: u64,
    base: usize,
}

impl Iterator for BitIter {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + tz)
    }
}

/// Flat row-major bitset table (`rows × ceil(bits / 64)` `u64` words) for single-allocation
/// per-statement backward liveness tables.
struct BitMatrix {
    stride: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    fn new(rows: usize, bits: usize) -> Self {
        let stride = bits.div_ceil(64);
        Self {
            stride,
            data: vec![0; rows * stride],
        }
    }

    fn row(&self, idx: usize) -> &[u64] {
        let start = idx * self.stride;
        &self.data[start..start + self.stride]
    }

    fn set_row(&mut self, idx: usize, src: &[u64]) {
        let start = idx * self.stride;
        self.data[start..start + self.stride].copy_from_slice(src);
    }
}

fn bit_slice_contains(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

fn bit_slice_count_ones(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// Canonical interning table mapping tracked variable names to dense `0..N` bitset indices.
struct VarIndex {
    names: Vec<String>,
    by_name: HashMap<String, usize>,
    helper_hi: Option<usize>,
    helper_ovf: Option<usize>,
    helper_rl: Option<usize>,
    helper_rh: Option<usize>,
    ret_spill_bits: LiveBitSet,
}

impl VarIndex {
    fn from_set(set: &HashSet<String>) -> Self {
        Self::from_set_with_spills(set, &[])
    }

    fn from_set_with_spills(set: &HashSet<String>, spills: &[JsName]) -> Self {
        let mut names: Vec<String> = set.iter().cloned().collect();
        names.sort_unstable();
        let mut by_name = HashMap::with_capacity(names.len());
        let mut ret_spill_bits = LiveBitSet::new(names.len());
        for (idx, name) in names.iter().enumerate() {
            by_name.insert(name.clone(), idx);
            if is_spill_global_name(name, spills) {
                ret_spill_bits.set(idx);
            }
        }
        let helper_hi = by_name.get(HELPER_HI).copied();
        let helper_ovf = by_name.get(HELPER_OVF).copied();
        let helper_rl = by_name.get(HELPER_RL).copied();
        let helper_rh = by_name.get(HELPER_RH).copied();
        Self {
            names,
            by_name,
            helper_hi,
            helper_ovf,
            helper_rl,
            helper_rh,
            ret_spill_bits,
        }
    }

    fn len(&self) -> usize {
        self.names.len()
    }

    fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    fn get(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    fn name(&self, idx: usize) -> &str {
        &self.names[idx]
    }

    fn contains_in_slice(&self, words: &[u64], name: &str) -> bool {
        self.get(name)
            .is_some_and(|idx| bit_slice_contains(words, idx))
    }
}

/// Backward liveness step over one expression for any tracked variable table `tracked`.
fn walk_expr_live_backward(
    expr: &Expr,
    live: &mut LiveBitSet,
    tracked: &VarIndex,
    track_i64_calls: bool,
) {
    match expr {
        Expr::Ident(n) => {
            if let Some(idx) = tracked.get(n) {
                live.set(idx);
            }
        }
        Expr::Assign(lhs, rhs) => {
            if let AssignTarget::Ident(n) = lhs {
                if let Some(idx) = tracked.get(n) {
                    live.clear(idx);
                }
                walk_expr_live_backward(rhs, live, tracked, track_i64_calls);
            } else {
                walk_expr_live_backward(rhs, live, tracked, track_i64_calls);
                walk_assign_target_live_backward(lhs, live, tracked, track_i64_calls);
            }
        }
        Expr::CompoundAssign(_, lhs, rhs) => {
            if let AssignTarget::Ident(n) = lhs {
                walk_expr_live_backward(rhs, live, tracked, track_i64_calls);
                if let Some(idx) = tracked.get(n) {
                    live.set(idx);
                }
            } else {
                walk_expr_live_backward(rhs, live, tracked, track_i64_calls);
                walk_assign_target_live_backward(lhs, live, tracked, track_i64_calls);
            }
        }
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            let mut r_live = live.clone();
            walk_expr_live_backward(r, &mut r_live, tracked, track_i64_calls);
            live.union_with(&r_live);
            walk_expr_live_backward(l, live, tracked, track_i64_calls);
        }
        Expr::Cond(c, t, e) => {
            let mut t_live = live.clone();
            walk_expr_live_backward(t, &mut t_live, tracked, track_i64_calls);
            walk_expr_live_backward(e, live, tracked, track_i64_calls);
            live.union_with(&t_live);
            walk_expr_live_backward(c, live, tracked, track_i64_calls);
        }
        Expr::Binary(_, l, r) => {
            walk_expr_live_backward(r, live, tracked, track_i64_calls);
            walk_expr_live_backward(l, live, tracked, track_i64_calls);
        }
        Expr::Index(o, i) => {
            walk_expr_live_backward(i, live, tracked, track_i64_calls);
            walk_expr_live_backward(o, live, tracked, track_i64_calls);
        }
        Expr::Member(o, _) | Expr::Unary(_, o) => {
            walk_expr_live_backward(o, live, tracked, track_i64_calls);
        }
        Expr::Call(c, args) => {
            if track_i64_calls && is_i64_helper_callee(c) {
                for idx in [
                    tracked.helper_hi,
                    tracked.helper_ovf,
                    tracked.helper_rl,
                    tracked.helper_rh,
                ]
                .into_iter()
                .flatten()
                {
                    live.clear(idx);
                }
            }
            for a in args.iter().rev() {
                walk_expr_live_backward(a.expr(), live, tracked, track_i64_calls);
            }
            walk_expr_live_backward(c, live, tracked, track_i64_calls);
        }
        Expr::New(c, args) => {
            for a in args.iter().rev() {
                walk_expr_live_backward(a.expr(), live, tracked, track_i64_calls);
            }
            walk_expr_live_backward(c, live, tracked, track_i64_calls);
        }
        Expr::Object(entries) => {
            for (_, v) in entries.iter().rev() {
                walk_expr_live_backward(v, live, tracked, track_i64_calls);
            }
        }
        Expr::Array(items) => {
            for a in items.iter().rev() {
                walk_expr_live_backward(a.expr(), live, tracked, track_i64_calls);
            }
        }
        Expr::Seq(items) => {
            for e in items.iter().rev() {
                walk_expr_live_backward(e, live, tracked, track_i64_calls);
            }
        }
        Expr::Arrow(..)
        | Expr::Raw(_)
        | Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => {}
    }
}

fn walk_assign_target_live_backward(
    target: &AssignTarget,
    live: &mut LiveBitSet,
    tracked: &VarIndex,
    track_i64_calls: bool,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member { object: o, .. } => {
            walk_expr_live_backward(o, live, tracked, track_i64_calls)
        }
        AssignTarget::Index(o, i) => {
            walk_expr_live_backward(i, live, tracked, track_i64_calls);
            walk_expr_live_backward(o, live, tracked, track_i64_calls);
        }
    }
}

/// Conservative sound backward liveness over a statement list (handles branches, loops, switches,
/// labeled blocks, and `try/catch`).
fn walk_stmts_live_backward(
    stmts: &[Stmt],
    live: &mut LiveBitSet,
    tracked: &VarIndex,
    track_i64_calls: bool,
) {
    for stmt in stmts.iter().rev() {
        walk_stmt_live_backward(stmt, live, tracked, track_i64_calls);
    }
}

fn walk_stmt_live_backward(
    stmt: &Stmt,
    live: &mut LiveBitSet,
    tracked: &VarIndex,
    track_i64_calls: bool,
) {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Throw(e) => {
            walk_expr_live_backward(e, live, tracked, track_i64_calls);
        }
        Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
            if let Some(idx) = tracked.get(n) {
                live.clear(idx);
            }
            walk_expr_live_backward(e, live, tracked, track_i64_calls);
        }
        Stmt::Lets(decls) => {
            for (n, init) in decls.iter().rev() {
                if let Some(e) = init {
                    if let Some(idx) = tracked.get(n) {
                        live.clear(idx);
                    }
                    walk_expr_live_backward(e, live, tracked, track_i64_calls);
                }
            }
        }
        Stmt::Return(opt) => {
            live.clear_all();
            if let Some(e) = opt {
                walk_expr_live_backward(e, live, tracked, track_i64_calls);
            }
            // Flat-ABI return spills (`$r1..$rN`) are implicitly read by the caller on `return`.
            if track_i64_calls {
                live.union_with(&tracked.ret_spill_bits);
            }
        }
        Stmt::Block(b) => walk_stmts_live_backward(b, live, tracked, track_i64_calls),
        Stmt::If(c, tb, eb) => {
            let mut then_live = live.clone();
            walk_stmts_live_backward(tb, &mut then_live, tracked, track_i64_calls);
            if let Some(e) = eb {
                walk_stmts_live_backward(e, live, tracked, track_i64_calls);
            }
            live.union_with(&then_live);
            walk_expr_live_backward(c, live, tracked, track_i64_calls);
        }
        Stmt::Labeled(_, inner) => {
            let mut out = live.clone();
            walk_stmt_live_backward(inner, &mut out, tracked, track_i64_calls);
            // Any labeled `break` may jump directly to after the labeled statement.
            live.union_with(&out);
        }
        Stmt::While(c, b) => {
            *live = compute_loop_live_in(Some(c), b, live.words(), tracked, track_i64_calls);
        }
        Stmt::LoopForever(b) => {
            *live = compute_loop_live_in(None, b, live.words(), tracked, track_i64_calls);
        }
        Stmt::Switch(d, cases) => {
            let after_switch = live.clone();
            let mut dispatch = after_switch.clone();
            let mut fallthrough = after_switch.clone();
            for c in cases.iter().rev() {
                // Conservatively include `after_switch` so unlabeled `break;` exits stay live.
                fallthrough.union_with(&after_switch);
                walk_stmts_live_backward(c.body(), &mut fallthrough, tracked, track_i64_calls);
                dispatch.union_with(&fallthrough);
                if let jsast::SwitchCase::Cases { first, rest, .. } = c {
                    for t in rest.iter().rev() {
                        walk_expr_live_backward(t, &mut dispatch, tracked, track_i64_calls);
                    }
                    walk_expr_live_backward(first, &mut dispatch, tracked, track_i64_calls);
                }
            }
            walk_expr_live_backward(d, &mut dispatch, tracked, track_i64_calls);
            *live = dispatch;
        }
        Stmt::TryCatch { body, handler, .. } => {
            let mut handler_in = live.clone();
            walk_stmts_live_backward(handler, &mut handler_in, tracked, track_i64_calls);
            live.union_with(&handler_in);
            walk_stmts_live_backward(body, live, tracked, track_i64_calls);
            live.union_with(&handler_in);
        }
        Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Let(_, None)
        | Stmt::FunctionDecl { .. }
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Loc(_) => {}
    }
}

fn compute_loop_live_in(
    cond: Option<&Expr>,
    body: &[Stmt],
    live_after: &[u64],
    tracked: &VarIndex,
    track_i64_calls: bool,
) -> LiveBitSet {
    let mut head = LiveBitSet::from_slice(live_after);
    if let Some(c) = cond {
        walk_expr_live_backward(c, &mut head, tracked, track_i64_calls);
    }
    for _ in 0..16 {
        let mut next = head.clone();
        next.union_slice(live_after);
        walk_stmts_live_backward(body, &mut next, tracked, track_i64_calls);
        next.union_slice(live_after);
        if let Some(c) = cond {
            walk_expr_live_backward(c, &mut next, tracked, track_i64_calls);
        }
        if !head.union_with(&next) {
            return head;
        }
    }
    // Non-converged fallback: conservatively mark every tracked variable mentioned in the loop live.
    for stmt in body {
        jsast::visit_idents(stmt, &mut |id| {
            if let Some(idx) = tracked.get(id) {
                head.set(idx);
            }
        });
    }
    head
}

/// Compact bitset tracking whether JS global builtins are shadowed by local bindings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct BuiltinShadowing(u8);

impl BuiltinShadowing {
    const MATH: u8 = 1 << 0;
    const BIGINT: u8 = 1 << 1;
    const NUMBER: u8 = 1 << 2;
    const INT32_ARRAY: u8 = 1 << 3;

    fn from_locals(local_names: &HashSet<String>) -> Self {
        let mut bits = 0;
        if local_names.contains("Math") {
            bits |= Self::MATH;
        }
        if local_names.contains("BigInt") {
            bits |= Self::BIGINT;
        }
        if local_names.contains("Number") {
            bits |= Self::NUMBER;
        }
        if local_names.contains("Int32Array") {
            bits |= Self::INT32_ARRAY;
        }
        Self(bits)
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

fn exact_nonneg_u32(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= u32::MAX as f64 => {
            Some(*n as u32)
        }
        _ => None,
    }
}

fn match_bigint_as_n(expr: &Expr) -> Option<(bool, u32, &Expr)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let [ArgOrElem::Value(bits_arg), ArgOrElem::Value(val_arg)] = args.as_slice() else {
        return None;
    };
    let Expr::Member(obj, prop) = callee.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt") {
        return None;
    }
    let signed = match prop.as_str() {
        "asIntN" => true,
        "asUintN" => false,
        _ => return None,
    };
    let bits = exact_nonneg_u32(bits_arg)?;
    (1..=64).contains(&bits).then_some((signed, bits, val_arg))
}

fn match_number_bigint_as_n(expr: &Expr) -> Option<(bool, u32, &Expr)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if !matches!(callee.as_ref(), Expr::Ident(id) if id == "Number") {
        return None;
    }
    let [ArgOrElem::Value(inner)] = args.as_slice() else {
        return None;
    };
    match_bigint_as_n(inner)
}

fn is_pure_math_builtin_call(callee: &Expr, args: &[ArgOrElem]) -> bool {
    let Expr::Member(obj, prop) = callee else {
        return false;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "Math") {
        return false;
    }
    if !args.iter().all(|a| matches!(a, ArgOrElem::Value(_))) {
        return false;
    }
    match prop.as_str() {
        "imul" => args.len() == 2,
        "clz32" | "abs" | "trunc" | "floor" | "ceil" | "sqrt" => args.len() == 1,
        "min" | "max" => !args.is_empty(),
        _ => false,
    }
}

/// True iff `expr` is guaranteed not to evaluate to a `BigInt` (so bitwise/shift ops combining it
/// with any operand can only produce a signed 32-bit integer or throw, never a `BigInt`).
fn is_guaranteed_non_bigint_expr(expr: &Expr, shadow: BuiltinShadowing) -> bool {
    match expr {
        Expr::Num(_) | Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::Undefined => true,
        Expr::Binary(
            BinOp::UShr | BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            _,
            _,
        ) => true,
        Expr::Binary(
            BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem,
            l,
            r,
        ) => is_guaranteed_non_bigint_expr(l, shadow) || is_guaranteed_non_bigint_expr(r, shadow),
        Expr::Unary(UnOp::Not, _) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, inner) => {
            is_guaranteed_non_bigint_expr(inner, shadow)
        }
        Expr::Cond(_, t, e) => {
            is_guaranteed_non_bigint_expr(t, shadow) && is_guaranteed_non_bigint_expr(e, shadow)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_guaranteed_non_bigint_expr(last, shadow)),
        Expr::Call(callee, args) => {
            (!shadow.has(BuiltinShadowing::NUMBER)
                && matches!(callee.as_ref(), Expr::Ident(id) if id == "Number"))
                || (!shadow.has(BuiltinShadowing::MATH) && is_pure_math_builtin_call(callee, args))
        }
        _ => false,
    }
}

/// True iff `expr` is guaranteed to evaluate to an exact integer Number (`i32`/`u32`/safe int)
/// or `BigInt` (so `BigInt(expr)` can never invoke `valueOf` or throw `RangeError`/`SyntaxError`).
fn is_proven_integer_or_bigint_arg(
    expr: &Expr,
    shadow: BuiltinShadowing,
    strict_i32_vars: &HashSet<String>,
) -> bool {
    match expr {
        Expr::BigInt(_) => true,
        Expr::Num(n) => n.is_finite() && n.fract() == 0.0,
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::BigInt(_) => true,
            Expr::Num(n) => n.is_finite() && n.fract() == 0.0,
            _ => false,
        },
        Expr::Unary(UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Ident(id) => strict_i32_vars.contains(id),
        Expr::Cond(_, t, e) => {
            is_proven_integer_or_bigint_arg(t, shadow, strict_i32_vars)
                && is_proven_integer_or_bigint_arg(e, shadow, strict_i32_vars)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_proven_integer_or_bigint_arg(last, shadow, strict_i32_vars)),
        Expr::Call(callee, args) => {
            (!shadow.has(BuiltinShadowing::BIGINT) && match_bigint_as_n(expr).is_some())
                || (!shadow.has(BuiltinShadowing::NUMBER)
                    && !shadow.has(BuiltinShadowing::BIGINT)
                    && match_number_bigint_as_n(expr).is_some_and(|(_, bits, _)| bits <= 53))
                || (!shadow.has(BuiltinShadowing::MATH)
                    && matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                                && ((prop == "imul"
                                    && matches!(
                                        args.as_slice(),
                                        [ArgOrElem::Value(_), ArgOrElem::Value(_)]
                                    ))
                                    || (prop == "clz32"
                                        && matches!(args.as_slice(), [ArgOrElem::Value(_)])))
                    ))
        }
        _ => false,
    }
}

/// True iff `expr` is guaranteed to evaluate to a JS primitive (`Number`/`BigInt`/`Boolean`),
/// never an object that could trigger user `valueOf`/`Symbol.toPrimitive` callbacks in `Number(expr)`.
fn is_proven_primitive_num_or_bigint(
    expr: &Expr,
    shadow: BuiltinShadowing,
    strict_i32_vars: &HashSet<String>,
) -> bool {
    if is_proven_integer_or_bigint_arg(expr, shadow, strict_i32_vars) {
        return true;
    }
    match expr {
        Expr::Num(_) | Expr::Bool(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::Not, _) => true,
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            _,
            _,
        ) => true,
        Expr::Cond(_, t, e) => {
            is_proven_primitive_num_or_bigint(t, shadow, strict_i32_vars)
                && is_proven_primitive_num_or_bigint(e, shadow, strict_i32_vars)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_proven_primitive_num_or_bigint(last, shadow, strict_i32_vars)),
        Expr::Call(callee, args) => {
            (!shadow.has(BuiltinShadowing::MATH) && is_pure_math_builtin_call(callee, args))
                || (!shadow.has(BuiltinShadowing::BIGINT)
                    && matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt")
                    && matches!(
                        args.as_slice(),
                        [ArgOrElem::Value(arg)]
                            if is_proven_integer_or_bigint_arg(arg, shadow, strict_i32_vars)
                    ))
                || (!shadow.has(BuiltinShadowing::NUMBER)
                    && matches!(callee.as_ref(), Expr::Ident(id) if id == "Number")
                    && matches!(
                        args.as_slice(),
                        [ArgOrElem::Value(arg)]
                            if (!shadow.has(BuiltinShadowing::BIGINT)
                                && match_bigint_as_n(arg).is_some())
                                || is_proven_primitive_num_or_bigint(arg, shadow, strict_i32_vars)
                    ))
        }
        _ => false,
    }
}

fn collect_int32_array_deps(expr: &Expr, deps: &mut Vec<String>) -> bool {
    match expr {
        Expr::New(callee, _) => matches!(callee.as_ref(), Expr::Ident(id) if id == "Int32Array"),
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Member(obj, prop) if prop == "slice" || prop == "subarray" => {
                collect_int32_array_deps(obj, deps)
            }
            _ => false,
        },
        Expr::Ident(id) => {
            deps.push(id.clone());
            true
        }
        Expr::Cond(_, t, e) => {
            collect_int32_array_deps(t, deps) && collect_int32_array_deps(e, deps)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| collect_int32_array_deps(last, deps)),
        _ => false,
    }
}

/// Computes the set of non-parameter, non-entry-live locals in `body` whose EVERY assignment
/// produces an `Int32Array` instance (`new Int32Array(...)`, `.slice()`, `.subarray()`, or copy).
fn collect_int32_array_vars(
    params: &[String],
    body: &[Stmt],
    local_names: &HashSet<String>,
    local_index: &VarIndex,
    disqualified_locals: &HashSet<String>,
    live_at_entry: &LiveBitSet,
    shadow: BuiltinShadowing,
) -> HashSet<String> {
    if shadow.has(BuiltinShadowing::INT32_ARRAY) {
        return HashSet::new();
    }
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    if param_set.contains("Int32Array") {
        return HashSet::new();
    }
    let mut has_write: HashSet<String> = HashSet::new();
    let mut deps_of: HashMap<String, Vec<String>> = HashMap::new();
    let mut bad: HashSet<String> = HashSet::new();
    let scan = visit_local_writes_stmts(body, |name, kind, ctx| {
        if !local_names.contains(name) {
            return;
        }
        if ctx.scope.in_closure() {
            if ctx.scope.targets_outer() {
                bad.insert(name.to_owned());
            }
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                has_write.insert(name.to_owned());
                let mut rhs_deps = Vec::new();
                if collect_int32_array_deps(rhs, &mut rhs_deps) {
                    if !rhs_deps.is_empty() {
                        deps_of.entry(name.to_owned()).or_default().extend(rhs_deps);
                    }
                } else {
                    bad.insert(name.to_owned());
                }
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                bad.insert(name.to_owned());
            }
        }
    });
    if scan.has_raw {
        return HashSet::new();
    }

    let mut arr_vars: HashSet<String> = has_write
        .into_iter()
        .filter(|n| {
            !param_set.contains(n.as_str())
                && !disqualified_locals.contains(n)
                && !bad.contains(n)
                && !local_index.contains_in_slice(live_at_entry.words(), n)
        })
        .collect();

    loop {
        let before = arr_vars.len();
        let snapshot = arr_vars.clone();
        arr_vars.retain(|n| {
            deps_of
                .get(n)
                .is_none_or(|deps| deps.iter().all(|d| snapshot.contains(d)))
        });
        if arr_vars.len() == before {
            break;
        }
    }
    arr_vars
}

/// Extracts the set of local identifiers that must themselves be strictly signed `i32` for `expr`
/// to be strictly signed 32-bit `[-2^31, 2^31 - 1]` (never `-0.0`, `NaN`, `undefined`, `BigInt`,
/// or unsigned `u32 >= 2^31`). Returns `false` if `expr` is not provably signed `i32`.
fn collect_strict_i32_deps(
    expr: &Expr,
    shadow: BuiltinShadowing,
    int32_array_vars: &HashSet<String>,
    deps: &mut Vec<String>,
) -> bool {
    match expr {
        Expr::Num(n) => {
            n.is_finite()
                && n.fract() == 0.0
                && !(*n == 0.0 && n.is_sign_negative())
                && (-2147483648.0..=2147483647.0).contains(n)
        }
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) => {
                let v = -*n;
                v.is_finite()
                    && v.fract() == 0.0
                    && *n != 0.0
                    && (-2147483648.0..=2147483647.0).contains(&v)
            }
            _ => false,
        },
        Expr::Unary(UnOp::BitNot, inner) => {
            if is_guaranteed_non_bigint_expr(inner, shadow) {
                true
            } else {
                collect_strict_i32_deps(inner, shadow, int32_array_vars, deps)
            }
        }
        Expr::Binary(
            BinOp::BitOr | BinOp::BitAnd | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => {
            if is_guaranteed_non_bigint_expr(l, shadow) || is_guaranteed_non_bigint_expr(r, shadow)
            {
                return true;
            }
            let mut l_deps = Vec::new();
            if collect_strict_i32_deps(l, shadow, int32_array_vars, &mut l_deps) {
                deps.extend(l_deps);
                return true;
            }
            let mut r_deps = Vec::new();
            if collect_strict_i32_deps(r, shadow, int32_array_vars, &mut r_deps) {
                deps.extend(r_deps);
                return true;
            }
            false
        }
        Expr::Binary(BinOp::UShr, _, r) => {
            exact_nonneg_u32(r).is_some_and(|shift| (1..=31).contains(&shift))
        }
        Expr::Index(base, _) => {
            matches!(base.as_ref(), Expr::Ident(arr) if int32_array_vars.contains(arr))
        }
        Expr::Call(callee, args) => {
            if !shadow.has(BuiltinShadowing::NUMBER)
                && !shadow.has(BuiltinShadowing::BIGINT)
                && match_number_bigint_as_n(expr).is_some_and(|(signed, bits, _)| {
                    (signed && (1..=32).contains(&bits)) || (!signed && (1..=31).contains(&bits))
                })
            {
                return true;
            }
            if !shadow.has(BuiltinShadowing::MATH) {
                if let Expr::Member(obj, prop) = callee.as_ref() {
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == "Math") {
                        return (prop == "imul"
                            && matches!(
                                args.as_slice(),
                                [ArgOrElem::Value(_), ArgOrElem::Value(_)]
                            ))
                            || (prop == "clz32"
                                && matches!(args.as_slice(), [ArgOrElem::Value(_)]));
                    }
                }
            }
            false
        }
        Expr::Ident(id) => {
            deps.push(id.clone());
            true
        }
        Expr::Cond(_, t, e) => {
            collect_strict_i32_deps(t, shadow, int32_array_vars, deps)
                && collect_strict_i32_deps(e, shadow, int32_array_vars, deps)
        }
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| collect_strict_i32_deps(last, shadow, int32_array_vars, deps)),
        _ => false,
    }
}

/// Computes the set of non-parameter, non-const, non-entry-live locals in `body` whose EVERY
/// assignment produces a strictly signed 32-bit integer in `[-2^31, 2^31 - 1]`, along with the
/// set of proven `Int32Array` locals.
fn collect_strict_signed_i32_vars(
    params: &[String],
    body: &[Stmt],
    local_names: &HashSet<String>,
    local_index: &VarIndex,
    const_locals: &HashSet<String>,
    disqualified_locals: &HashSet<String>,
) -> (HashSet<String>, HashSet<String>) {
    let shadow = BuiltinShadowing::from_locals(local_names);
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    let mut live_at_entry = LiveBitSet::new(local_index.len());
    walk_stmts_live_backward(body, &mut live_at_entry, local_index, false);
    let int32_array_vars = collect_int32_array_vars(
        params,
        body,
        local_names,
        local_index,
        disqualified_locals,
        &live_at_entry,
        shadow,
    );

    let mut has_write: HashSet<String> = HashSet::new();
    let mut deps_of: HashMap<String, Vec<String>> = HashMap::new();
    let mut bad: HashSet<String> = HashSet::new();
    let scan = visit_local_writes_stmts(body, |name, kind, ctx| {
        if !local_names.contains(name) {
            return;
        }
        if ctx.scope.in_closure() {
            if ctx.scope.targets_outer() {
                bad.insert(name.to_owned());
            }
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) => {
                has_write.insert(name.to_owned());
                let mut rhs_deps = Vec::new();
                if collect_strict_i32_deps(rhs, shadow, &int32_array_vars, &mut rhs_deps) {
                    if !rhs_deps.is_empty() {
                        deps_of.entry(name.to_owned()).or_default().extend(rhs_deps);
                    }
                } else {
                    bad.insert(name.to_owned());
                }
            }
            LocalWrite::ConstInit(_)
            | LocalWrite::CompoundAssign
            | LocalWrite::CatchBinding
            | LocalWrite::FunctionDecl => {
                bad.insert(name.to_owned());
            }
        }
    });
    if scan.has_raw {
        return (HashSet::new(), int32_array_vars);
    }

    let mut i32_vars: HashSet<String> = has_write
        .into_iter()
        .filter(|n| {
            !param_set.contains(n.as_str())
                && !const_locals.contains(n)
                && !disqualified_locals.contains(n)
                && !bad.contains(n)
                && !local_index.contains_in_slice(live_at_entry.words(), n)
        })
        .collect();

    loop {
        let before = i32_vars.len();
        let snapshot = i32_vars.clone();
        i32_vars.retain(|n| {
            deps_of
                .get(n)
                .is_none_or(|deps| deps.iter().all(|d| snapshot.contains(d)))
        });
        if i32_vars.len() == before {
            break;
        }
    }
    (i32_vars, int32_array_vars)
}

/// Refines whole-function `strict_i32_vars` for one straight-line `run`: any non-live-in local
/// (dead entering `run`, e.g. a loop counter coalesced with an `i32` temp inside `run`) whose
/// every write inside `run` produces a strictly signed `i32` is also safe for `Int32Array`
/// transport across `run`'s cuts.
fn compute_run_strict_i32_vars(
    run: &[Stmt],
    live_in_run: &[u64],
    ctx: &StraightLineCtx<'_>,
) -> HashSet<String> {
    let shadow = BuiltinShadowing::from_locals(ctx.local_names);
    let mut has_write: HashSet<String> = HashSet::new();
    let mut deps_of: HashMap<String, Vec<String>> = HashMap::new();
    let mut bad: HashSet<String> = HashSet::new();
    let scan = visit_local_writes_stmts(run, |name, kind, wctx| {
        if !ctx.local_names.contains(name) {
            return;
        }
        if wctx.scope.in_closure() {
            if wctx.scope.targets_outer() {
                bad.insert(name.to_owned());
            }
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) => {
                has_write.insert(name.to_owned());
                let mut rhs_deps = Vec::new();
                if collect_strict_i32_deps(rhs, shadow, ctx.int32_array_vars, &mut rhs_deps) {
                    if !rhs_deps.is_empty() {
                        deps_of.entry(name.to_owned()).or_default().extend(rhs_deps);
                    }
                } else {
                    bad.insert(name.to_owned());
                }
            }
            LocalWrite::ConstInit(_)
            | LocalWrite::CompoundAssign
            | LocalWrite::CatchBinding
            | LocalWrite::FunctionDecl => {
                bad.insert(name.to_owned());
            }
        }
    });
    if scan.has_raw {
        return ctx.strict_i32_vars.clone();
    }

    let mut i32_vars: HashSet<String> = ctx.strict_i32_vars.clone();
    for n in has_write {
        if !ctx.local_index.contains_in_slice(live_in_run, &n)
            && !ctx.param_names.contains(&n)
            && !ctx.const_locals.contains(&n)
            && !ctx.disqualified_locals.contains(&n)
            && !bad.contains(&n)
        {
            i32_vars.insert(n);
        }
    }

    loop {
        let before = i32_vars.len();
        let snapshot = i32_vars.clone();
        i32_vars.retain(|n| {
            ctx.strict_i32_vars.contains(n)
                || deps_of
                    .get(n)
                    .is_none_or(|deps| deps.iter().all(|d| snapshot.contains(d)))
        });
        if i32_vars.len() == before {
            break;
        }
    }
    i32_vars
}

/// Minimum estimated compact JS size for a pure constant container literal inside a statement
/// to be excluded from straight-line outlining so link-time `hoist_consts::tables` can hoist and
/// deduplicate it cleanly at module scope.
const STRAIGHT_LINE_CONST_TABLE_BYTES: usize = 1_024;

fn is_pure_const_literal_tree<F: Fn(&str) -> bool>(expr: &Expr, is_local: &F, depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    match expr {
        Expr::Num(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined
        | Expr::BigInt(_) => true,
        Expr::Ident(id) => !is_local(id),
        Expr::Unary(op, inner) => {
            matches!(op, UnOp::Neg | UnOp::Pos | UnOp::Not | UnOp::BitNot)
                && is_pure_const_literal_tree(inner, is_local, depth + 1)
        }
        Expr::Array(elems) => elems.iter().all(|elem| {
            elem.as_value()
                .is_some_and(|e| is_pure_const_literal_tree(e, is_local, depth + 1))
        }),
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| is_pure_const_literal_tree(v, is_local, depth + 1)),
        _ => false,
    }
}

fn expr_contains_large_const_table<F: Fn(&str) -> bool>(expr: &Expr, is_local: &F) -> bool {
    struct Scan<'a, F> {
        is_local: &'a F,
        found: bool,
    }
    impl<F: Fn(&str) -> bool> Visit for Scan<'_, F> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            let is_candidate_container = match expr {
                Expr::Array(elems) => elems.len() >= 8,
                Expr::Object(entries) => {
                    entries.len() >= 16
                        || (entries.len() == 3
                            && entries[0].0 == mires_jsast::ptr::BUF
                            && entries[1].0 == mires_jsast::ptr::OFF
                            && entries[2].0 == mires_jsast::ptr::LEN
                            && matches!(&entries[0].1, Expr::Array(elems) if elems.len() >= 4))
                }
                _ => false,
            };
            if is_candidate_container
                && estimate_expr_bytes_reaches(expr, STRAIGHT_LINE_CONST_TABLE_BYTES)
                && is_pure_const_literal_tree(expr, self.is_local, 0)
            {
                self.found = true;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut scan = Scan {
        is_local,
        found: false,
    };
    scan.visit_expr(expr);
    scan.found
}

/// Returns `true` iff `stmt` is eligible for inclusion in a straight-line outlined run (purely
/// sequential expression/comment/loc statement with no control-flow exits, declarations, raw JS,
/// nested closures, `this`/`arguments`, disqualified locals, or large hoistable constant tables).
fn is_straight_line_stmt<F: Fn(&str) -> bool>(
    stmt: &Stmt,
    disqualified_locals: &HashSet<String>,
    is_local: &F,
) -> bool {
    let Stmt::ExprStmt(expr) = stmt else {
        return matches!(stmt, Stmt::Comment(_) | Stmt::Loc(_));
    };
    if estimate_expr_bytes_reaches(expr, STRAIGHT_LINE_CONST_TABLE_BYTES)
        && expr_contains_large_const_table(expr, is_local)
    {
        return false;
    }
    struct Check<'a> {
        disqualified: &'a HashSet<String>,
        bad: bool,
    }
    impl Visit for Check<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.bad {
                return;
            }
            if let AssignTarget::Ident(id) = target {
                if id == "this" || id == "arguments" || self.disqualified.contains(id) {
                    self.bad = true;
                    return;
                }
            }
            jsast::walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.bad {
                return;
            }
            match expr {
                Expr::Raw(_) | Expr::Arrow(..) => {
                    self.bad = true;
                }
                Expr::Ident(id)
                    if id == "this" || id == "arguments" || self.disqualified.contains(id) =>
                {
                    self.bad = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Check {
        disqualified: disqualified_locals,
        bad: false,
    };
    c.visit_expr(expr);
    !c.bad
}

/// Returns `true` iff any statement in `stmts` can invoke arbitrary user JS functions, construct
/// objects, or throw exceptions. Pure JS primitive builtins (`Math.{imul,clz32,abs,min,max,trunc,
/// floor,ceil,sqrt}`, `BigInt.{asIntN,asUintN}`, `Number(...)`, and `BigInt(...)` on proven
/// primitive/numeric operands when unshadowed) are non-reentrant and allow module-level scratch
/// hoisting.
fn run_may_call_or_throw(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    strict_i32_vars: &HashSet<String>,
) -> bool {
    let shadow = BuiltinShadowing::from_locals(local_names);
    struct CallCheck<'a> {
        shadow: BuiltinShadowing,
        strict_i32_vars: &'a HashSet<String>,
        impure: bool,
    }
    impl Visit for CallCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.impure {
                return;
            }
            if matches!(stmt, Stmt::Throw(_)) {
                self.impure = true;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.impure {
                return;
            }
            match expr {
                Expr::New(callee, args) => {
                    let is_pure_i32_alloc = !self.shadow.has(BuiltinShadowing::INT32_ARRAY)
                        && matches!(callee.as_ref(), Expr::Ident(id) if id == "Int32Array")
                        && matches!(
                            args.as_slice(),
                            [ArgOrElem::Value(len)]
                                if exact_nonneg_u32(len).is_some_and(|n| n <= 65_536)
                        );
                    if !is_pure_i32_alloc {
                        self.impure = true;
                    }
                }
                Expr::Raw(_) => {
                    self.impure = true;
                }
                Expr::Call(callee, args) => {
                    if !self.shadow.has(BuiltinShadowing::MATH)
                        && is_pure_math_builtin_call(callee, args)
                    {
                        for a in args {
                            self.visit_expr(a.expr());
                        }
                        return;
                    }
                    if !self.shadow.has(BuiltinShadowing::BIGINT) {
                        if let Some((_, _, val_arg)) = match_bigint_as_n(expr) {
                            self.visit_expr(val_arg);
                            return;
                        }
                    }
                    if !self.shadow.has(BuiltinShadowing::NUMBER)
                        && matches!(callee.as_ref(), Expr::Ident(id) if id == "Number")
                    {
                        if let [ArgOrElem::Value(arg)] = args.as_slice() {
                            let safe_arg = (!self.shadow.has(BuiltinShadowing::BIGINT)
                                && match_bigint_as_n(arg).is_some())
                                || is_proven_primitive_num_or_bigint(
                                    arg,
                                    self.shadow,
                                    self.strict_i32_vars,
                                );
                            if safe_arg {
                                self.visit_expr(arg);
                                return;
                            }
                        }
                    }
                    if !self.shadow.has(BuiltinShadowing::BIGINT)
                        && matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt")
                    {
                        if let [ArgOrElem::Value(arg)] = args.as_slice() {
                            if is_proven_integer_or_bigint_arg(
                                arg,
                                self.shadow,
                                self.strict_i32_vars,
                            ) {
                                self.visit_expr(arg);
                                return;
                            }
                        }
                    }
                    self.impure = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut cc = CallCheck {
        shadow,
        strict_i32_vars,
        impure: false,
    };
    cc.visit_stmts(stmts);
    cc.impure
}

/// Assigns each local in `local_names` its post-minification identifier length matching
/// `mires_jsast::minify` (parameters positionally, then remaining locals by descending
/// occurrence count; first 52 slots get 1-char names, next 3,300 get 2-char names, rest 3).
fn compute_shortened_local_lengths(
    params: &[String],
    body: &[Stmt],
    local_names: &HashSet<String>,
) -> HashMap<String, usize> {
    let mut mentions: HashMap<String, usize> = HashMap::new();
    for stmt in body {
        if matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None)) {
            continue;
        }
        jsast::visit_idents(stmt, &mut |id| {
            if local_names.contains(id) {
                if let Some(cnt) = mentions.get_mut(id) {
                    *cnt += 1;
                } else {
                    mentions.insert(id.to_owned(), 1);
                }
            }
        });
    }
    let rank_len = |r: usize| -> usize {
        if r < 52 {
            1
        } else if r < 3_352 {
            2
        } else {
            3
        }
    };
    let mut lens: HashMap<String, usize> = HashMap::with_capacity(local_names.len());
    let mut rank = 0usize;
    let mut assigned: HashSet<&str> = HashSet::with_capacity(params.len());
    for p in params {
        if local_names.contains(p) && assigned.insert(p.as_str()) {
            lens.insert(p.clone(), rank_len(rank));
            rank += 1;
        }
    }
    let mut rest: Vec<(&str, usize)> = local_names
        .iter()
        .filter(|n| !assigned.contains(n.as_str()))
        .map(|n| (n.as_str(), mentions.get(n).copied().unwrap_or(0)))
        .collect();
    rest.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    for (name, _) in rest {
        lens.insert(name.to_owned(), rank_len(rank));
        rank += 1;
    }
    lens
}

/// Computes the compact JS byte length of a straight-line statement after local-name shortening
/// (and `$`-mangled module-global minification to ~2-char `$X` identifiers).
fn shortened_compact_stmt_bytes(stmt: &Stmt, short_local_lens: &HashMap<String, usize>) -> usize {
    let raw = jsast::stmt_to_string_styled(stmt, jsast::Style::compact()).len();
    let mut delta: isize = 0;
    jsast::visit_idents(stmt, &mut |id| {
        if let Some(&short_len) = short_local_lens.get(id) {
            delta += short_len as isize - id.len() as isize;
        } else if id.contains('$') && id.len() > 2 {
            delta += 2 - id.len() as isize;
        }
    });
    (raw as isize + delta).max(0) as usize
}

fn scan_decl_safety(body: &[Stmt]) -> Option<(HashSet<String>, HashSet<String>)> {
    let mut top_level_decl_counts: HashMap<String, usize> = HashMap::new();
    let mut const_locals: HashSet<String> = HashSet::new();
    let mut prefix_end = 0usize;
    while prefix_end < body.len() {
        match &body[prefix_end] {
            Stmt::Let(n, _) => {
                *top_level_decl_counts.entry(n.clone()).or_default() += 1;
                prefix_end += 1;
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    *top_level_decl_counts.entry(n.clone()).or_default() += 1;
                }
                prefix_end += 1;
            }
            Stmt::Const(n, _) => {
                *top_level_decl_counts.entry(n.clone()).or_default() += 1;
                const_locals.insert(n.clone());
                prefix_end += 1;
            }
            _ => break,
        }
    }

    let mut safety = FunctionSafetyScan::default();
    safety.visit_stmts(&body[prefix_end..]);
    if safety.has_raw {
        return None;
    }
    let mut disqualified_locals: HashSet<String> = safety.disqualified;
    disqualified_locals.extend(safety.declared);
    for (name, count) in &top_level_decl_counts {
        if *count > 1 {
            disqualified_locals.insert(name.clone());
        }
    }
    Some((const_locals, disqualified_locals))
}

fn block_has_candidate_straight_line_run(
    stmts: &[Stmt],
    disqualified_locals: &HashSet<String>,
    short_local_lens: &HashMap<String, usize>,
) -> bool {
    if !estimate_stmts_bytes_reaches(stmts, STRAIGHT_LINE_TRIGGER_BYTES / 2) {
        return false;
    }
    for stmt in stmts {
        let nested_hit = match stmt {
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                block_has_candidate_straight_line_run(inner, disqualified_locals, short_local_lens)
            }
            Stmt::If(_, tb, eb) => {
                block_has_candidate_straight_line_run(tb, disqualified_locals, short_local_lens)
                    || eb.as_ref().is_some_and(|e| {
                        block_has_candidate_straight_line_run(
                            e,
                            disqualified_locals,
                            short_local_lens,
                        )
                    })
            }
            Stmt::Switch(_, cases) => cases.iter().any(|c| {
                block_has_candidate_straight_line_run(
                    c.body(),
                    disqualified_locals,
                    short_local_lens,
                )
            }),
            Stmt::TryCatch { handler, .. } => block_has_candidate_straight_line_run(
                handler,
                disqualified_locals,
                short_local_lens,
            ),
            Stmt::Labeled(_, inner) => match inner.as_ref() {
                Stmt::Block(b) | Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    block_has_candidate_straight_line_run(b, disqualified_locals, short_local_lens)
                }
                Stmt::If(_, tb, eb) => {
                    block_has_candidate_straight_line_run(tb, disqualified_locals, short_local_lens)
                        || eb.as_ref().is_some_and(|e| {
                            block_has_candidate_straight_line_run(
                                e,
                                disqualified_locals,
                                short_local_lens,
                            )
                        })
                }
                Stmt::Switch(_, cases) => cases.iter().any(|c| {
                    block_has_candidate_straight_line_run(
                        c.body(),
                        disqualified_locals,
                        short_local_lens,
                    )
                }),
                _ => false,
            },
            _ => false,
        };
        if nested_hit {
            return true;
        }
    }

    let is_local = |id: &str| short_local_lens.contains_key(id);
    let mut hi = stmts.len();
    while hi > 0 {
        if !is_straight_line_stmt(&stmts[hi - 1], disqualified_locals, &is_local) {
            hi -= 1;
            continue;
        }
        let mut lo = hi - 1;
        while lo > 0 && is_straight_line_stmt(&stmts[lo - 1], disqualified_locals, &is_local) {
            lo -= 1;
        }
        let exec_stmts = stmts[lo..hi]
            .iter()
            .filter(|s| matches!(s, Stmt::ExprStmt(_)))
            .count();
        if exec_stmts >= 2
            && estimate_stmts_bytes_reaches(&stmts[lo..hi], STRAIGHT_LINE_TRIGGER_BYTES / 2)
        {
            let run_bytes: usize = stmts[lo..hi]
                .iter()
                .map(|s| shortened_compact_stmt_bytes(s, short_local_lens))
                .sum();
            if run_bytes > STRAIGHT_LINE_TRIGGER_BYTES {
                return true;
            }
        }
        hi = lo;
    }
    false
}

struct StraightLineCtx<'a> {
    fn_name: &'a str,
    param_names: &'a HashSet<String>,
    local_names: &'a HashSet<String>,
    local_index: &'a VarIndex,
    const_locals: &'a HashSet<String>,
    disqualified_locals: &'a HashSet<String>,
    strict_i32_vars: &'a HashSet<String>,
    int32_array_vars: &'a HashSet<String>,
    short_local_lens: &'a HashMap<String, usize>,
    scratch_index: &'a VarIndex,
    used_names: &'a mut HashSet<String>,
    hoisted_consts: &'a mut BTreeMap<JsName, Expr>,
    helper_idx: &'a mut usize,
    outlined_any: bool,
}

impl StraightLineCtx<'_> {
    fn alloc_hoisted_name(&mut self, prefix: &str) -> String {
        loop {
            let candidate = format!("{prefix}_{}_{}", self.fn_name, *self.helper_idx);
            *self.helper_idx += 1;
            if !self.hoisted_consts.contains_key(candidate.as_str())
                && !self.used_names.contains(&candidate)
            {
                self.used_names.insert(candidate.clone());
                return candidate;
            }
        }
    }

    fn alloc_local_name(&mut self, base: &str) -> String {
        let mut idx = 0usize;
        loop {
            let candidate = format!("{base}_{idx}");
            idx += 1;
            if !self.used_names.contains(&candidate)
                && !self.hoisted_consts.contains_key(candidate.as_str())
            {
                self.used_names.insert(candidate.clone());
                return candidate;
            }
        }
    }
}

/// Outlines maximal contiguous straight-line statement runs exceeding `24 KB` (measured at
/// post-minification shortened local-name lengths) into `~14 KB` module-level chunk helpers so
/// large unrolled functions stay below V8 TurboFan's bytecode-size optimization limit.
pub(super) fn outline_large_straight_line_runs(
    decl: &mut Stmt,
    fn_name: &str,
    spills: &[JsName],
    hoisted_consts: &mut BTreeMap<JsName, Expr>,
) {
    {
        let Stmt::FunctionDecl { params, body, .. } = decl else {
            return;
        };
        // Zero-allocation pre-filter: skip normal functions immediately.
        if !estimate_stmts_bytes_reaches(body, STRAIGHT_LINE_TRIGGER_BYTES / 2) {
            return;
        }
        // Only pre-coalesce and outline if at least one maximal straight-line run actually
        // exceeds `STRAIGHT_LINE_TRIGGER_BYTES` under post-minification identifier lengths,
        // leaving medium functions (and non-outlined functions' SSA locals) untouched.
        let (local_names, _) = collect_fn_locals(params, body);
        let Some((_, disqualified_locals)) = scan_decl_safety(body) else {
            return;
        };
        let short_local_lens = compute_shortened_local_lengths(params, body, &local_names);
        if !block_has_candidate_straight_line_run(body, &disqualified_locals, &short_local_lens) {
            return;
        }
    }

    // Coalesce disjoint uninitialized locals on the parent BEFORE cutting so live-across-cut
    // state (e.g. `Int32Array` scratch slots) reflects the coalesced register count rather than
    // inflated per-round SSA locals.
    coalesce_disjoint_locals_decl(
        decl,
        CoalescePolicy::Speed {
            is_recursive: false,
        },
    );

    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return;
    };

    // Collect top-level declarations, shadowing, closures, and raw-JS safety on coalesced body.
    let (local_names, uninit_locals) = collect_fn_locals(params, body);
    let Some((const_locals, disqualified_locals)) = scan_decl_safety(body) else {
        return;
    };
    let short_local_lens = compute_shortened_local_lengths(params, body, &local_names);
    let param_names: HashSet<String> = params.iter().cloned().collect();

    let mut used_names: HashSet<String> = param_names.clone();
    used_names.extend(local_names.iter().cloned());
    for stmt in body.iter() {
        jsast::visit_idents(stmt, &mut |id| {
            if !used_names.contains(id) {
                used_names.insert(id.to_owned());
            }
        });
    }
    let scratch_globals: HashSet<String> = used_names
        .iter()
        .filter(|id| !local_names.contains(*id) && is_scratch_global_name(id, spills))
        .cloned()
        .collect();
    let local_index = VarIndex::from_set(&local_names);
    let scratch_index = VarIndex::from_set_with_spills(&scratch_globals, spills);

    let (strict_i32_vars, int32_array_vars) = collect_strict_signed_i32_vars(
        params,
        body,
        &local_names,
        &local_index,
        &const_locals,
        &disqualified_locals,
    );

    let mut helper_idx = hoisted_consts.len();
    let mut ctx = StraightLineCtx {
        fn_name,
        param_names: &param_names,
        local_names: &local_names,
        local_index: &local_index,
        const_locals: &const_locals,
        disqualified_locals: &disqualified_locals,
        strict_i32_vars: &strict_i32_vars,
        int32_array_vars: &int32_array_vars,
        short_local_lens: &short_local_lens,
        scratch_index: &scratch_index,
        used_names: &mut used_names,
        hoisted_consts,
        helper_idx: &mut helper_idx,
        outlined_any: false,
    };

    let empty_live = LiveBitSet::new(local_index.len());
    let empty_scratch = LiveBitSet::new(scratch_index.len());
    outline_straight_line_in_block(body, empty_live.words(), empty_scratch.words(), &mut ctx);

    if ctx.outlined_any && !uninit_locals.is_empty() {
        let mut remaining_mentions: HashSet<String> = HashSet::new();
        for stmt in body.iter() {
            if matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None)) {
                continue;
            }
            jsast::visit_idents(stmt, &mut |id| {
                if !remaining_mentions.contains(id) {
                    remaining_mentions.insert(id.to_owned());
                }
            });
        }
        let dead_uninit: HashSet<String> = uninit_locals
            .into_iter()
            .filter(|n| !remaining_mentions.contains(n))
            .collect();
        if !dead_uninit.is_empty() {
            strip_removed_locals_from_decls(body, &dead_uninit);
        }
    }
}

fn outline_straight_line_in_block(
    stmts: &mut Vec<Stmt>,
    live_after_block: &[u64],
    scratch_after_block: &[u64],
    ctx: &mut StraightLineCtx<'_>,
) {
    if !estimate_stmts_bytes_reaches(stmts, STRAIGHT_LINE_TRIGGER_BYTES / 2) {
        return;
    }

    // Precompute exact backward liveness right after each statement `stmts[i]`.
    let n = stmts.len();
    let mut live_after_stmt = BitMatrix::new(n, ctx.local_index.len());
    let mut scratch_after_stmt = BitMatrix::new(n, ctx.scratch_index.len());
    let mut cur_live = LiveBitSet::from_slice(live_after_block);
    let mut cur_scratch = LiveBitSet::from_slice(scratch_after_block);
    for i in (0..n).rev() {
        live_after_stmt.set_row(i, cur_live.words());
        if !ctx.scratch_index.is_empty() {
            scratch_after_stmt.set_row(i, cur_scratch.words());
        }
        walk_stmt_live_backward(&stmts[i], &mut cur_live, ctx.local_index, false);
        if !ctx.scratch_index.is_empty() {
            walk_stmt_live_backward(&stmts[i], &mut cur_scratch, ctx.scratch_index, true);
        }
    }

    // 1. Recurse into nested control-flow blocks (skipping `TryCatch` bodies to avoid partial
    //    state unwinding hazards in catch handlers).
    for (i, stmt) in stmts.iter_mut().enumerate() {
        let after_l = live_after_stmt.row(i);
        let after_s = scratch_after_stmt.row(i);
        match stmt {
            Stmt::Block(inner) => outline_straight_line_in_block(inner, after_l, after_s, ctx),
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(inner_b) = inner.as_mut() {
                    outline_straight_line_in_block(inner_b, after_l, after_s, ctx);
                } else if let Stmt::While(c, b) = inner.as_mut() {
                    let loop_l = compute_loop_live_in(Some(c), b, after_l, ctx.local_index, false);
                    let loop_s = if ctx.scratch_index.is_empty() {
                        LiveBitSet::new(0)
                    } else {
                        compute_loop_live_in(Some(c), b, after_s, ctx.scratch_index, true)
                    };
                    outline_straight_line_in_block(b, loop_l.words(), loop_s.words(), ctx);
                } else if let Stmt::LoopForever(b) = inner.as_mut() {
                    let loop_l = compute_loop_live_in(None, b, after_l, ctx.local_index, false);
                    let loop_s = if ctx.scratch_index.is_empty() {
                        LiveBitSet::new(0)
                    } else {
                        compute_loop_live_in(None, b, after_s, ctx.scratch_index, true)
                    };
                    outline_straight_line_in_block(b, loop_l.words(), loop_s.words(), ctx);
                } else if let Stmt::If(_, tb, eb) = inner.as_mut() {
                    outline_straight_line_in_block(tb, after_l, after_s, ctx);
                    if let Some(e) = eb {
                        outline_straight_line_in_block(e, after_l, after_s, ctx);
                    }
                } else if let Stmt::Switch(_, cases) = inner.as_mut() {
                    let mut fallthrough_l = LiveBitSet::from_slice(after_l);
                    let mut fallthrough_s = LiveBitSet::from_slice(after_s);
                    for c in cases.iter_mut().rev() {
                        fallthrough_l.union_slice(after_l);
                        fallthrough_s.union_slice(after_s);
                        outline_straight_line_in_block(
                            c.body_mut(),
                            fallthrough_l.words(),
                            fallthrough_s.words(),
                            ctx,
                        );
                        walk_stmts_live_backward(
                            c.body(),
                            &mut fallthrough_l,
                            ctx.local_index,
                            false,
                        );
                        if !ctx.scratch_index.is_empty() {
                            walk_stmts_live_backward(
                                c.body(),
                                &mut fallthrough_s,
                                ctx.scratch_index,
                                true,
                            );
                        }
                    }
                }
            }
            Stmt::If(_, tb, eb) => {
                outline_straight_line_in_block(tb, after_l, after_s, ctx);
                if let Some(e) = eb {
                    outline_straight_line_in_block(e, after_l, after_s, ctx);
                }
            }
            Stmt::While(c, b) => {
                let loop_l = compute_loop_live_in(Some(c), b, after_l, ctx.local_index, false);
                let loop_s = if ctx.scratch_index.is_empty() {
                    LiveBitSet::new(0)
                } else {
                    compute_loop_live_in(Some(c), b, after_s, ctx.scratch_index, true)
                };
                outline_straight_line_in_block(b, loop_l.words(), loop_s.words(), ctx);
            }
            Stmt::LoopForever(b) => {
                let loop_l = compute_loop_live_in(None, b, after_l, ctx.local_index, false);
                let loop_s = if ctx.scratch_index.is_empty() {
                    LiveBitSet::new(0)
                } else {
                    compute_loop_live_in(None, b, after_s, ctx.scratch_index, true)
                };
                outline_straight_line_in_block(b, loop_l.words(), loop_s.words(), ctx);
            }
            Stmt::Switch(_, cases) => {
                let mut fallthrough_l = LiveBitSet::from_slice(after_l);
                let mut fallthrough_s = LiveBitSet::from_slice(after_s);
                for c in cases.iter_mut().rev() {
                    fallthrough_l.union_slice(after_l);
                    fallthrough_s.union_slice(after_s);
                    outline_straight_line_in_block(
                        c.body_mut(),
                        fallthrough_l.words(),
                        fallthrough_s.words(),
                        ctx,
                    );
                    walk_stmts_live_backward(c.body(), &mut fallthrough_l, ctx.local_index, false);
                    if !ctx.scratch_index.is_empty() {
                        walk_stmts_live_backward(
                            c.body(),
                            &mut fallthrough_s,
                            ctx.scratch_index,
                            true,
                        );
                    }
                }
            }
            Stmt::TryCatch { handler, .. } => {
                outline_straight_line_in_block(handler, after_l, after_s, ctx);
            }
            _ => {}
        }
    }

    // 2. Scan maximal contiguous straight-line runs from back to front so splicing preserves
    //    indices and `live_after_stmt` for all earlier runs.
    let mut hi = n;
    while hi > 0 {
        if !is_straight_line_stmt(&stmts[hi - 1], ctx.disqualified_locals, &|id| {
            ctx.local_names.contains(id)
        }) {
            hi -= 1;
            continue;
        }
        let mut lo = hi - 1;
        while lo > 0
            && is_straight_line_stmt(&stmts[lo - 1], ctx.disqualified_locals, &|id| {
                ctx.local_names.contains(id)
            })
        {
            lo -= 1;
        }
        let exec_stmts = stmts[lo..hi]
            .iter()
            .filter(|s| matches!(s, Stmt::ExprStmt(_)))
            .count();
        if exec_stmts >= 2
            && estimate_stmts_bytes_reaches(&stmts[lo..hi], STRAIGHT_LINE_TRIGGER_BYTES / 2)
        {
            let live_out = live_after_stmt.row(hi - 1);
            let scratch_out = scratch_after_stmt.row(hi - 1);
            if let Some(replacement) =
                try_outline_straight_line_run(&stmts[lo..hi], live_out, scratch_out, ctx)
            {
                stmts.splice(lo..hi, replacement);
                ctx.outlined_any = true;
            }
        }
        hi = lo;
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "computes exact cuts, signed-i32 vs JS-value transport, and coalesced chunk helpers in one cohesive pass"
)]
fn try_outline_straight_line_run(
    run: &[Stmt],
    live_out_of_run: &[u64],
    scratch_out_of_run: &[u64],
    ctx: &mut StraightLineCtx<'_>,
) -> Option<Vec<Stmt>> {
    let len = run.len();
    let mut prefix_bytes: Vec<usize> = Vec::with_capacity(len + 1);
    let mut prefix_exec: Vec<usize> = Vec::with_capacity(len + 1);
    prefix_bytes.push(0);
    prefix_exec.push(0);
    let mut run_bytes = 0usize;
    let mut max_stmt_bytes = 0usize;
    let mut exec_count = 0usize;
    for stmt in run {
        let sb = shortened_compact_stmt_bytes(stmt, ctx.short_local_lens);
        run_bytes += sb;
        max_stmt_bytes = max_stmt_bytes.max(sb);
        if matches!(stmt, Stmt::ExprStmt(_)) {
            exec_count += 1;
        }
        prefix_bytes.push(run_bytes);
        prefix_exec.push(exec_count);
    }
    if run_bytes <= STRAIGHT_LINE_TRIGGER_BYTES || exec_count < STRAIGHT_LINE_MIN_CHUNKS {
        return None;
    }
    // Reject runs dominated by one giant statement with only tiny neighbors: splitting off a tiny
    // prefix/suffix neither shrinks the dominant statement nor helps V8 bytecode limits.
    if max_stmt_bytes * 5 >= run_bytes * 4
        && run_bytes.saturating_sub(max_stmt_bytes) < STRAIGHT_LINE_TRIGGER_BYTES / 4
    {
        return None;
    }

    // Exact backward liveness across `run[0..len]`.
    let mut live_before = BitMatrix::new(len + 1, ctx.local_index.len());
    let mut cur_live = LiveBitSet::from_slice(live_out_of_run);
    live_before.set_row(len, cur_live.words());
    let mut scratch_live_before: Vec<bool> = vec![false; len + 1];
    let mut cur_scratch = LiveBitSet::from_slice(scratch_out_of_run);
    scratch_live_before[len] = !cur_scratch.is_empty();
    for t in (0..len).rev() {
        walk_stmt_live_backward(&run[t], &mut cur_live, ctx.local_index, false);
        live_before.set_row(t, cur_live.words());
        if !ctx.scratch_index.is_empty() {
            walk_stmt_live_backward(&run[t], &mut cur_scratch, ctx.scratch_index, true);
            scratch_live_before[t] = !cur_scratch.is_empty();
        }
    }

    let k = run_bytes
        .div_ceil(STRAIGHT_LINE_TARGET_CHUNK_BYTES)
        .clamp(STRAIGHT_LINE_MIN_CHUNKS, STRAIGHT_LINE_MAX_CHUNKS);
    let chunk_span = run_bytes / k;
    let mut cuts: Vec<usize> = Vec::with_capacity(k + 1);
    cuts.push(0);
    for c in 1..k {
        let prev = *cuts.last().expect("has 0");
        if prev + 1 >= len {
            break;
        }
        let target = (run_bytes * c) / k;
        let window_half = (target / 10).min(chunk_span / 3).max(1);
        let win_lo = target.saturating_sub(window_half);
        let win_hi = target.saturating_add(window_half);

        let mut best: Option<(usize, usize, usize)> = None; // (live_count, byte_dist, idx)
        for t in (prev + 1)..len {
            if scratch_live_before[t]
                || prefix_exec[t] == prefix_exec[prev]
                || prefix_exec[len] == prefix_exec[t]
            {
                continue;
            }
            let b = prefix_bytes[t];
            if b < win_lo || b > win_hi {
                continue;
            }
            let score = (
                bit_slice_count_ones(live_before.row(t)),
                b.abs_diff(target),
                t,
            );
            if best.is_none_or(|cur| score < cur) {
                best = Some(score);
            }
        }
        if best.is_none() {
            // Fallback: pick closest scratch-safe boundary within `(prev + 1)..len` whose prefix
            // stays strictly before the next target cut.
            let max_b = (run_bytes * (c + 1)) / k;
            for t in (prev + 1)..len {
                if scratch_live_before[t]
                    || prefix_exec[t] == prefix_exec[prev]
                    || prefix_exec[len] == prefix_exec[t]
                {
                    continue;
                }
                let b = prefix_bytes[t];
                if b >= max_b {
                    break;
                }
                let score = (
                    bit_slice_count_ones(live_before.row(t)),
                    b.abs_diff(target),
                    t,
                );
                if best.is_none_or(|cur| score < cur) {
                    best = Some(score);
                }
            }
        }
        if let Some((_, _, idx)) = best {
            cuts.push(idx);
        }
    }
    cuts.push(len);
    let num_chunks = cuts.len() - 1;
    if num_chunks < STRAIGHT_LINE_MIN_CHUNKS
        || cuts
            .windows(2)
            .any(|w| prefix_exec[w[1]] == prefix_exec[w[0]])
    {
        return None;
    }

    // Compute per-chunk exact `in_c`, `out_c`, `written_c`, and `mentions_c`.
    struct ChunkInfo {
        start: usize,
        end: usize,
        in_vars: BTreeSet<String>,
        out_vars: BTreeSet<String>,
        mentions: BTreeSet<String>,
    }

    let mut chunks: Vec<ChunkInfo> = Vec::with_capacity(num_chunks);
    let mut written_in_run_bits = LiveBitSet::new(ctx.local_index.len());
    for c in 0..num_chunks {
        let start = cuts[c];
        let end = cuts[c + 1];
        let slice = &run[start..end];
        let mut written_bits = LiveBitSet::new(ctx.local_index.len());
        let _ = visit_local_writes_stmts(slice, |name, kind, _| {
            if !matches!(kind, LocalWrite::LetUninit | LocalWrite::CatchBinding) {
                if let Some(idx) = ctx.local_index.get(name) {
                    written_bits.set(idx);
                }
            }
        });
        let mut mention_bits = LiveBitSet::new(ctx.local_index.len());
        for stmt in slice {
            jsast::visit_idents(stmt, &mut |id| {
                if let Some(idx) = ctx.local_index.get(id) {
                    mention_bits.set(idx);
                }
            });
        }
        let end_live = live_before.row(end);
        let mut out_bits = LiveBitSet::new(ctx.local_index.len());
        for idx in written_bits.iter_ones() {
            if bit_slice_contains(end_live, idx) {
                out_bits.set(idx);
            }
        }
        let mut in_bits = out_bits.clone();
        walk_stmts_live_backward(slice, &mut in_bits, ctx.local_index, false);
        written_in_run_bits.union_with(&written_bits);

        let out_vars: BTreeSet<String> = out_bits
            .iter_ones()
            .map(|idx| ctx.local_index.name(idx).to_owned())
            .collect();
        let in_vars: BTreeSet<String> = in_bits
            .iter_ones()
            .map(|idx| ctx.local_index.name(idx).to_owned())
            .collect();
        let mentions: BTreeSet<String> = mention_bits
            .iter_ones()
            .map(|idx| ctx.local_index.name(idx).to_owned())
            .collect();
        chunks.push(ChunkInfo {
            start,
            end,
            in_vars,
            out_vars,
            mentions,
        });
    }

    // Partition live-across-chunk state into bit-exact signed `i32` slots vs generic JS values.
    let run_strict_i32_vars = compute_run_strict_i32_vars(run, live_before.row(0), ctx);
    let can_use_i32_array = !ctx.local_names.contains("Int32Array");
    let mut i32_transport: BTreeSet<String> = BTreeSet::new();
    if can_use_i32_array {
        for ch in &chunks {
            for v in ch.in_vars.iter().chain(&ch.out_vars) {
                if run_strict_i32_vars.contains(v) {
                    i32_transport.insert(v.clone());
                }
            }
        }
    }
    let i32_slot: BTreeMap<String, usize> = i32_transport
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    let needs_val_scratch = chunks.iter().any(|ch| {
        let val_in_cnt = ch
            .in_vars
            .iter()
            .filter(|v| !i32_transport.contains(*v))
            .count();
        let val_out_cnt = ch
            .out_vars
            .iter()
            .filter(|v| !i32_transport.contains(*v))
            .count();
        val_in_cnt > STRAIGHT_LINE_MAX_DIRECT_VAL_PARAMS || val_out_cnt > 1
    });
    let mut val_transport: BTreeSet<String> = BTreeSet::new();
    if needs_val_scratch {
        for ch in &chunks {
            for v in ch.in_vars.iter().chain(&ch.out_vars) {
                if !i32_transport.contains(v) {
                    val_transport.insert(v.clone());
                }
            }
        }
    }
    let val_slot: BTreeMap<String, usize> = val_transport
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    let is_pure_reentrant_safe = !run_may_call_or_throw(run, ctx.local_names, &run_strict_i32_vars);

    // Choose i32 scratch buffer transport: module-level `const` when call-free & throw-free,
    // or function-local `const` passed as a parameter otherwise.
    let (i32_buf_name, i32_is_local_param) = if i32_transport.is_empty() {
        (None, false)
    } else if is_pure_reentrant_safe {
        let hoisted_name = ctx.alloc_hoisted_name("$ol_i32");
        ctx.hoisted_consts.insert(
            JsName::new(hoisted_name.clone()),
            jsast::new(
                jsast::id("Int32Array"),
                vec![jsast::num(i32_transport.len() as f64)],
            ),
        );
        (Some(hoisted_name), false)
    } else {
        (Some(ctx.alloc_local_name("$ol_s")), true)
    };

    let val_buf_name = (!val_transport.is_empty()).then(|| ctx.alloc_local_name("$ol_v"));

    let mut parent_stmts: Vec<Stmt> = Vec::new();
    // 1. Local `Int32Array` allocation (only when run may call/throw) + live-in stores.
    if let Some(ref buf) = i32_buf_name {
        if i32_is_local_param {
            parent_stmts.push(jsast::const_(
                buf.as_str(),
                jsast::new(
                    jsast::id("Int32Array"),
                    vec![jsast::num(i32_transport.len() as f64)],
                ),
            ));
        }
        for (v, &slot) in &i32_slot {
            if ctx.local_index.contains_in_slice(live_before.row(0), v) {
                parent_stmts.push(jsast::assign_stmt(
                    AssignTarget::index(jsast::id(buf), jsast::num(slot as f64)),
                    jsast::id(v),
                ));
            }
        }
    }
    // 2. Local JS-value scratch array (only when some chunk exceeds direct param/return limits).
    if let Some(ref vbuf) = val_buf_name {
        let init_elems: Vec<Expr> = val_transport
            .iter()
            .map(|v| {
                if ctx.local_index.contains_in_slice(live_before.row(0), v) {
                    jsast::id(v)
                } else {
                    Expr::Undefined
                }
            })
            .collect();
        parent_stmts.push(jsast::const_(vbuf.as_str(), jsast::array(init_elems)));
    }

    // 3. Emit each outlined chunk helper and its call in the parent.
    for ch in &chunks {
        let mut param_list: Vec<String> = Vec::new();
        let mut arg_exprs: Vec<Expr> = Vec::new();
        if let Some(ref buf) = i32_buf_name {
            if i32_is_local_param {
                param_list.push(buf.clone());
                arg_exprs.push(jsast::id(buf));
            }
        }
        if let Some(ref vbuf) = val_buf_name {
            param_list.push(vbuf.clone());
            arg_exprs.push(jsast::id(vbuf));
        }
        let mut direct_ret_var: Option<String> = None;
        if val_buf_name.is_none() {
            for v in &ch.in_vars {
                if !i32_transport.contains(v) {
                    param_list.push(v.clone());
                    arg_exprs.push(jsast::id(v));
                }
            }
            for v in &ch.out_vars {
                if !i32_transport.contains(v) {
                    direct_ret_var = Some(v.clone());
                }
            }
        }

        let param_set: HashSet<&str> = param_list.iter().map(String::as_str).collect();
        let mut helper_lets: Vec<(String, Option<Expr>)> = Vec::new();
        let mut declared_in_helper: HashSet<String> = HashSet::new();
        for v in ch.mentions.iter().chain(&ch.in_vars).chain(&ch.out_vars) {
            if !param_set.contains(v.as_str()) && declared_in_helper.insert(v.clone()) {
                helper_lets.push((v.clone(), None));
            }
        }

        let mut helper_body: Vec<Stmt> = Vec::new();
        if !helper_lets.is_empty() {
            helper_body.push(jsast::lets(helper_lets));
        }
        // Prologue: load live-in `i32` / scratch-array vars into helper-local registers.
        if let Some(ref buf) = i32_buf_name {
            for v in &ch.in_vars {
                if let Some(&slot) = i32_slot.get(v) {
                    helper_body.push(jsast::assign_stmt(
                        AssignTarget::ident(v),
                        jsast::index(jsast::id(buf), jsast::num(slot as f64)),
                    ));
                }
            }
        }
        if let Some(ref vbuf) = val_buf_name {
            for v in &ch.in_vars {
                if let Some(&slot) = val_slot.get(v) {
                    helper_body.push(jsast::assign_stmt(
                        AssignTarget::ident(v),
                        jsast::index(jsast::id(vbuf), jsast::num(slot as f64)),
                    ));
                }
            }
        }
        // Body: verbatim straight-line slice.
        helper_body.extend(run[ch.start..ch.end].iter().cloned());
        // Epilogue: store live-out `i32` / scratch-array vars, or return sole direct `val` out.
        if let Some(ref buf) = i32_buf_name {
            for v in &ch.out_vars {
                if let Some(&slot) = i32_slot.get(v) {
                    helper_body.push(jsast::assign_stmt(
                        AssignTarget::index(jsast::id(buf), jsast::num(slot as f64)),
                        jsast::id(v),
                    ));
                }
            }
        }
        if let Some(ref vbuf) = val_buf_name {
            for v in &ch.out_vars {
                if let Some(&slot) = val_slot.get(v) {
                    helper_body.push(jsast::assign_stmt(
                        AssignTarget::index(jsast::id(vbuf), jsast::num(slot as f64)),
                        jsast::id(v),
                    ));
                }
            }
        } else if let Some(ref rv) = direct_ret_var {
            helper_body.push(Stmt::Return(Some(jsast::id(rv))));
        }

        // Compact the generated helper's register frame via same-ValueBucket local coalescing.
        let helper_name = ctx.alloc_hoisted_name("$ol");
        let mut tmp_decl = Stmt::FunctionDecl {
            name: helper_name.clone(),
            params: param_list,
            body: helper_body,
        };
        coalesce_disjoint_locals_decl(
            &mut tmp_decl,
            CoalescePolicy::Speed {
                is_recursive: false,
            },
        );
        let Stmt::FunctionDecl {
            params: final_params,
            body: final_body,
            ..
        } = tmp_decl
        else {
            unreachable!()
        };

        ctx.hoisted_consts.insert(
            JsName::new(helper_name.clone()),
            Expr::Arrow(final_params, ArrowBody::Block(final_body)),
        );

        let call_expr = jsast::call(jsast::id(&helper_name), arg_exprs);
        if let Some(rv) = direct_ret_var {
            parent_stmts.push(jsast::assign_stmt(AssignTarget::ident(rv), call_expr));
        } else {
            parent_stmts.push(Stmt::ExprStmt(call_expr));
        }
    }

    // 4. Restore live-out modified vars back into parent locals after the final chunk.
    if let Some(ref buf) = i32_buf_name {
        for (v, &slot) in &i32_slot {
            if ctx
                .local_index
                .contains_in_slice(written_in_run_bits.words(), v)
                && ctx.local_index.contains_in_slice(live_before.row(len), v)
            {
                parent_stmts.push(jsast::assign_stmt(
                    AssignTarget::ident(v),
                    jsast::index(jsast::id(buf), jsast::num(slot as f64)),
                ));
            }
        }
    }
    if let Some(ref vbuf) = val_buf_name {
        for (v, &slot) in &val_slot {
            if ctx
                .local_index
                .contains_in_slice(written_in_run_bits.words(), v)
                && ctx.local_index.contains_in_slice(live_before.row(len), v)
            {
                parent_stmts.push(jsast::assign_stmt(
                    AssignTarget::ident(v),
                    jsast::index(jsast::id(vbuf), jsast::num(slot as f64)),
                ));
            }
        }
    }

    Some(parent_stmts)
}

/// Minimum statement count and compact JS size for an unconditionally-throwing or cold
/// error-returning `if` branch (or post-early-return cold error tail) to be outlined into a cold
/// helper under `ReleaseSpeed`. Requiring `>= 4` statements avoids outlining compact 1-2 statement
/// `slice_index_fail(...); throw $ur();` calls whose pre-minification debug names inflate byte
/// estimates, while still outlining bulky multi-statement `panic_fmt` and `Err(format!(...))`
/// error-construction paths.
const COLD_PANIC_MIN_STMTS: usize = 4;
const COLD_PANIC_MIN_BYTES: usize = 180;
const COLD_ERR_RET_MIN_BYTES: usize = 200;
const COLD_SHAPE_C_FAST_MAX_STMTS: usize = 2;
const COLD_SHAPE_C_FAST_MAX_BYTES: usize = 80;
const MAX_COLD_OUTLINE_PARAMS: usize = 6;

#[derive(Clone, Copy, Eq, PartialEq)]
enum ColdBranchExit {
    Throw,
    ErrorReturn,
}

#[inline]
fn is_meta_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_))
}

fn count_non_meta_stmts(stmts: &[Stmt]) -> usize {
    let mut total = 0usize;
    for stmt in stmts {
        if is_meta_stmt(stmt) {
            continue;
        }
        total += 1;
        match stmt {
            Stmt::If(_, tb, eb) => {
                total += count_non_meta_stmts(tb);
                if let Some(e) = eb {
                    total += count_non_meta_stmts(e);
                }
            }
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                total += count_non_meta_stmts(inner);
            }
            Stmt::Labeled(_, inner) => {
                total += count_non_meta_stmts(std::slice::from_ref(inner.as_ref()));
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    total += count_non_meta_stmts(c.body());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                total += count_non_meta_stmts(body) + count_non_meta_stmts(handler);
            }
            _ => {}
        }
    }
    total
}

fn non_meta_compact_bytes(stmts: &[Stmt]) -> usize {
    stmts
        .iter()
        .filter(|s| !is_meta_stmt(s))
        .map(|s| jsast::stmt_to_string_styled(s, jsast::Style::compact()).len())
        .sum()
}

fn has_cold_outline_candidate(stmts: &[Stmt]) -> bool {
    if stmts.len() > COLD_PANIC_MIN_STMTS
        && matches!(stmts.last(), Some(Stmt::Return(Some(_))))
        && stmts[..stmts.len() - COLD_PANIC_MIN_STMTS].iter().any(
            |s| matches!(s, Stmt::If(_, tb, None) if matches!(tb.last(), Some(Stmt::Return(_)))),
        )
    {
        return true;
    }
    for stmt in stmts {
        match stmt {
            Stmt::If(_, tb, eb) => {
                if matches!(tb.last(), Some(Stmt::Throw(_) | Stmt::Return(Some(_))))
                    || eb.as_ref().is_some_and(|e| {
                        matches!(e.last(), Some(Stmt::Throw(_) | Stmt::Return(Some(_))))
                    })
                {
                    return true;
                }
                if let Some(e) = eb {
                    let tb_cnt = count_non_meta_stmts(tb);
                    let eb_cnt = count_non_meta_stmts(e);
                    if (tb_cnt <= COLD_SHAPE_C_FAST_MAX_STMTS && eb_cnt >= COLD_PANIC_MIN_STMTS)
                        || (eb_cnt <= COLD_SHAPE_C_FAST_MAX_STMTS && tb_cnt >= COLD_PANIC_MIN_STMTS)
                    {
                        return true;
                    }
                }
                if has_cold_outline_candidate(tb)
                    || eb.as_ref().is_some_and(|e| has_cold_outline_candidate(e))
                {
                    return true;
                }
            }
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                if has_cold_outline_candidate(inner) {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if has_cold_outline_candidate(std::slice::from_ref(inner.as_ref())) {
                    return true;
                }
            }
            Stmt::Switch(_, cases) => {
                if cases.iter().any(|c| has_cold_outline_candidate(c.body())) {
                    return true;
                }
            }
            Stmt::TryCatch { .. } => {}
            _ => {}
        }
    }
    false
}

fn expr_is_outline_safe(expr: &Expr) -> bool {
    struct ExprSafetyCheck {
        ok: bool,
    }
    impl Visit for ExprSafetyCheck {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if !self.ok {
                return;
            }
            if let AssignTarget::Ident(id) = target {
                if id == "arguments" || id == "this" {
                    self.ok = false;
                    return;
                }
            }
            jsast::walk_assign_target(self, target);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Arrow(..) | Expr::Raw(_) => {
                    self.ok = false;
                }
                Expr::Ident(id) if id == "arguments" || id == "this" => {
                    self.ok = false;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut check = ExprSafetyCheck { ok: true };
    check.visit_expr(expr);
    check.ok
}

fn cold_branch_is_outline_safe(stmts: &[Stmt], reject_loops: bool) -> bool {
    struct SafetyCheck {
        ok: bool,
        reject_loops: bool,
    }
    impl Visit for SafetyCheck {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.ok {
                return;
            }
            match stmt {
                Stmt::Return(_)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::TryCatch { .. }
                | Stmt::FunctionDecl { .. }
                | Stmt::Let(_, _)
                | Stmt::Lets(_)
                | Stmt::Const(_, _) => {
                    self.ok = false;
                }
                Stmt::While(_, _) | Stmt::LoopForever(_) if self.reject_loops => {
                    self.ok = false;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.ok {
                return;
            }
            match expr {
                Expr::Arrow(..) | Expr::Raw(_) => {
                    self.ok = false;
                }
                Expr::Ident(id) if id == "arguments" || id == "this" => {
                    self.ok = false;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut check = SafetyCheck {
        ok: true,
        reject_loops,
    };
    check.visit_stmts(stmts);
    check.ok
}

fn expr_is_result_err_ctor(expr: &Expr) -> bool {
    match expr {
        Expr::New(callee, _) => matches!(
            callee.as_ref(),
            Expr::Ident(id) if id == "$er" || id.starts_with("$er$")
        ),
        Expr::Object(props) => props
            .iter()
            .any(|(k, v)| k == "TAG" && matches!(v, Expr::Str(tag) if tag == "Err")),
        _ => false,
    }
}

fn is_fmt_helper_ident(name: &str) -> bool {
    name.starts_with("alloc$fmt$")
        || name.starts_with("core$fmt$")
        || name.contains("$fmt$format")
        || name.contains("$fmt$Arguments$")
}

fn is_fmt_or_error_ident(name: &str) -> bool {
    is_fmt_helper_ident(name)
        || name.contains("$core$fmt$")
        || name.contains("$alloc$fmt$")
        || name.starts_with("core$panicking$")
        || name.starts_with("core$result$unwrap_failed")
        || name.starts_with("core$option$expect_failed")
        || name.starts_with("core$str$slice_error_fail")
}

fn is_sentinel_err_ident(name: &str) -> bool {
    name == "$se" || name.starts_with("$se_")
}

fn expr_is_err_or_sentinel_val(expr: &Expr, err_locals: &BTreeSet<String>) -> bool {
    if expr_is_result_err_ctor(expr) {
        return true;
    }
    match expr {
        Expr::Ident(id) => is_sentinel_err_ident(id) || err_locals.contains(id.as_str()),
        Expr::Cond(_, t, e) => {
            expr_is_err_or_sentinel_val(t, err_locals) && expr_is_err_or_sentinel_val(e, err_locals)
        }
        Expr::Seq(exprs) => exprs
            .last()
            .is_some_and(|e| expr_is_err_or_sentinel_val(e, err_locals)),
        Expr::Assign(_, rhs) => expr_is_err_or_sentinel_val(rhs, err_locals),
        _ => false,
    }
}

#[derive(Clone, Debug, Default)]
struct ColdPathState {
    has_call: bool,
    executed_fmt: bool,
    err_locals: BTreeSet<String>,
}

impl ColdPathState {
    fn meet(&self, other: &Self) -> Self {
        let err_locals = self
            .err_locals
            .intersection(&other.err_locals)
            .cloned()
            .collect();
        Self {
            has_call: self.has_call && other.has_call,
            executed_fmt: self.executed_fmt && other.executed_fmt,
            err_locals,
        }
    }
}

fn meet_cold_states(a: Option<ColdPathState>, b: Option<ColdPathState>) -> Option<ColdPathState> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.meet(&y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Forward all-paths MUST-analysis proving that every non-throwing exit of a loop-free branch
/// either unconditionally ran formatting/error machinery or yields a `Result::Err` / `$se` value
/// alongside at least one function call. Rejects hot `Ok` / compute branches that merely contain
/// nested cold `if (err) { ... }` checks.
struct ColdMustAnalyzer<'a> {
    ret_var: Option<&'a str>,
    exit_label: Option<&'a str>,
    allow_error_idents: bool,
    inner_breaks: BTreeMap<String, Option<ColdPathState>>,
    switch_breaks: Vec<Option<ColdPathState>>,
    saw_valid_cold_exit: bool,
    saw_throw_with_call: bool,
}

impl<'a> ColdMustAnalyzer<'a> {
    fn new(
        ret_var: Option<&'a str>,
        exit_label: Option<&'a str>,
        allow_error_idents: bool,
    ) -> Self {
        Self {
            ret_var,
            exit_label,
            allow_error_idents,
            inner_breaks: BTreeMap::new(),
            switch_breaks: Vec::new(),
            saw_valid_cold_exit: false,
            saw_throw_with_call: false,
        }
    }

    fn is_cold_callee(&self, callee: &Expr) -> bool {
        match callee {
            Expr::Ident(id) => {
                if self.allow_error_idents {
                    is_fmt_or_error_ident(id)
                } else {
                    is_fmt_helper_ident(id)
                }
            }
            Expr::Member(_, prop) => prop.starts_with("fmt_"),
            _ => false,
        }
    }

    fn eval_target_subexprs(&self, target: &AssignTarget, state: &mut ColdPathState) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object, .. } => self.eval_expr(object, state),
            AssignTarget::Index(obj, idx) => {
                self.eval_expr(obj, state);
                self.eval_expr(idx, state);
            }
        }
    }

    fn eval_expr(&self, expr: &Expr, state: &mut ColdPathState) {
        match expr {
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_)
            | Expr::Arrow(..)
            | Expr::Raw(_) => {}
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.eval_expr(obj, state),
            Expr::Index(obj, idx) => {
                self.eval_expr(obj, state);
                self.eval_expr(idx, state);
            }
            Expr::Call(callee, args) => {
                self.eval_expr(callee, state);
                for arg in args {
                    self.eval_expr(arg.expr(), state);
                }
                state.has_call = true;
                if self.is_cold_callee(callee) {
                    state.executed_fmt = true;
                }
            }
            Expr::New(callee, args) => {
                self.eval_expr(callee, state);
                for arg in args {
                    self.eval_expr(arg.expr(), state);
                }
            }
            Expr::Binary(op, lhs, rhs) => {
                self.eval_expr(lhs, state);
                if matches!(op, BinOp::And | BinOp::Or) {
                    let mut rhs_state = state.clone();
                    self.eval_expr(rhs, &mut rhs_state);
                    *state = state.meet(&rhs_state);
                } else {
                    self.eval_expr(rhs, state);
                }
            }
            Expr::Cond(cond, then_e, else_e) => {
                self.eval_expr(cond, state);
                let mut t_state = state.clone();
                self.eval_expr(then_e, &mut t_state);
                let mut e_state = state.clone();
                self.eval_expr(else_e, &mut e_state);
                *state = t_state.meet(&e_state);
            }
            Expr::Assign(target, rhs) => {
                self.eval_target_subexprs(target, state);
                self.eval_expr(rhs, state);
                if let AssignTarget::Ident(lhs) = target {
                    if expr_is_err_or_sentinel_val(rhs, &state.err_locals) {
                        state.err_locals.insert(lhs.clone());
                    } else {
                        state.err_locals.remove(lhs.as_str());
                    }
                }
            }
            Expr::CompoundAssign(op, target, rhs) => {
                self.eval_target_subexprs(target, state);
                if matches!(op, CompoundOp::And | CompoundOp::Or) {
                    let mut rhs_state = state.clone();
                    self.eval_expr(rhs, &mut rhs_state);
                    if let AssignTarget::Ident(lhs) = target {
                        rhs_state.err_locals.remove(lhs.as_str());
                    }
                    *state = state.meet(&rhs_state);
                } else {
                    self.eval_expr(rhs, state);
                    if let AssignTarget::Ident(lhs) = target {
                        state.err_locals.remove(lhs.as_str());
                    }
                }
            }
            Expr::Object(props) => {
                for (_, val) in props {
                    self.eval_expr(val, state);
                }
            }
            Expr::Array(elems) => {
                for el in elems {
                    self.eval_expr(el.expr(), state);
                }
            }
            Expr::Seq(exprs) => {
                for e in exprs {
                    self.eval_expr(e, state);
                }
            }
        }
    }

    fn state_satisfies_shape_c_exit(&self, state: &ColdPathState) -> bool {
        state.has_call
            && (state.executed_fmt || self.ret_var.is_some_and(|rv| state.err_locals.contains(rv)))
    }

    fn eval_stmts(
        &mut self,
        stmts: &[Stmt],
        mut state: ColdPathState,
    ) -> Result<Option<ColdPathState>, ()> {
        for stmt in stmts {
            if is_meta_stmt(stmt) {
                continue;
            }
            match self.eval_stmt(stmt, state)? {
                Some(next) => state = next,
                None => return Ok(None),
            }
        }
        Ok(Some(state))
    }

    fn eval_stmt(
        &mut self,
        stmt: &Stmt,
        mut state: ColdPathState,
    ) -> Result<Option<ColdPathState>, ()> {
        match stmt {
            Stmt::Comment(_) | Stmt::Loc(_) => Ok(Some(state)),
            Stmt::ExprStmt(expr) => {
                self.eval_expr(expr, &mut state);
                Ok(Some(state))
            }
            Stmt::Throw(expr) => {
                self.eval_expr(expr, &mut state);
                if state.has_call {
                    self.saw_throw_with_call = true;
                }
                Ok(None)
            }
            Stmt::Break(Some(lbl)) if self.exit_label == Some(lbl.as_str()) => {
                if !self.state_satisfies_shape_c_exit(&state) {
                    return Err(());
                }
                self.saw_valid_cold_exit = true;
                Ok(None)
            }
            Stmt::Break(Some(lbl)) => {
                let Some(slot) = self.inner_breaks.get_mut(lbl) else {
                    return Err(());
                };
                *slot = meet_cold_states(slot.take(), Some(state));
                Ok(None)
            }
            Stmt::Break(None) => {
                let Some(slot) = self.switch_breaks.last_mut() else {
                    return Err(());
                };
                *slot = meet_cold_states(slot.take(), Some(state));
                Ok(None)
            }
            Stmt::Block(inner) => self.eval_stmts(inner, state),
            Stmt::Labeled(lbl, inner) => {
                self.inner_breaks.insert(lbl.clone(), None);
                let fallthrough = self.eval_stmt(inner, state)?;
                let broken = self.inner_breaks.remove(lbl).flatten();
                Ok(meet_cold_states(fallthrough, broken))
            }
            Stmt::If(cond, tb, eb) => {
                self.eval_expr(cond, &mut state);
                let then_out = self.eval_stmts(tb, state.clone())?;
                let else_out = match eb {
                    Some(eb) => self.eval_stmts(eb, state)?,
                    None => Some(state),
                };
                Ok(meet_cold_states(then_out, else_out))
            }
            Stmt::Switch(disc, cases) => {
                self.eval_expr(disc, &mut state);
                let has_call = state.has_call;
                let executed_fmt = state.executed_fmt;
                // Case test expressions are evaluated lazily; conservatively drop any local
                // potentially written inside a case test from `err_locals`.
                let mut test_state = state;
                for case in cases {
                    for test in case.tests() {
                        let mut scratch = test_state.clone();
                        self.eval_expr(test, &mut scratch);
                        test_state = test_state.meet(&scratch);
                    }
                }
                let entry_state = ColdPathState {
                    has_call,
                    executed_fmt,
                    err_locals: test_state.err_locals,
                };
                self.switch_breaks.push(None);
                let mut fallthrough: Option<ColdPathState> = None;
                let mut has_default = false;
                for case in cases {
                    if case.is_default() {
                        has_default = true;
                    }
                    let case_in = meet_cold_states(Some(entry_state.clone()), fallthrough.take())
                        .expect("entry_state is always Some");
                    match self.eval_stmts(case.body(), case_in) {
                        Ok(out) => fallthrough = out,
                        Err(()) => {
                            self.switch_breaks.pop();
                            return Err(());
                        }
                    }
                }
                let broken = self.switch_breaks.pop().flatten();
                let mut out = meet_cold_states(broken, fallthrough);
                if !has_default {
                    out = meet_cold_states(out, Some(entry_state));
                }
                Ok(out)
            }
            Stmt::Return(_)
            | Stmt::Continue(_)
            | Stmt::While(..)
            | Stmt::LoopForever(_)
            | Stmt::TryCatch { .. }
            | Stmt::FunctionDecl { .. }
            | Stmt::Let(..)
            | Stmt::Lets(_)
            | Stmt::Const(..)
            | Stmt::Import { .. } => Err(()),
        }
    }
}

/// Returns `true` iff every non-throwing exit of a Shape C arm (`break exit_label` or normal
/// fallthrough) unconditionally executed formatting/error machinery or assigns a `Result::Err` /
/// `$se` value to `ret_var` alongside at least one function call (or every path throws after a
/// call). Prevents hot `Ok` / compute branches with nested error checks from being misclassified
/// as `$ol_cold_*`.
fn is_cold_error_or_fmt_arm(stmts: &[Stmt], ret_var: &str, exit_label: Option<&str>) -> bool {
    let mut analyzer = ColdMustAnalyzer::new(Some(ret_var), exit_label, true);
    let Ok(fallthrough) = analyzer.eval_stmts(stmts, ColdPathState::default()) else {
        return false;
    };
    if let Some(end_state) = fallthrough {
        analyzer.state_satisfies_shape_c_exit(&end_state)
    } else {
        analyzer.saw_valid_cold_exit || analyzer.saw_throw_with_call
    }
}

fn is_cold_shape_c_fast_arm(stmts: &[Stmt], ret_var: &str, exit_label: Option<&str>) -> bool {
    let stmt_count = count_non_meta_stmts(stmts);
    if stmt_count == 0
        || stmt_count > COLD_SHAPE_C_FAST_MAX_STMTS
        || non_meta_compact_bytes(stmts) > COLD_SHAPE_C_FAST_MAX_BYTES
    {
        return false;
    }
    let no_err_locals = BTreeSet::new();
    let mut has_value_exit = false;
    for stmt in stmts {
        if is_meta_stmt(stmt) {
            continue;
        }
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
                if lhs == ret_var
                    && expr_is_outline_safe(rhs)
                    && !expr_is_err_or_sentinel_val(rhs, &no_err_locals) =>
            {
                has_value_exit = true;
            }
            Stmt::Return(Some(e))
                if expr_is_outline_safe(e) && !expr_is_err_or_sentinel_val(e, &no_err_locals) =>
            {
                has_value_exit = true;
            }
            Stmt::Break(Some(lbl)) if exit_label == Some(lbl.as_str()) => {}
            _ => return false,
        }
    }
    has_value_exit
}

/// Validates control-flow and lexical safety for a Shape C cold arm: permits internal labeled
/// blocks (`a: { ... break a; }`), internal `switch` breaks, `throw`, and breaks targeting
/// `exit_label` (which are rewritten to `return ret_var`), while rejecting loops, `return`,
/// `continue`, `try/catch`, declarations, closures, `raw`, `this`/`arguments`, or outer breaks.
fn cold_shape_c_arm_is_safe(stmts: &[Stmt], exit_label: Option<&str>) -> bool {
    struct ShapeCSafety<'a> {
        exit_label: Option<&'a str>,
        inner_labels: HashSet<String>,
        switch_depth: usize,
        ok: bool,
    }
    impl ShapeCSafety<'_> {
        fn scan_stmts(&mut self, stmts: &[Stmt]) {
            for s in stmts {
                if !self.ok {
                    return;
                }
                self.scan_stmt(s);
            }
        }
        fn scan_stmt(&mut self, stmt: &Stmt) {
            if !self.ok {
                return;
            }
            match stmt {
                Stmt::Return(_)
                | Stmt::Continue(_)
                | Stmt::While(..)
                | Stmt::LoopForever(_)
                | Stmt::TryCatch { .. }
                | Stmt::FunctionDecl { .. }
                | Stmt::Let(..)
                | Stmt::Lets(_)
                | Stmt::Const(..)
                | Stmt::Import { .. } => {
                    self.ok = false;
                }
                Stmt::Break(None) => {
                    if self.switch_depth == 0 {
                        self.ok = false;
                    }
                }
                Stmt::Break(Some(lbl)) => {
                    if !self.inner_labels.contains(lbl) && self.exit_label != Some(lbl.as_str()) {
                        self.ok = false;
                    }
                }
                Stmt::Labeled(lbl, inner) => {
                    if self.exit_label == Some(lbl.as_str()) || self.inner_labels.contains(lbl) {
                        self.ok = false;
                        return;
                    }
                    self.inner_labels.insert(lbl.clone());
                    self.scan_stmt(inner);
                    self.inner_labels.remove(lbl);
                }
                Stmt::Block(inner) => self.scan_stmts(inner),
                Stmt::If(c, tb, eb) => {
                    if !expr_is_outline_safe(c) {
                        self.ok = false;
                        return;
                    }
                    self.scan_stmts(tb);
                    if let Some(e) = eb {
                        self.scan_stmts(e);
                    }
                }
                Stmt::Switch(disc, cases) => {
                    if !expr_is_outline_safe(disc) {
                        self.ok = false;
                        return;
                    }
                    self.switch_depth += 1;
                    for c in cases {
                        for t in c.tests() {
                            if !expr_is_outline_safe(t) {
                                self.ok = false;
                                return;
                            }
                        }
                        self.scan_stmts(c.body());
                    }
                    self.switch_depth -= 1;
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) => {
                    if !expr_is_outline_safe(e) {
                        self.ok = false;
                    }
                }
                Stmt::Comment(_) | Stmt::Loc(_) => {}
            }
        }
    }
    let mut check = ShapeCSafety {
        exit_label,
        inner_labels: HashSet::new(),
        switch_depth: 0,
        ok: true,
    };
    check.scan_stmts(stmts);
    check.ok
}

fn stmts_read_ident(stmts: &[Stmt], target: &str) -> bool {
    struct ReadScan<'a> {
        target: &'a str,
        read: bool,
    }
    impl Visit for ReadScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.read && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.read || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Ident(id) if id == self.target => {
                    self.read = true;
                }
                Expr::Assign(AssignTarget::Ident(_), rhs) => {
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, AssignTarget::Ident(id), rhs) => {
                    if id == self.target {
                        self.read = true;
                        return;
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = ReadScan {
        target,
        read: false,
    };
    scan.visit_stmts(stmts);
    scan.read
}

/// Forward definite-assignment check for `ret_var` across `stmts` before every `break exit_label`
/// and normal fallthrough. Returns `None` if an exit breaks to `exit_label` while `ret_var` may
/// still be unassigned; `Some((diverges, assigned_at_fallthrough))` otherwise.
fn ret_var_def_assigned_stmts(
    stmts: &[Stmt],
    ret_var: &str,
    exit_label: Option<&str>,
    mut assigned: bool,
) -> Option<(bool, bool)> {
    for stmt in stmts {
        if is_meta_stmt(stmt) {
            continue;
        }
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), _)) if lhs == ret_var => {
                assigned = true;
            }
            Stmt::Throw(_) => return Some((true, true)),
            Stmt::Break(Some(lbl)) if exit_label == Some(lbl.as_str()) => {
                if !assigned {
                    return None;
                }
                return Some((true, true));
            }
            Stmt::Break(_) => return Some((false, assigned)),
            Stmt::Block(inner) => {
                let (div, out_a) =
                    ret_var_def_assigned_stmts(inner, ret_var, exit_label, assigned)?;
                if div {
                    return Some((true, true));
                }
                assigned = out_a;
            }
            Stmt::Labeled(_, inner) => {
                // An internal `break inner_lbl` may skip remaining statements in `inner`, so
                // fallthrough only preserves `assigned` if `assigned` was already true before
                // entering the labeled block.
                let (div, out_a) = ret_var_def_assigned_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    ret_var,
                    exit_label,
                    assigned,
                )?;
                if div {
                    return Some((true, true));
                }
                assigned &= out_a;
            }
            Stmt::If(_, tb, eb) => {
                let (t_div, t_a) = ret_var_def_assigned_stmts(tb, ret_var, exit_label, assigned)?;
                let (e_div, e_a) = if let Some(e) = eb {
                    ret_var_def_assigned_stmts(e, ret_var, exit_label, assigned)?
                } else {
                    (false, assigned)
                };
                if t_div && e_div {
                    return Some((true, true));
                }
                assigned = match (t_div, e_div) {
                    (true, false) => e_a,
                    (false, true) => t_a,
                    _ => t_a && e_a,
                };
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    ret_var_def_assigned_stmts(c.body(), ret_var, exit_label, assigned)?;
                }
            }
            _ => {}
        }
    }
    Some((false, assigned))
}

/// Returns `true` if `ret_var` must be passed as a parameter into the Shape C outlined helper
/// (either read inside `cold_arm` or possibly unassigned on a non-throwing exit).
fn ret_var_is_live_in_cold_arm(stmts: &[Stmt], ret_var: &str, exit_label: Option<&str>) -> bool {
    if stmts_read_ident(stmts, ret_var) {
        return true;
    }
    !matches!(
        ret_var_def_assigned_stmts(stmts, ret_var, exit_label, false),
        Some((true, _) | (false, true))
    )
}

fn rewrite_shape_c_exits(stmts: &mut [Stmt], exit_label: &str, ret_var: &str) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::Break(Some(lbl)) if lbl == exit_label => {
                *stmt = Stmt::Return(Some(jsast::id(ret_var)));
            }
            Stmt::If(_, tb, eb) => {
                rewrite_shape_c_exits(tb, exit_label, ret_var);
                if let Some(e) = eb {
                    rewrite_shape_c_exits(e, exit_label, ret_var);
                }
            }
            Stmt::Block(inner) => rewrite_shape_c_exits(inner, exit_label, ret_var),
            Stmt::Labeled(_, inner) => {
                rewrite_shape_c_exits(std::slice::from_mut(inner.as_mut()), exit_label, ret_var);
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    rewrite_shape_c_exits(c.body_mut(), exit_label, ret_var);
                }
            }
            _ => {}
        }
    }
}

fn stmts_target_label(stmts: &[Stmt], label: &str) -> bool {
    struct LabelFinder<'a> {
        label: &'a str,
        found: bool,
    }
    impl Visit for LabelFinder<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            match stmt {
                Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) if lbl == self.label => {
                    self.found = true;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
    }
    let mut finder = LabelFinder {
        label,
        found: false,
    };
    finder.visit_stmts(stmts);
    finder.found
}

fn try_outline_shape_c_arm(
    cold_arm: &mut Vec<Stmt>,
    ret_var: &str,
    exit_label: Option<&str>,
    ctx: &mut ColdOutlineCx<'_>,
) -> bool {
    if !ctx.local_names.contains(ret_var)
        || ctx.param_set.contains(ret_var)
        || ctx.removed_from_parent.contains(ret_var)
    {
        return false;
    }
    if count_non_meta_stmts(cold_arm) < COLD_PANIC_MIN_STMTS
        || !estimate_stmts_bytes_reaches(cold_arm, COLD_ERR_RET_MIN_BYTES)
        || !cold_shape_c_arm_is_safe(cold_arm, exit_label)
        || !is_cold_error_or_fmt_arm(cold_arm, ret_var, exit_label)
    {
        return false;
    }
    let branch_mentions = tally_ident_mentions(cold_arm);
    if has_live_in_scratch_global(cold_arm, &branch_mentions, ctx.local_names, ctx.spills) {
        return false;
    }
    let mut written: HashSet<String> = HashSet::new();
    let scan_res = visit_local_writes_stmts(cold_arm, |name, _, _| {
        if ctx.local_names.contains(name) {
            written.insert(name.to_owned());
        }
    });
    if scan_res.has_raw {
        return false;
    }

    let mut exclusive_locals: Vec<String> = Vec::new();
    for w in &written {
        if w == ret_var {
            continue;
        }
        if ctx.param_set.contains(w)
            || !ctx.uninit_locals.contains(w)
            || ctx.removed_from_parent.contains(w)
        {
            return false;
        }
        let bm = branch_mentions.get(w).copied().unwrap_or(0);
        let fm = ctx.fn_mentions.get(w).copied().unwrap_or(0);
        if bm == 0 || bm != fm {
            return false;
        }
        exclusive_locals.push(w.clone());
    }
    exclusive_locals.sort();

    let ret_var_live_in = ret_var_is_live_in_cold_arm(cold_arm, ret_var, exit_label);
    let mut read_params: BTreeSet<String> = BTreeSet::new();
    for name in branch_mentions.keys() {
        if ctx.local_names.contains(name) && name != ret_var && !written.contains(name) {
            if ctx.removed_from_parent.contains(name) {
                return false;
            }
            read_params.insert(name.clone());
        }
    }
    if ret_var_live_in {
        read_params.insert(ret_var.to_owned());
    }
    if read_params.len() > MAX_COLD_OUTLINE_PARAMS {
        return false;
    }

    let helper_name = loop {
        let candidate = JsName::new(format!("$ol_cold_{}_{}", ctx.fn_name, *ctx.cold_idx));
        *ctx.cold_idx += 1;
        if !ctx.hoisted_consts.contains_key(&candidate) {
            break candidate;
        }
    };

    let params: Vec<String> = read_params.iter().cloned().collect();
    let args: Vec<Expr> = read_params.iter().map(|n| jsast::id(n.clone())).collect();

    let mut helper_lets: Vec<(String, Option<Expr>)> =
        exclusive_locals.iter().map(|n| (n.clone(), None)).collect();
    if !ret_var_live_in {
        helper_lets.push((ret_var.to_owned(), None));
        helper_lets.sort_by(|a, b| a.0.cmp(&b.0));
    }

    let mut helper_body =
        Vec::with_capacity(cold_arm.len() + usize::from(!helper_lets.is_empty()) + 1);
    if !helper_lets.is_empty() {
        helper_body.push(Stmt::Lets(helper_lets));
    }
    let mut body_stmts = cold_arm.clone();
    if let Some(lbl) = exit_label {
        rewrite_shape_c_exits(&mut body_stmts, lbl, ret_var);
    }
    let ends_in_terminator = body_stmts
        .iter()
        .rev()
        .find(|s| !is_meta_stmt(s))
        .is_some_and(|s| matches!(s, Stmt::Throw(_) | Stmt::Return(_)));
    helper_body.extend(body_stmts);
    if !ends_in_terminator {
        helper_body.push(Stmt::Return(Some(jsast::id(ret_var))));
    }

    ctx.hoisted_consts.insert(
        helper_name.clone(),
        Expr::Arrow(params, ArrowBody::Block(helper_body)),
    );
    for excl in exclusive_locals {
        ctx.removed_from_parent.insert(excl);
    }
    *cold_arm = vec![jsast::assign_stmt(
        AssignTarget::ident(ret_var),
        jsast::call(jsast::id(helper_name.as_str()), args),
    )];
    true
}

fn try_outline_shape_c_if(
    tb: &mut Vec<Stmt>,
    eb: &mut Vec<Stmt>,
    ret_var: &str,
    exit_label: Option<&str>,
    ctx: &mut ColdOutlineCx<'_>,
) -> bool {
    if is_cold_shape_c_fast_arm(tb, ret_var, exit_label)
        && try_outline_shape_c_arm(eb, ret_var, exit_label, ctx)
    {
        return true;
    }
    if is_cold_shape_c_fast_arm(eb, ret_var, exit_label)
        && try_outline_shape_c_arm(tb, ret_var, exit_label, ctx)
    {
        return true;
    }
    false
}

/// Shape C cold outlining: recognizes `if (ok) { ret = fast } else { <bulky cold fmt> }` (or its
/// flipped arms), either directly or as the final statement of a labeled block `b: { ... }`
/// immediately followed by `return ret;`, outlining the cold formatting arm into `$ol_cold_*`.
fn try_outline_shape_c_stmt(stmt: &mut Stmt, ret_var: &str, ctx: &mut ColdOutlineCx<'_>) -> bool {
    match stmt {
        Stmt::If(_, tb, Some(eb)) => try_outline_shape_c_if(tb, eb, ret_var, None, ctx),
        Stmt::Labeled(lbl, inner) => {
            let lbl_name = lbl.clone();
            let Stmt::Block(inner_stmts) = inner.as_mut() else {
                return false;
            };
            let Some(last_idx) = inner_stmts.iter().rposition(|s| !is_meta_stmt(s)) else {
                return false;
            };
            let outlined = match &mut inner_stmts[last_idx] {
                Stmt::If(_, tb, Some(eb)) => {
                    try_outline_shape_c_if(tb, eb, ret_var, Some(&lbl_name), ctx)
                }
                _ => false,
            };
            if outlined {
                let non_meta_count = inner_stmts.iter().filter(|s| !is_meta_stmt(s)).count();
                if non_meta_count == 1 && !stmts_target_label(inner_stmts, &lbl_name) {
                    let only_if = inner_stmts.swap_remove(last_idx);
                    *stmt = only_if;
                }
            }
            outlined
        }
        _ => false,
    }
}

/// Returns `true` iff every non-throwing path through `stmts` (ending in
/// `Stmt::Return(Some(ret_expr))`) executes at least one function call AND either runs a
/// `core::fmt` / `alloc::fmt` formatting helper or returns a `Result::Err` / `$se` value.
fn is_cold_error_return_branch(stmts: &[Stmt]) -> bool {
    let Some((Stmt::Return(Some(ret_expr)), prefix)) = stmts.split_last() else {
        return false;
    };
    let mut analyzer = ColdMustAnalyzer::new(None, None, false);
    let Ok(fallthrough) = analyzer.eval_stmts(prefix, ColdPathState::default()) else {
        return false;
    };
    let Some(mut end_state) = fallthrough else {
        return analyzer.saw_throw_with_call;
    };
    analyzer.eval_expr(ret_expr, &mut end_state);
    end_state.has_call
        && (end_state.executed_fmt || expr_is_err_or_sentinel_val(ret_expr, &end_state.err_locals))
}

struct ColdOutlineCx<'a> {
    fn_name: &'a str,
    spills: &'a [JsName],
    param_set: &'a HashSet<String>,
    local_names: &'a HashSet<String>,
    uninit_locals: &'a HashSet<String>,
    fn_mentions: &'a HashMap<String, usize>,
    cold_idx: &'a mut usize,
    hoisted_consts: &'a mut BTreeMap<JsName, Expr>,
    removed_from_parent: &'a mut HashSet<String>,
}

fn try_outline_cold_slice(
    stmts: &[Stmt],
    exit: ColdBranchExit,
    ctx: &mut ColdOutlineCx<'_>,
) -> Option<(JsName, Vec<Expr>, Vec<String>)> {
    if stmts.len() < COLD_PANIC_MIN_STMTS {
        return None;
    }
    let min_bytes = match exit {
        ColdBranchExit::Throw => COLD_PANIC_MIN_BYTES,
        ColdBranchExit::ErrorReturn => COLD_ERR_RET_MIN_BYTES,
    };
    if !estimate_stmts_bytes_reaches(stmts, min_bytes) {
        return None;
    }
    match exit {
        ColdBranchExit::Throw => {
            if !matches!(stmts.last(), Some(Stmt::Throw(_)))
                || !cold_branch_is_outline_safe(stmts, false)
            {
                return None;
            }
        }
        ColdBranchExit::ErrorReturn => {
            let Some(Stmt::Return(Some(ret_expr))) = stmts.last() else {
                return None;
            };
            if !cold_branch_is_outline_safe(&stmts[..stmts.len() - 1], true)
                || !expr_is_outline_safe(ret_expr)
                || !is_cold_error_return_branch(stmts)
            {
                return None;
            }
        }
    }
    let branch_mentions = tally_ident_mentions(stmts);
    if has_live_in_scratch_global(stmts, &branch_mentions, ctx.local_names, ctx.spills) {
        return None;
    }
    let mut written: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(stmts, |name, _, _| {
        if ctx.local_names.contains(name) {
            written.insert(name.to_owned());
        }
    });
    let mut exclusive_locals: Vec<String> = Vec::new();
    for w in &written {
        if ctx.param_set.contains(w)
            || !ctx.uninit_locals.contains(w)
            || ctx.removed_from_parent.contains(w)
        {
            return None;
        }
        let bm = branch_mentions.get(w).copied().unwrap_or(0);
        let fm = ctx.fn_mentions.get(w).copied().unwrap_or(0);
        if bm == 0 || bm != fm {
            return None;
        }
        exclusive_locals.push(w.clone());
    }
    exclusive_locals.sort();

    let mut read_params: BTreeSet<String> = BTreeSet::new();
    for name in branch_mentions.keys() {
        if ctx.local_names.contains(name) && !written.contains(name) {
            if ctx.removed_from_parent.contains(name) {
                return None;
            }
            read_params.insert(name.clone());
        }
    }
    if read_params.len() > MAX_COLD_OUTLINE_PARAMS {
        return None;
    }

    let helper_name = loop {
        let candidate = JsName::new(format!("$ol_cold_{}_{}", ctx.fn_name, *ctx.cold_idx));
        *ctx.cold_idx += 1;
        if !ctx.hoisted_consts.contains_key(&candidate) {
            break candidate;
        }
    };

    let params: Vec<String> = read_params.iter().cloned().collect();
    let args: Vec<Expr> = read_params.iter().map(|n| jsast::id(n.clone())).collect();
    let mut helper_body =
        Vec::with_capacity(stmts.len() + usize::from(!exclusive_locals.is_empty()));
    if !exclusive_locals.is_empty() {
        let decls = exclusive_locals.iter().map(|n| (n.clone(), None)).collect();
        helper_body.push(Stmt::Lets(decls));
    }
    helper_body.extend_from_slice(stmts);
    let helper_expr = Expr::Arrow(params, ArrowBody::Block(helper_body));
    ctx.hoisted_consts.insert(helper_name.clone(), helper_expr);
    Some((helper_name, args, exclusive_locals))
}

fn try_outline_cold_branch(branch: &mut Vec<Stmt>, ctx: &mut ColdOutlineCx<'_>) {
    let exit = match branch.last() {
        Some(Stmt::Throw(_)) => ColdBranchExit::Throw,
        Some(Stmt::Return(Some(_))) => ColdBranchExit::ErrorReturn,
        _ => return,
    };
    let Some((helper_name, args, exclusive_locals)) = try_outline_cold_slice(branch, exit, ctx)
    else {
        return;
    };
    for excl in exclusive_locals {
        ctx.removed_from_parent.insert(excl);
    }
    let call = jsast::call(jsast::id(helper_name.as_str()), args);
    *branch = vec![match exit {
        ColdBranchExit::Throw => Stmt::Throw(call),
        ColdBranchExit::ErrorReturn => Stmt::Return(Some(call)),
    }];
}

fn try_outline_cold_error_return_tail(stmts: &mut Vec<Stmt>, ctx: &mut ColdOutlineCx<'_>) {
    if stmts.len() < COLD_PANIC_MIN_STMTS + 1
        || !matches!(stmts.last(), Some(Stmt::Return(Some(_))))
    {
        return;
    }
    let max_guard_idx = stmts.len() - COLD_PANIC_MIN_STMTS;
    let Some(guard_idx) = (0..max_guard_idx).rev().find(|&idx| {
        matches!(
            &stmts[idx],
            Stmt::If(_, tb, None) if matches!(tb.last(), Some(Stmt::Return(_)))
        )
    }) else {
        return;
    };
    let tail_start = guard_idx + 1;
    let Some((helper_name, args, exclusive_locals)) =
        try_outline_cold_slice(&stmts[tail_start..], ColdBranchExit::ErrorReturn, ctx)
    else {
        return;
    };
    for excl in exclusive_locals {
        ctx.removed_from_parent.insert(excl);
    }
    stmts.truncate(tail_start);
    stmts.push(Stmt::Return(Some(jsast::call(
        jsast::id(helper_name.as_str()),
        args,
    ))));
}

fn visit_blocks_for_cold_panics(stmts: &mut Vec<Stmt>, ctx: &mut ColdOutlineCx<'_>) {
    try_outline_cold_error_return_tail(stmts, ctx);
    for i in 0..stmts.len() {
        let trailing_ret_var =
            stmts[i + 1..]
                .iter()
                .find(|s| !is_meta_stmt(s))
                .and_then(|s| match s {
                    Stmt::Return(Some(Expr::Ident(rv))) => Some(rv.clone()),
                    _ => None,
                });
        if let Some(ref ret_var) = trailing_ret_var {
            let _ = try_outline_shape_c_stmt(&mut stmts[i], ret_var, ctx);
        }
        match &mut stmts[i] {
            Stmt::If(_, tb, eb) => {
                try_outline_cold_branch(tb, ctx);
                visit_blocks_for_cold_panics(tb, ctx);
                if let Some(else_stmts) = eb {
                    try_outline_cold_branch(else_stmts, ctx);
                    visit_blocks_for_cold_panics(else_stmts, ctx);
                }
            }
            Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
                visit_blocks_for_cold_panics(inner, ctx);
            }
            Stmt::Labeled(_, inner) => {
                visit_stmt_for_cold_panics(inner.as_mut(), ctx);
            }
            Stmt::Switch(_, cases) => {
                for c in cases.iter_mut() {
                    visit_blocks_for_cold_panics(c.body_mut(), ctx);
                }
            }
            Stmt::TryCatch { .. } => {}
            _ => {}
        }
    }
}

fn visit_stmt_for_cold_panics(stmt: &mut Stmt, ctx: &mut ColdOutlineCx<'_>) {
    match stmt {
        Stmt::If(_, tb, eb) => {
            try_outline_cold_branch(tb, ctx);
            visit_blocks_for_cold_panics(tb, ctx);
            if let Some(else_stmts) = eb {
                try_outline_cold_branch(else_stmts, ctx);
                visit_blocks_for_cold_panics(else_stmts, ctx);
            }
        }
        Stmt::Block(inner) | Stmt::While(_, inner) | Stmt::LoopForever(inner) => {
            visit_blocks_for_cold_panics(inner, ctx);
        }
        Stmt::Labeled(_, inner) => visit_stmt_for_cold_panics(inner.as_mut(), ctx),
        Stmt::Switch(_, cases) => {
            for c in cases.iter_mut() {
                visit_blocks_for_cold_panics(c.body_mut(), ctx);
            }
        }
        Stmt::TryCatch { .. } => {}
        _ => {}
    }
}

fn outline_cold_panic_branches(
    decl: &mut Stmt,
    fn_name: &str,
    spills: &[JsName],
    hoisted_consts: &mut BTreeMap<JsName, Expr>,
) {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return;
    };
    if !has_cold_outline_candidate(body) {
        return;
    }
    let (local_names, uninit_locals) = collect_fn_locals(params, body);
    let param_set: HashSet<String> = params.iter().cloned().collect();
    let mut fn_mentions: HashMap<String, usize> = HashMap::new();
    for stmt in body.iter() {
        if matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None)) {
            continue;
        }
        jsast::visit_idents(stmt, &mut |id| {
            *fn_mentions.entry(id.to_owned()).or_insert(0) += 1;
        });
    }
    let mut cold_idx = 0usize;
    let mut removed_from_parent: HashSet<String> = HashSet::new();
    let mut ctx = ColdOutlineCx {
        fn_name,
        spills,
        param_set: &param_set,
        local_names: &local_names,
        uninit_locals: &uninit_locals,
        fn_mentions: &fn_mentions,
        cold_idx: &mut cold_idx,
        hoisted_consts,
        removed_from_parent: &mut removed_from_parent,
    };
    visit_blocks_for_cold_panics(body, &mut ctx);
    if !removed_from_parent.is_empty() {
        strip_removed_locals_from_decls(body, &removed_from_parent);
    }
}

#[cfg(test)]
pub(super) fn strict_signed_i32_vars_for_test(decl: &Stmt) -> HashSet<String> {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return HashSet::new();
    };
    let (local_names, _) = collect_fn_locals(params, body);
    let Some((const_locals, disqualified_locals)) = scan_decl_safety(body) else {
        return HashSet::new();
    };
    let local_index = VarIndex::from_set(&local_names);
    collect_strict_signed_i32_vars(
        params,
        body,
        &local_names,
        &local_index,
        &const_locals,
        &disqualified_locals,
    )
    .0
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jsast::jsast::BinOp;

    fn mk_try_arm(excl_count: usize, start_idx: usize) -> Vec<Stmt> {
        let mut try_body: Vec<Stmt> = (0..excl_count)
            .map(|i| {
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(format!("v{}", start_idx + i)),
                    jsast::binary(BinOp::Add, jsast::id("x"), jsast::num(i as f64)),
                )
            })
            .collect();
        let sum = (0..excl_count).fold(jsast::num(0.0), |acc, i| {
            jsast::binary(BinOp::Add, acc, jsast::id(format!("v{}", start_idx + i)))
        });
        try_body.push(jsast::assign_stmt(jsast::AssignTarget::ident("ret"), sum));
        vec![
            Stmt::TryCatch {
                body: try_body,
                binding: "err".to_owned(),
                handler: vec![Stmt::Throw(jsast::id("err"))],
            },
            Stmt::Break(None),
        ]
    }

    fn mk_switch_fn(wrap_in_loop: bool, case0_excl: usize, case1_excl: usize) -> Stmt {
        let mut decls: Vec<(String, Option<Expr>)> =
            (0..90).map(|i| (format!("v{i}"), None)).collect();
        decls.push(("ret".to_owned(), None));
        let mut cases = vec![
            jsast::SwitchCase::single(jsast::num(0.0), mk_try_arm(case0_excl, 0)),
            jsast::SwitchCase::single(jsast::num(1.0), mk_try_arm(case1_excl, 30)),
        ];
        for c in 2..6 {
            cases.push(jsast::SwitchCase::single(
                jsast::num(c as f64),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("ret"), jsast::num(c as f64)),
                    Stmt::Break(None),
                ],
            ));
        }
        let sw = Stmt::Switch(jsast::id("tag"), cases);
        let core = if wrap_in_loop {
            Stmt::While(jsast::id("cond"), vec![sw])
        } else {
            sw
        };
        Stmt::FunctionDecl {
            name: "dispatch".to_owned(),
            params: vec!["tag".to_owned(), "x".to_owned(), "cond".to_owned()],
            body: vec![
                jsast::lets(decls),
                core,
                Stmt::Return(Some(jsast::id("ret"))),
            ],
        }
    }

    #[test]
    fn loop_nested_switch_skips_light_try_arms_but_outlines_heavy_arms() {
        // Case 0 has only 6 exclusive locals (light hot loop arm with try/catch) -> stay inline.
        // Case 1 has 14 exclusive locals + try/catch (genuinely heavy arm) -> outline.
        let mut decl = mk_switch_fn(true, 6, 14);
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut decl, "dispatch", &mut hoisted);
        assert_eq!(
            hoisted.len(),
            1,
            "expected only the 14-local heavy loop arm to be outlined"
        );
        let js = jsast::stmt_to_string(&decl);
        assert!(
            js.contains("v5"),
            "light 6-local arm must stay inline:\n{js}"
        );
        assert!(
            !js.contains("v43") && js.contains("$ol_dispatch_0("),
            "heavy 14-local arm must be outlined:\n{js}"
        );
    }

    #[test]
    fn top_level_switch_skips_zero_local_try_arm_and_outlines_nontrivial_try_arm() {
        // Case 0 has 0 exclusive locals + try/catch -> skip (no frame benefit).
        // Case 1 has 4 exclusive locals + try/catch (non-loop 6-case dispatcher) -> outline.
        let mut decl = mk_switch_fn(false, 0, 4);
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut decl, "dispatch", &mut hoisted);
        assert_eq!(
            hoisted.len(),
            1,
            "expected only the 4-local try/catch arm to be outlined"
        );
        let js = jsast::stmt_to_string(&decl);
        assert!(
            !js.contains("v33") && js.contains("$ol_dispatch_0("),
            "4-local non-loop try/catch arm must be outlined:\n{js}"
        );
    }

    fn verify_outlined(decl: &Stmt, hoisted: &BTreeMap<JsName, Expr>) {
        use super::super::super::verify_ast::{verify_decl, VerifyConfig};
        let known_globals: BTreeSet<&str> = hoisted.keys().map(JsName::as_str).collect();
        let cfg = VerifyConfig {
            known_globals,
            ..Default::default()
        };
        verify_decl(decl, &cfg).expect("outlined parent must satisfy verify_ast");
        for (name, expr) in hoisted {
            let const_stmt = jsast::const_(name.as_str(), expr.clone());
            verify_decl(&const_stmt, &cfg).expect("outlined helper must satisfy verify_ast");
        }
    }

    fn mk_straight_line_fn(rounds: usize, include_ext_call: bool, many_obj_live: bool) -> Stmt {
        let mut decls: Vec<(String, Option<Expr>)> = vec![
            ("s0".to_owned(), None),
            ("s1".to_owned(), None),
            ("s2".to_owned(), None),
            ("s3".to_owned(), None),
            ("u_val".to_owned(), None),
        ];
        if many_obj_live {
            for k in 0..10 {
                decls.push((format!("o{k}"), None));
            }
        }
        let mut body: Vec<Stmt> = vec![
            jsast::lets(decls),
            jsast::assign_stmt(
                AssignTarget::ident("s0"),
                jsast::binary(BinOp::BitOr, jsast::id("seed"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s1"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::id("s0"),
                    jsast::num(0x1234_5678 as f64),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s2"),
                jsast::binary(BinOp::Shl, jsast::id("s1"), jsast::num(3.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s3"),
                jsast::imul(jsast::id("s2"), jsast::num(17.0)),
            ),
            // Strictly unsigned u32 (must NOT be classified as signed i32!).
            jsast::assign_stmt(
                AssignTarget::ident("u_val"),
                jsast::binary(BinOp::UShr, jsast::id("seed"), jsast::num(0.0)),
            ),
        ];
        if many_obj_live {
            for k in 0..10 {
                body.push(jsast::assign_stmt(
                    AssignTarget::ident(format!("o{k}")),
                    jsast::index(jsast::id("buf"), jsast::num(k as f64)),
                ));
            }
        }
        for r in 0..rounds {
            let idx = (r & 15) as f64;
            let mix = jsast::binary(
                BinOp::BitOr,
                jsast::binary(
                    BinOp::Add,
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(BinOp::BitXor, jsast::id("s0"), jsast::id("s1")),
                        jsast::imul(jsast::id("s2"), jsast::num((r as f64) + 3.0)),
                    ),
                    jsast::index(jsast::id("buf"), jsast::num(idx)),
                ),
                jsast::num(0.0),
            );
            body.push(jsast::assign_stmt(AssignTarget::ident("s0"), mix));
            body.push(jsast::assign_stmt(
                AssignTarget::ident("s1"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::binary(BinOp::Shl, jsast::id("s0"), jsast::num(5.0)),
                    jsast::binary(BinOp::UShr, jsast::id("s3"), jsast::num(7.0)),
                ),
            ));
            body.push(jsast::assign_stmt(
                AssignTarget::ident("s2"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Add, jsast::id("s1"), jsast::id("s3")),
                    jsast::num(0.0),
                ),
            ));
            body.push(jsast::assign_stmt(
                AssignTarget::ident("s3"),
                jsast::binary(BinOp::BitXor, jsast::id("s2"), jsast::id("s0")),
            ));
            if r == rounds - 1 {
                body.push(jsast::assign_stmt(
                    AssignTarget::ident("u_val"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("u_val"), jsast::id("s3")),
                        jsast::num(0.0),
                    ),
                ));
            }
            if include_ext_call && r == rounds / 2 {
                body.push(Stmt::ExprStmt(jsast::call(
                    jsast::id("ext_hook"),
                    vec![jsast::id("s0")],
                )));
            }
        }
        // Final consumer reads signed i32s, unsigned `u_val`, `buf`, and optional `o0..o9`.
        let mut ret_elems = vec![
            jsast::id("s0"),
            jsast::id("s1"),
            jsast::id("s2"),
            jsast::id("s3"),
            jsast::id("u_val"),
            jsast::index(jsast::id("buf"), jsast::num(0.0)),
        ];
        if many_obj_live {
            for k in 0..10 {
                ret_elems.push(jsast::id(format!("o{k}")));
            }
        }
        body.push(Stmt::Return(Some(jsast::array(ret_elems))));
        Stmt::FunctionDecl {
            name: "unrolled_kernel".to_owned(),
            params: vec!["seed".to_owned(), "buf".to_owned()],
            body,
        }
    }

    #[test]
    fn straight_line_outliner_splits_large_pure_run_with_module_i32_scratch_and_skips_small() {
        // 1. Small (< 24 KB) function must stay untouched.
        let mut small = mk_straight_line_fn(20, false, false);
        let mut hoisted_small = BTreeMap::new();
        outline_large_switch_arms(&mut small, "unrolled_kernel", &mut hoisted_small);
        assert!(
            hoisted_small.is_empty(),
            "functions under 24 KB must NOT be outlined"
        );

        // 2. Large (> 25 KB) pure straight-line function outlines into >= 2 chunks using a
        //    module-level `Int32Array` for strictly signed `i32` vars and direct params for
        //    non-i32 (`out_obj`), while keeping `u_val` (>>> 0) out of `Int32Array`.
        let mut large = mk_straight_line_fn(450, false, false);
        let orig_bytes = jsast::stmt_to_string_styled(&large, jsast::Style::compact()).len();
        assert!(
            orig_bytes > STRAIGHT_LINE_TRIGGER_BYTES,
            "fixture must exceed 24 KB (got {orig_bytes} B)"
        );
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut large, "unrolled_kernel", &mut hoisted);

        let i32_globals: Vec<_> = hoisted
            .iter()
            .filter(|(k, _)| k.as_str().starts_with("$ol_i32_"))
            .collect();
        let fn_helpers: Vec<_> = hoisted
            .iter()
            .filter(|(k, _)| k.as_str().starts_with("$ol_unrolled_kernel_"))
            .collect();
        assert_eq!(
            i32_globals.len(),
            1,
            "pure call-free run must hoist exactly 1 module-level Int32Array scratch"
        );
        assert!(
            fn_helpers.len() >= 2,
            "expected >= 2 outlined chunks (got {})",
            fn_helpers.len()
        );
        let parent_js = jsast::stmt_to_string(&large);
        assert!(
            parent_js.len() < orig_bytes / 2,
            "parent function must shrink substantially (orig {orig_bytes} B -> {} B)",
            parent_js.len()
        );
        // `u_val` (assigned via `>>> 0`) must NEVER be transported through `$ol_i32_*`!
        let i32_buf_name = i32_globals[0].0.as_str();
        assert!(
            !parent_js.contains(&format!("{i32_buf_name}["))
                || (!parent_js.contains("] = u_val;")
                    && !parent_js.contains(&format!("u_val = {i32_buf_name}["))),
            "u_val must never be written into or read from Int32Array in parent:\n{parent_js}"
        );
        for (_, helper_expr) in &fn_helpers {
            let hjs = jsast::expr_to_string(helper_expr);
            assert!(
                !hjs.lines()
                    .any(|line| line.contains(i32_buf_name) && line.contains("u_val")),
                "unsigned u32 `u_val` must NEVER round-trip through Int32Array:\n{hjs}"
            );
        }
        assert!(
            parent_js.contains("u_val = $ol_unrolled_kernel_"),
            "unsigned u32 `u_val` should be transported via direct return:\n{parent_js}"
        );
        assert!(
            !parent_js.contains("new Int32Array") && !parent_js.contains("$ol_v_"),
            "pure call-free run with <= 1 live-out non-i32 var must have zero per-call alloc:\n{parent_js}"
        );
        verify_outlined(&large, &hoisted);
    }

    #[test]
    fn straight_line_outliner_uses_local_state_for_reentrant_or_many_val_runs() {
        // 1. Run containing an external call (`ext_hook`) MUST allocate function-local
        //    `const $ol_s_0 = new Int32Array(...)` instead of a module global!
        let mut reentrant = mk_straight_line_fn(450, true, false);
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut reentrant, "reentrant_kernel", &mut hoisted);
        assert!(
            !hoisted.keys().any(|k| k.as_str().starts_with("$ol_i32_")),
            "re-entrant/calling run must NOT use module-level Int32Array scratch"
        );
        let parent_js = jsast::stmt_to_string(&reentrant);
        assert!(
            parent_js.contains("const $ol_s_0 = new Int32Array("),
            "re-entrant run must allocate function-local Int32Array:\n{parent_js}"
        );
        verify_outlined(&reentrant, &hoisted);

        // 2. Run with > 8 non-i32 live values across cuts allocates function-local JS array
        //    `const $ol_v_0 = [...]` (no module-level GC root retention!).
        let mut many_vals = mk_straight_line_fn(450, false, true);
        // Touch `o0..o9` inside the final round so they are live-in to the last chunk.
        if let Stmt::FunctionDecl { body, .. } = &mut many_vals {
            let ret_stmt = body.pop().unwrap();
            let sum_objs = (0..10).fold(jsast::num(0.0), |acc, k| {
                jsast::binary(BinOp::Add, acc, jsast::id(format!("o{k}")))
            });
            body.push(jsast::assign_stmt(
                AssignTarget::ident("s0"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Add, jsast::id("s0"), sum_objs),
                    jsast::num(0.0),
                ),
            ));
            body.push(ret_stmt);
        }
        let mut hoisted_many = BTreeMap::new();
        outline_large_switch_arms(&mut many_vals, "many_val_kernel", &mut hoisted_many);
        let many_js = jsast::stmt_to_string(&many_vals);
        assert!(
            many_js.contains("const $ol_v_0 = ["),
            "run with > 8 non-i32 live-across-cut values must use function-local scratch array:\n{many_js}"
        );
        verify_outlined(&many_vals, &hoisted_many);
    }

    #[test]
    fn straight_line_outliner_skips_large_const_tables_and_never_emits_empty_chunks() {
        // Mirrors `pulldown_cmark::entities::get_entity`: a huge pure constant lookup table
        // surrounded by a couple tiny statements and `Stmt::Loc` must NOT be outlined into empty
        // `() => {}` helpers or arrow-wrapped tables that hide it from `hoist_consts::tables`.
        let entries: Vec<Expr> = (0..1_200)
            .map(|i| {
                jsast::array(vec![
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id("$tbl_bytes")),
                        ("$o".to_owned(), jsast::num((i * 4) as f64)),
                        ("$l".to_owned(), jsast::num(4.0)),
                    ]),
                    jsast::string("entity"),
                ])
            })
            .collect();
        let mut decl = Stmt::FunctionDecl {
            name: "get_entity".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![("b".to_owned(), None), ("e".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::member(jsast::id("a"), "_0"),
                ),
                jsast::loc("entities.rs", 1, 1),
                jsast::assign_stmt(AssignTarget::ident("e"), jsast::array(entries)),
                Stmt::Return(Some(jsast::array(vec![jsast::id("b"), jsast::id("e")]))),
            ],
        };
        let orig_bytes = jsast::stmt_to_string_styled(&decl, jsast::Style::compact()).len();
        assert!(
            orig_bytes > STRAIGHT_LINE_TRIGGER_BYTES,
            "fixture must exceed 24 KB (got {orig_bytes} B)"
        );
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut decl, "get_entity", &mut hoisted);
        assert!(
            hoisted.is_empty(),
            "large pure constant table run must not be outlined (got {} helpers)",
            hoisted.len()
        );
    }

    #[test]
    fn try_wrapped_switch_and_loop_carried_uninit_local_are_not_unsoundly_outlined() {
        // 1. Switch inside `try { ... } catch (err) { return ret; }` where case 1 mutates parent
        //    local `ret`: outlining would lose `ret` write-backs if a later statement throws!
        let mut decls: Vec<(String, Option<Expr>)> =
            (0..90).map(|i| (format!("v{i}"), None)).collect();
        decls.push(("ret".to_owned(), Some(jsast::num(0.0))));
        let mut try_cases = vec![jsast::SwitchCase::single(
            jsast::num(1.0),
            mk_try_arm(14, 30),
        )];
        for c in 2..7 {
            try_cases.push(jsast::SwitchCase::single(
                jsast::num(c as f64),
                vec![
                    jsast::assign_stmt(AssignTarget::ident("ret"), jsast::num(c as f64)),
                    Stmt::Break(None),
                ],
            ));
        }
        let mut try_wrapped = Stmt::FunctionDecl {
            name: "try_dispatch".to_owned(),
            params: vec!["tag".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(decls.clone()),
                Stmt::TryCatch {
                    body: vec![Stmt::Switch(jsast::id("tag"), try_cases)],
                    binding: "err".to_owned(),
                    handler: vec![Stmt::Return(Some(jsast::id("ret")))],
                },
                Stmt::Return(Some(jsast::id("ret"))),
            ],
        };
        let mut hoisted_try = BTreeMap::new();
        outline_large_switch_arms(&mut try_wrapped, "try_dispatch", &mut hoisted_try);
        assert!(
            hoisted_try.is_empty(),
            "switch arm mutating parent locals inside try must not be outlined (got {} helpers)",
            hoisted_try.len()
        );

        // 2. Loop-nested switch where `v30` is an `uninit_local` read before write across iterations
        //    (`if (x) { v30 = 42; } else { ret = v30; }`): `v30` is live-in and must NOT be
        //    moved into helper-local `exclusive_locals`!
        let mut arm_stmts = vec![Stmt::If(
            jsast::id("x"),
            vec![jsast::assign_stmt(
                AssignTarget::ident("v30"),
                jsast::num(42.0),
            )],
            Some(vec![jsast::assign_stmt(
                AssignTarget::ident("ret"),
                jsast::id("v30"),
            )]),
        )];
        arm_stmts.extend(mk_try_arm(14, 31));
        let mut loop_cases = vec![jsast::SwitchCase::single(jsast::num(1.0), arm_stmts)];
        for c in 2..7 {
            loop_cases.push(jsast::SwitchCase::single(
                jsast::num(c as f64),
                vec![
                    jsast::assign_stmt(AssignTarget::ident("ret"), jsast::num(c as f64)),
                    Stmt::Break(None),
                ],
            ));
        }
        let mut loop_fn = Stmt::FunctionDecl {
            name: "loop_carried".to_owned(),
            params: vec!["tag".to_owned(), "x".to_owned(), "cond".to_owned()],
            body: vec![
                jsast::lets(decls),
                Stmt::While(
                    jsast::id("cond"),
                    vec![Stmt::Switch(jsast::id("tag"), loop_cases)],
                ),
                Stmt::Return(Some(jsast::id("ret"))),
            ],
        };
        let mut hoisted_loop = BTreeMap::new();
        outline_large_switch_arms(&mut loop_fn, "loop_carried", &mut hoisted_loop);
        let parent_js = jsast::stmt_to_string(&loop_fn);
        assert!(
            parent_js.contains("v30"),
            "loop-carried uninit local v30 must stay in parent scope:\n{parent_js}"
        );
        for helper_expr in hoisted_loop.values() {
            let hjs = jsast::expr_to_string(helper_expr);
            assert!(
                !hjs.contains("let v30") && !hjs.contains(", v30"),
                "loop-carried uninit local v30 must never be localized in helper:\n{hjs}"
            );
        }
        verify_outlined(&loop_fn, &hoisted_loop);
    }

    #[test]
    fn outlines_cold_panic_branches_and_skips_try_or_non_exclusive_writes() {
        // 1. Bulky multi-statement cold panic branch (`>= 4` stmts, `>= 400` bytes) with exclusive
        //    temp `tmp` and read-only param `x` outlines cleanly.
        let cold_branch = vec![
            jsast::assign_stmt(
                AssignTarget::ident("tmp"),
                jsast::object(vec![
                    ("template".to_owned(), jsast::id("$hc_template_long_name_0")),
                    ("arg_a".to_owned(), jsast::id("x")),
                    (
                        "arg_b".to_owned(),
                        Expr::Str("index out of bounds: formatting payload".to_owned()),
                    ),
                    ("arg_c".to_owned(), jsast::id("$hc_location_long_name_1")),
                ]),
            ),
            jsast::expr_stmt(jsast::call(
                jsast::id("core$fmt$Arguments$new_v1_formatted"),
                vec![
                    jsast::id("tmp"),
                    jsast::id("$hc_pieces_table_long_name_2"),
                    jsast::id("$hc_args_table_long_name_3"),
                ],
            )),
            jsast::expr_stmt(jsast::call(
                jsast::id("core$panicking$panic_fmt"),
                vec![jsast::id("tmp"), jsast::id("$hc_location_long_name_1")],
            )),
            Stmt::Throw(jsast::call(jsast::id("$ur_1"), Vec::new())),
        ];
        let mut decl = Stmt::FunctionDecl {
            name: "hot_fn".to_owned(),
            params: vec!["x".to_owned()],
            body: vec![
                jsast::lets(vec![("tmp".to_owned(), None)]),
                Stmt::If(
                    jsast::binary(BinOp::Le, jsast::id("x"), jsast::num(0.0)),
                    cold_branch.clone(),
                    None,
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Sub,
                    jsast::id("x"),
                    jsast::num(1.0),
                ))),
            ],
        };
        let mut hoisted = BTreeMap::new();
        outline_large_switch_arms(&mut decl, "hot_fn", &mut hoisted);
        assert_eq!(hoisted.len(), 1, "bulky cold throw branch should outline");
        let parent_js = jsast::stmt_to_string(&decl);
        assert!(
            parent_js.contains("throw $ol_cold_hot_fn_0(x)"),
            "parent should call cold helper: {parent_js}"
        );
        assert!(
            !parent_js.contains("let tmp"),
            "exclusive cold temp should move out of parent frame: {parent_js}"
        );
        verify_outlined(&decl, &hoisted);

        // 2. Identical cold branch inside `try/catch` must NOT outline.
        let mut try_decl = Stmt::FunctionDecl {
            name: "try_fn".to_owned(),
            params: vec!["x".to_owned()],
            body: vec![
                jsast::lets(vec![("tmp".to_owned(), None)]),
                Stmt::TryCatch {
                    body: vec![Stmt::If(
                        jsast::binary(BinOp::Le, jsast::id("x"), jsast::num(0.0)),
                        cold_branch,
                        None,
                    )],
                    binding: "e".to_owned(),
                    handler: vec![Stmt::Return(Some(jsast::num(0.0)))],
                },
                Stmt::Return(Some(jsast::id("x"))),
            ],
        };
        let mut hoisted_try = BTreeMap::new();
        outline_large_switch_arms(&mut try_decl, "try_fn", &mut hoisted_try);
        assert!(
            hoisted_try.is_empty(),
            "cold throw branch inside try/catch must not outline"
        );

        // 3. Cold branch reading a live-in flat-ABI spill global (`$r1`, e.g. deferred
        //    `SentinelResult` error capture) must NOT outline into a standalone helper.
        let mut spill_branch = vec![
            jsast::assign_stmt(AssignTarget::ident("err"), jsast::id("$r1")),
            jsast::assign_stmt(AssignTarget::ident("$r1"), Expr::Undefined),
        ];
        spill_branch.extend(vec![
            jsast::assign_stmt(
                AssignTarget::ident("tmp"),
                jsast::object(vec![
                    ("template".to_owned(), jsast::id("$hc_template_long_name_0")),
                    ("err".to_owned(), jsast::id("err")),
                    (
                        "msg".to_owned(),
                        Expr::Str("unwrap failed on sentinel Result::Err payload".to_owned()),
                    ),
                    ("loc".to_owned(), jsast::id("$hc_location_long_name_1")),
                ]),
            ),
            jsast::expr_stmt(jsast::call(
                jsast::id("core$panicking$panic_fmt"),
                vec![jsast::id("tmp"), jsast::id("$hc_location_long_name_1")],
            )),
            Stmt::Throw(jsast::call(jsast::id("$ur_1"), Vec::new())),
        ]);
        let mut spill_decl = Stmt::FunctionDecl {
            name: "sentinel_unwrap_fn".to_owned(),
            params: vec!["x".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("v".to_owned(), None),
                    ("err".to_owned(), None),
                    ("tmp".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::call(jsast::id("parse_toml"), vec![jsast::id("x")]),
                ),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("v"), jsast::id("$se")),
                    spill_branch,
                    None,
                ),
                Stmt::Return(Some(jsast::id("v"))),
            ],
        };
        let mut hoisted_spill = BTreeMap::new();
        outline_large_switch_arms_with_spills(
            &mut spill_decl,
            "sentinel_unwrap_fn",
            &[JsName::new("$r1".to_owned())],
            &mut hoisted_spill,
        );
        assert!(
            hoisted_spill.is_empty(),
            "cold throw branch reading live-in $r1 must not outline"
        );
    }

    #[test]
    fn outlines_cold_err_return_branches_and_tails_with_fail_closed_guards() {
        let cold_fmt_err_stmts = |ret_expr: Expr| {
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("msg"),
                    jsast::call(jsast::id("to_string_helper"), vec![jsast::id("content")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("cut"),
                    jsast::call(
                        jsast::id("cut_preview_helper"),
                        vec![jsast::id("msg"), jsast::num(0.0), jsast::num(50.0)],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("args"),
                    jsast::array(vec![
                        jsast::call(
                            jsast::id("core$fmt$Argument$new_display"),
                            vec![jsast::id("name")],
                        ),
                        jsast::call(
                            jsast::id("core$fmt$Argument$new_display"),
                            vec![jsast::id("cut")],
                        ),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("formatted"),
                    jsast::call(
                        jsast::id("alloc$fmt$format$h0123456789abcdef"),
                        vec![jsast::id("$hc_fmt_template_0"), jsast::id("args")],
                    ),
                ),
                Stmt::Return(Some(ret_expr)),
            ]
        };

        // 1. Shape A: `if (!valid) { ... alloc$fmt$format(...); return new $er(formatted); }`
        let mut shape_a = Stmt::FunctionDecl {
            name: "check_shape_a".to_owned(),
            params: vec!["valid".to_owned(), "name".to_owned(), "content".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("msg".to_owned(), None),
                    ("cut".to_owned(), None),
                    ("args".to_owned(), None),
                    ("formatted".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::unary(UnOp::Not, jsast::id("valid")),
                    cold_fmt_err_stmts(Expr::New(
                        Box::new(jsast::id("$er")),
                        vec![mires_jsast::jsast::ArgOrElem::Value(jsast::id("formatted"))],
                    )),
                    None,
                ),
                Stmt::Return(Some(Expr::Undefined)),
            ],
        };
        let mut hoisted_a = BTreeMap::new();
        outline_large_switch_arms(&mut shape_a, "check_shape_a", &mut hoisted_a);
        assert_eq!(
            hoisted_a.len(),
            1,
            "Shape A cold Err(format!) branch must outline"
        );
        let js_a = jsast::stmt_to_string(&shape_a);
        assert!(
            js_a.contains("return $ol_cold_check_shape_a_0(content, name)"),
            "Shape A parent must return cold helper call:\n{js_a}"
        );
        assert!(
            !js_a.contains("let msg"),
            "Shape A exclusive error temps must move out of parent:\n{js_a}"
        );
        verify_outlined(&shape_a, &hoisted_a);

        // 2. Shape B: `if (valid) { return null; } <bulky cold Err(format!) tail>`
        let mut body_b = vec![
            jsast::lets(vec![
                ("msg".to_owned(), None),
                ("cut".to_owned(), None),
                ("args".to_owned(), None),
                ("formatted".to_owned(), None),
            ]),
            Stmt::If(
                jsast::id("valid"),
                vec![Stmt::Return(Some(Expr::Null))],
                None,
            ),
        ];
        body_b.extend(cold_fmt_err_stmts(jsast::call(
            jsast::id("make_range_err"),
            vec![jsast::id("formatted")],
        )));
        let mut shape_b = Stmt::FunctionDecl {
            name: "check_shape_b".to_owned(),
            params: vec!["valid".to_owned(), "name".to_owned(), "content".to_owned()],
            body: body_b,
        };
        let mut hoisted_b = BTreeMap::new();
        outline_large_switch_arms(&mut shape_b, "check_shape_b", &mut hoisted_b);
        assert_eq!(
            hoisted_b.len(),
            1,
            "Shape B post-early-return cold Err(format!) tail must outline"
        );
        let js_b = jsast::stmt_to_string(&shape_b);
        assert!(
            js_b.contains("return $ol_cold_check_shape_b_0(content, name)"),
            "Shape B parent must return cold helper call:\n{js_b}"
        );
        verify_outlined(&shape_b, &hoisted_b);

        // 3. Fail-closed: hot loop tail after early return MUST NOT outline.
        let mut hot_loop_fn = Stmt::FunctionDecl {
            name: "hot_loop_tail".to_owned(),
            params: vec!["n".to_owned(), "name".to_owned(), "content".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("acc".to_owned(), None),
                    ("msg".to_owned(), None),
                    ("cut".to_owned(), None),
                    ("formatted".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::num(0.0)),
                    vec![Stmt::Return(Some(Expr::Null))],
                    None,
                ),
                Stmt::While(
                    jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0.0)),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("acc"),
                        jsast::id("n"),
                    )],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("msg"),
                    jsast::call(jsast::id("to_string_helper"), vec![jsast::id("content")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("cut"),
                    jsast::call(jsast::id("cut_preview_helper"), vec![jsast::id("msg")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("formatted"),
                    jsast::call(
                        jsast::id("alloc$fmt$format$h0123456789abcdef"),
                        vec![jsast::id("name"), jsast::id("cut")],
                    ),
                ),
                Stmt::Return(Some(Expr::New(
                    Box::new(jsast::id("$er")),
                    vec![mires_jsast::jsast::ArgOrElem::Value(jsast::id("formatted"))],
                ))),
            ],
        };
        let mut hoisted_loop = BTreeMap::new();
        outline_large_switch_arms(&mut hot_loop_fn, "hot_loop_tail", &mut hoisted_loop);
        assert!(
            hoisted_loop.is_empty(),
            "tail containing a loop MUST fail closed and not outline"
        );

        // 4. Fail-closed: non-error/non-fmt return branch MUST NOT outline.
        let mut non_err = Stmt::FunctionDecl {
            name: "compute_val".to_owned(),
            params: vec!["ok".to_owned(), "a".to_owned(), "b".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("t1".to_owned(), None),
                    ("t2".to_owned(), None),
                    ("t3".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::id("ok"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("t1"),
                            jsast::call(jsast::id("compute_step_one_long"), vec![jsast::id("a")]),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("t2"),
                            jsast::call(
                                jsast::id("compute_step_two_long"),
                                vec![jsast::id("t1"), jsast::id("b")],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("t3"),
                            jsast::call(
                                jsast::id("compute_step_three_very_long_helper_name"),
                                vec![jsast::id("t2"), jsast::id("a"), jsast::id("b")],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("t3"),
                            jsast::call(
                                jsast::id("compute_step_four_very_long_helper_name"),
                                vec![jsast::id("t3"), jsast::id("a"), jsast::id("b")],
                            ),
                        ),
                        Stmt::Return(Some(jsast::id("t3"))),
                    ],
                    None,
                ),
                Stmt::Return(Some(jsast::num(0.0))),
            ],
        };
        let mut hoisted_non_err = BTreeMap::new();
        outline_large_switch_arms(&mut non_err, "compute_val", &mut hoisted_non_err);
        assert!(
            hoisted_non_err.is_empty(),
            "regular non-Err/non-fmt return branch MUST NOT outline"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive Shape C outlining tests covering labeled block check_content shape, direct if/else, live-in ret_var, Node parity, and fail-closed negatives"
    )]
    fn outlines_shape_c_if_else_cold_fmt_arms_with_labeled_breaks_and_node_parity() {
        let loc = |line: u32| jsast::loc("schema.rs", line, 1);

        // 1. Positive (`check_content` exact Wave 9A shape):
        //    `b: { if (valid_content(a, b, c)) { n = null; } else { <fmt + inner labeled a: { ... break a; ... n = { TAG: 0, _0: alloc$fmt$format(...) }; break b; } + throw> } } return n;`
        let orig_check_content = Stmt::FunctionDecl {
            name: "check_content".to_owned(),
            params: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("d".to_owned(), None),
                    ("e".to_owned(), None),
                    ("f".to_owned(), None),
                    ("j".to_owned(), None),
                    ("n".to_owned(), None),
                    ("p".to_owned(), None),
                    ("q".to_owned(), None),
                ]),
                loc(1),
                Stmt::Labeled(
                    "b".to_owned(),
                    Box::new(Stmt::Block(vec![
                        loc(2),
                        Stmt::If(
                            jsast::call(
                                jsast::id("valid_content"),
                                vec![jsast::id("a"), jsast::id("b"), jsast::id("c")],
                            ),
                            vec![
                                loc(3),
                                jsast::assign_stmt(AssignTarget::ident("n"), Expr::Null),
                            ],
                            Some(vec![
                                loc(4),
                                jsast::assign_stmt(
                                    AssignTarget::ident("j"),
                                    jsast::object_of(vec![("s", jsast::string(""))]),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("p"),
                                    jsast::object_of(vec![
                                        ("buf", jsast::id("j")),
                                        (
                                            "vtable",
                                            jsast::id(
                                                "vtable$alloc$string$String$core$fmt$Write$h01",
                                            ),
                                        ),
                                    ]),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("q"),
                                    jsast::call(
                                        jsast::id("fmt_fragment"),
                                        vec![jsast::id("c"), jsast::id("p")],
                                    ),
                                ),
                                Stmt::If(
                                    jsast::binary(
                                        BinOp::StrictEq,
                                        jsast::member(jsast::id("q"), "TAG"),
                                        jsast::string("Ok"),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            AssignTarget::ident("f"),
                                            jsast::member(jsast::id("j"), "s"),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::ident("d"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::ident("e"),
                                            jsast::member(jsast::id("f"), "length"),
                                        ),
                                        Stmt::Labeled(
                                            "a".to_owned(),
                                            Box::new(Stmt::Block(vec![
                                                Stmt::If(
                                                    jsast::binary(
                                                        BinOp::Gt,
                                                        jsast::id("d"),
                                                        jsast::id("e"),
                                                    ),
                                                    vec![Stmt::Break(Some("a".to_owned()))],
                                                    None,
                                                ),
                                                Stmt::If(
                                                    jsast::binary(
                                                        BinOp::StrictEq,
                                                        jsast::id("b"),
                                                        jsast::num(-1.0),
                                                    ),
                                                    vec![Stmt::Break(Some("a".to_owned()))],
                                                    None,
                                                ),
                                                jsast::assign_stmt(
                                                    AssignTarget::ident("n"),
                                                    jsast::object_of(vec![
                                                        ("TAG", jsast::num(0.0)),
                                                        (
                                                            "_0",
                                                            jsast::call(
                                                                jsast::id(
                                                                    "alloc$fmt$format$h805eb969878f9633",
                                                                ),
                                                                vec![
                                                                    jsast::id("a"),
                                                                    jsast::id("b"),
                                                                    jsast::id("f"),
                                                                ],
                                                            ),
                                                        ),
                                                    ]),
                                                ),
                                                Stmt::Break(Some("b".to_owned())),
                                            ])),
                                        ),
                                        Stmt::Throw(jsast::call(
                                            jsast::id("core$str$slice_error_fail$h01"),
                                            vec![jsast::id("f"), jsast::id("d"), jsast::id("e")],
                                        )),
                                    ],
                                    None,
                                ),
                                Stmt::Throw(jsast::call(
                                    jsast::id("core$result$unwrap_failed$h01"),
                                    vec![jsast::string("Display error")],
                                )),
                            ]),
                        ),
                    ])),
                ),
                loc(20),
                Stmt::Return(Some(jsast::id("n"))),
            ],
        };

        let mut opt_check = orig_check_content.clone();
        let mut hoisted_check = BTreeMap::new();
        outline_large_switch_arms(&mut opt_check, "check_content", &mut hoisted_check);
        assert_eq!(
            hoisted_check.len(),
            1,
            "Shape C check_content cold else arm must outline into 1 helper"
        );
        let parent_js = jsast::stmt_to_string(&opt_check);
        assert!(
            parent_js.contains("n = $ol_cold_check_content_0(a, b, c)"),
            "parent must invoke cold helper with (a, b, c) only (n is write-only):\n{parent_js}"
        );
        assert!(
            !parent_js.contains("let d")
                && !parent_js.contains("b:")
                && parent_js.contains("let n;"),
            "exclusive cold locals and unused outer label `b:` must be stripped from parent:\n{parent_js}"
        );
        let helper_js = jsast::expr_to_string(hoisted_check.values().next().unwrap());
        assert!(
            helper_js.contains("break a;")
                && !helper_js.contains("break b;")
                && helper_js.contains("return n;"),
            "helper must keep internal `break a;` and rewrite `break b;` to `return n;`:\n{helper_js}"
        );
        verify_outlined(&opt_check, &hoisted_check);

        // 2. Positive: direct non-labeled `if / else` (with flipped cold `then` / fast `else`)
        //    and live-in `ret_var` (not written on every exit path -> passed as parameter).
        let mk_bulky_fmt_prefix = |arg_var: &str| {
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("t1"),
                    jsast::call(
                        jsast::id("prep_a_long_helper"),
                        vec![
                            jsast::id(arg_var),
                            jsast::string("invalid content prefix diagnostic payload"),
                        ],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("t2"),
                    jsast::call(
                        jsast::id("prep_b_long_helper"),
                        vec![
                            jsast::id("t1"),
                            jsast::string("secondary formatting context detail"),
                        ],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("t3"),
                    jsast::call(
                        jsast::id("alloc$fmt$format$h805eb969878f9633"),
                        vec![
                            jsast::id("t1"),
                            jsast::id("t2"),
                            jsast::id(arg_var),
                            jsast::string("formatted diagnostic error message"),
                        ],
                    ),
                ),
            ]
        };
        let mut direct_cold = mk_bulky_fmt_prefix("msg");
        direct_cold.push(Stmt::If(
            jsast::id("flag"),
            vec![jsast::assign_stmt(
                AssignTarget::ident("out"),
                Expr::New(
                    Box::new(jsast::id("$er")),
                    vec![ArgOrElem::Value(jsast::id("t3"))],
                ),
            )],
            None,
        ));
        assert!(estimate_stmts_bytes_reaches(
            &direct_cold,
            COLD_ERR_RET_MIN_BYTES
        ));
        let orig_direct = Stmt::FunctionDecl {
            name: "direct_live_in".to_owned(),
            params: vec!["ok".to_owned(), "flag".to_owned(), "msg".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("t1".to_owned(), None),
                    ("t2".to_owned(), None),
                    ("t3".to_owned(), None),
                    ("out".to_owned(), Some(jsast::string("fallback"))),
                ]),
                Stmt::If(
                    jsast::unary(UnOp::Not, jsast::id("ok")),
                    direct_cold,
                    Some(vec![jsast::assign_stmt(
                        AssignTarget::ident("out"),
                        Expr::Null,
                    )]),
                ),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };
        let mut opt_direct = orig_direct.clone();
        let mut hoisted_direct = BTreeMap::new();
        outline_large_switch_arms(&mut opt_direct, "direct_live_in", &mut hoisted_direct);
        assert_eq!(
            hoisted_direct.len(),
            1,
            "flipped Shape C cold then arm must outline"
        );
        let direct_parent_js = jsast::stmt_to_string(&opt_direct);
        assert!(
            direct_parent_js.contains("out = $ol_cold_direct_live_in_0(flag, msg, out)"),
            "live-in ret_var `out` must be passed into helper to preserve fallback value:\n{direct_parent_js}"
        );
        verify_outlined(&opt_direct, &hoisted_direct);

        // 3. Node.js parity for both `check_content` (Ok, Err, slice_error_fail throw, unwrap throw)
        //    and `direct_live_in` (ok=true, ok=false & flag=true, ok=false & flag=false).
        let orig_check_js = jsast::stmt_to_string(&orig_check_content)
            .replace("function check_content", "function orig_check_content");
        let opt_check_helper_name = hoisted_check.keys().next().unwrap().as_str();
        let opt_check_helper_const = jsast::stmt_to_string(&jsast::const_(
            opt_check_helper_name,
            hoisted_check.values().next().unwrap().clone(),
        ));
        let orig_direct_js = jsast::stmt_to_string(&orig_direct)
            .replace("function direct_live_in", "function orig_direct_live_in");
        let opt_direct_helper_name = hoisted_direct.keys().next().unwrap().as_str();
        let opt_direct_helper_const = jsast::stmt_to_string(&jsast::const_(
            opt_direct_helper_name,
            hoisted_direct.values().next().unwrap().clone(),
        ));
        let script = format!(
            r#"
const vtable$alloc$string$String$core$fmt$Write$h01 = {{}};
class $er {{ constructor(v) {{ this.err = v; }} }}
function valid_content(a, b, c) {{ return c === "ok"; }}
function fmt_fragment(c, p) {{
  if (c === "fmt_fail") return {{ TAG: "Err" }};
  p.buf.s = "frag:" + c;
  return {{ TAG: "Ok" }};
}}
function alloc$fmt$format$h805eb969878f9633(a, b, f) {{ return `${{a}}:${{b}}:${{f}}`; }}
function core$str$slice_error_fail$h01(f, d, e) {{ return new Error(`slice:${{f}}:${{d}}:${{e}}`); }}
function core$result$unwrap_failed$h01(m) {{ return new Error(`unwrap:${{m}}`); }}
function prep_a_long_helper(m) {{ return "A(" + m + ")"; }}
function prep_b_long_helper(m) {{ return "B(" + m + ")"; }}

{orig_check_js}
{opt_check_helper_const}
{parent_js}
{orig_direct_js}
{opt_direct_helper_const}
{direct_parent_js}

for (const [a, b, c] of [
  ["doc", 0, "ok"],
  ["doc", 2, "bad"],
  ["doc", -1, "bad"],
  ["doc", 0, "fmt_fail"],
]) {{
  let r1 = null, e1 = null, r2 = null, e2 = null;
  try {{ r1 = orig_check_content(a, b, c); }} catch (e) {{ e1 = e.message; }}
  try {{ r2 = check_content(a, b, c); }} catch (e) {{ e2 = e.message; }}
  if (JSON.stringify(r1) !== JSON.stringify(r2) || e1 !== e2) {{
    throw new Error(`check_content mismatch: ${{JSON.stringify(r1)}}/${{e1}} vs ${{JSON.stringify(r2)}}/${{e2}}`);
  }}
}}
for (const [ok, flag, msg] of [
  [true, false, "x"],
  [false, true, "y"],
  [false, false, "z"],
]) {{
  const r1 = orig_direct_live_in(ok, flag, msg);
  const r2 = direct_live_in(ok, flag, msg);
  if (JSON.stringify(r1) !== JSON.stringify(r2)) {{
    throw new Error(`direct_live_in mismatch: ${{JSON.stringify(r1)}} vs ${{JSON.stringify(r2)}}`);
  }}
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node Shape C parity failed:\n{}\n--- JS ---\n{parent_js}\n{helper_js}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 4. Fail-closed negative 1: cold arm mutates a non-return outer local (`side`).
        let mut neg_mut_arm = mk_bulky_fmt_prefix("x");
        neg_mut_arm.push(jsast::assign_stmt(
            AssignTarget::ident("side"),
            jsast::num(1.0),
        ));
        neg_mut_arm.push(jsast::assign_stmt(
            AssignTarget::ident("n"),
            Expr::New(
                Box::new(jsast::id("$er")),
                vec![ArgOrElem::Value(jsast::id("t3"))],
            ),
        ));
        assert!(estimate_stmts_bytes_reaches(
            &neg_mut_arm,
            COLD_ERR_RET_MIN_BYTES
        ));
        let mut neg_outer_mut = Stmt::FunctionDecl {
            name: "neg_outer_mut".to_owned(),
            params: vec!["ok".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("t1".to_owned(), None),
                    ("t2".to_owned(), None),
                    ("t3".to_owned(), None),
                    ("side".to_owned(), Some(jsast::num(0.0))),
                    ("n".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::id("ok"),
                    vec![jsast::assign_stmt(AssignTarget::ident("n"), Expr::Null)],
                    Some(neg_mut_arm),
                ),
                Stmt::Return(Some(jsast::id("n"))),
            ],
        };
        let mut hoisted_mut = BTreeMap::new();
        outline_large_switch_arms(&mut neg_outer_mut, "neg_outer_mut", &mut hoisted_mut);
        assert!(
            hoisted_mut.is_empty(),
            "Shape C arm mutating non-return outer local `side` MUST fail closed"
        );

        // 5. Fail-closed negative 2: cold arm contains `continue` targeting an outer loop.
        let mut neg_cont_arm = mk_bulky_fmt_prefix("x");
        neg_cont_arm.push(Stmt::If(jsast::id("x"), vec![Stmt::Continue(None)], None));
        neg_cont_arm.push(jsast::assign_stmt(
            AssignTarget::ident("n"),
            Expr::New(
                Box::new(jsast::id("$er")),
                vec![ArgOrElem::Value(jsast::id("t3"))],
            ),
        ));
        assert!(estimate_stmts_bytes_reaches(
            &neg_cont_arm,
            COLD_ERR_RET_MIN_BYTES
        ));
        let mut neg_continue = Stmt::FunctionDecl {
            name: "neg_continue".to_owned(),
            params: vec!["ok".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("t1".to_owned(), None),
                    ("t2".to_owned(), None),
                    ("t3".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::LoopForever(vec![
                    Stmt::If(
                        jsast::id("ok"),
                        vec![jsast::assign_stmt(AssignTarget::ident("n"), Expr::Null)],
                        Some(neg_cont_arm),
                    ),
                    Stmt::Return(Some(jsast::id("n"))),
                ]),
            ],
        };
        let mut hoisted_cont = BTreeMap::new();
        outline_large_switch_arms(&mut neg_continue, "neg_continue", &mut hoisted_cont);
        assert!(
            hoisted_cont.is_empty(),
            "Shape C arm containing outer-loop `continue` MUST fail closed"
        );

        // 6. Fail-closed negative 3: cold arm breaks to an outer label different from `b:`.
        let mut neg_outer_arm = mk_bulky_fmt_prefix("x");
        neg_outer_arm.push(Stmt::If(
            jsast::id("x"),
            vec![Stmt::Break(Some("outer".to_owned()))],
            None,
        ));
        neg_outer_arm.push(jsast::assign_stmt(
            AssignTarget::ident("n"),
            Expr::New(
                Box::new(jsast::id("$er")),
                vec![ArgOrElem::Value(jsast::id("t3"))],
            ),
        ));
        neg_outer_arm.push(Stmt::Break(Some("b".to_owned())));
        assert!(estimate_stmts_bytes_reaches(
            &neg_outer_arm,
            COLD_ERR_RET_MIN_BYTES
        ));
        let mut neg_outer_break = Stmt::FunctionDecl {
            name: "neg_outer_break".to_owned(),
            params: vec!["ok".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("t1".to_owned(), None),
                    ("t2".to_owned(), None),
                    ("t3".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "outer".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::Labeled(
                            "b".to_owned(),
                            Box::new(Stmt::Block(vec![Stmt::If(
                                jsast::id("ok"),
                                vec![jsast::assign_stmt(AssignTarget::ident("n"), Expr::Null)],
                                Some(neg_outer_arm),
                            )])),
                        ),
                        Stmt::Return(Some(jsast::id("n"))),
                    ])),
                ),
                Stmt::Return(Some(Expr::Undefined)),
            ],
        };
        let mut hoisted_outer = BTreeMap::new();
        outline_large_switch_arms(&mut neg_outer_break, "neg_outer_break", &mut hoisted_outer);
        assert!(
            hoisted_outer.is_empty(),
            "Shape C arm breaking to outer label `outer` MUST fail closed"
        );
    }

    #[test]
    fn cold_outline_must_not_invert_hot_ok_or_compute_branches_with_nested_errors() {
        let mk_nested_fmt_err = |var: &str, ret_var: &str, exit_lbl: Option<&str>| -> Vec<Stmt> {
            let mut stmts = vec![
                jsast::assign_stmt(
                    AssignTarget::ident("e1"),
                    jsast::call(
                        jsast::id("core$fmt$rt$Argument$new_display"),
                        vec![jsast::id(var)],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("e2"),
                    jsast::call(
                        jsast::id("core$fmt$Arguments$new_v1"),
                        vec![
                            jsast::array(vec![
                                jsast::string("unexpected token in parser at offset "),
                                jsast::string(" while reading identifier"),
                            ]),
                            jsast::array(vec![jsast::id("e1")]),
                        ],
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("e3"),
                    jsast::call(jsast::id("alloc$fmt$format"), vec![jsast::id("e2")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident(ret_var),
                    Expr::New(
                        Box::new(jsast::id("$er")),
                        vec![ArgOrElem::Value(jsast::id("e3"))],
                    ),
                ),
            ];
            if let Some(lbl) = exit_lbl {
                stmts.push(Stmt::Break(Some(lbl.to_owned())));
            }
            stmts
        };

        // 1. Hot `Ok` Shape C arm (`if (c !== $se) { ... nested if (bad) { ret = new $er(fmt); break b; } ... ret = build_word(c); } else { ret = $se; }`)
        //    MUST NOT be misclassified as `$ol_cold_*` (both because `$se` is not a fast Ok arm
        //    and because the hot arm has a non-error fallthrough exit).
        let mut hot_ok_arm = vec![
            Stmt::If(
                jsast::id("bad"),
                mk_nested_fmt_err("c", "n", Some("b")),
                None,
            ),
            jsast::assign_stmt(
                AssignTarget::ident("w"),
                jsast::call(jsast::id("build_word"), vec![jsast::id("c")]),
            ),
            jsast::assign_stmt(AssignTarget::ident("n"), jsast::id("w")),
        ];
        assert!(estimate_stmts_bytes_reaches(
            &hot_ok_arm,
            COLD_ERR_RET_MIN_BYTES
        ));
        let mut acorn_like = Stmt::FunctionDecl {
            name: "read_word_like".to_owned(),
            params: vec!["c".to_owned(), "bad".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("e1".to_owned(), None),
                    ("e2".to_owned(), None),
                    ("e3".to_owned(), None),
                    ("w".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "b".to_owned(),
                    Box::new(Stmt::Block(vec![Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("c"), jsast::id("$se")),
                        std::mem::take(&mut hot_ok_arm),
                        Some(vec![jsast::assign_stmt(
                            AssignTarget::ident("n"),
                            jsast::id("$se"),
                        )]),
                    )])),
                ),
                Stmt::Return(Some(jsast::id("n"))),
            ],
        };
        let mut hoisted_acorn = BTreeMap::new();
        outline_large_switch_arms(&mut acorn_like, "read_word_like", &mut hoisted_acorn);
        assert!(
            hoisted_acorn.is_empty(),
            "hot Ok arm with nested Err exit + `$se` else arm MUST NOT outline as `$ol_cold_*`: {:?}",
            hoisted_acorn.keys().collect::<Vec<_>>()
        );

        // 2. Cache-hit fast arm (`if (cached !== null) { n = cached; }`) paired with a hot compute
        //    arm that contains a nested bounds/panic throw and an error branch, falling through to
        //    `n = compute(x)` MUST NOT outline as `$ol_cold_*`.
        let compute_arm = vec![
            Stmt::If(
                jsast::id("oob"),
                vec![Stmt::Throw(jsast::call(
                    jsast::id("core$panicking$panic_bounds_check"),
                    vec![jsast::id("x"), jsast::num(16.0)],
                ))],
                None,
            ),
            Stmt::If(
                jsast::id("bad"),
                mk_nested_fmt_err("x", "n", Some("b")),
                None,
            ),
            jsast::assign_stmt(
                AssignTarget::ident("w"),
                jsast::call(jsast::id("compute_recursive"), vec![jsast::id("x")]),
            ),
            jsast::assign_stmt(AssignTarget::ident("n"), jsast::id("w")),
        ];
        assert!(estimate_stmts_bytes_reaches(
            &compute_arm,
            COLD_ERR_RET_MIN_BYTES
        ));
        let mut memo_like = Stmt::FunctionDecl {
            name: "memoized_like".to_owned(),
            params: vec![
                "cached".to_owned(),
                "oob".to_owned(),
                "bad".to_owned(),
                "x".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![
                    ("e1".to_owned(), None),
                    ("e2".to_owned(), None),
                    ("e3".to_owned(), None),
                    ("w".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "b".to_owned(),
                    Box::new(Stmt::Block(vec![Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("cached"), Expr::Null),
                        vec![jsast::assign_stmt(
                            AssignTarget::ident("n"),
                            jsast::id("cached"),
                        )],
                        Some(compute_arm),
                    )])),
                ),
                Stmt::Return(Some(jsast::id("n"))),
            ],
        };
        let mut hoisted_memo = BTreeMap::new();
        outline_large_switch_arms(&mut memo_like, "memoized_like", &mut hoisted_memo);
        assert!(
            hoisted_memo.is_empty(),
            "hot compute arm with nested panic/Err checks MUST NOT outline as `$ol_cold_*`: {:?}",
            hoisted_memo.keys().collect::<Vec<_>>()
        );

        // 3. Hot Shape B tail after an early return guard containing a nested `if (oob) { throw panic_fmt(fmt); }`
        //    and returning a normal computed value MUST NOT outline as `$ol_cold_*`.
        let mut shape_b_hot_tail = Stmt::FunctionDecl {
            name: "hot_tail_fn".to_owned(),
            params: vec!["fast".to_owned(), "oob".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("e1".to_owned(), None),
                    ("e2".to_owned(), None),
                    ("e3".to_owned(), None),
                    ("res".to_owned(), None),
                ]),
                Stmt::If(
                    jsast::id("fast"),
                    vec![Stmt::Return(Some(jsast::num(0.0)))],
                    None,
                ),
                Stmt::If(
                    jsast::id("oob"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("e1"),
                            jsast::call(
                                jsast::id("core$fmt$rt$Argument$new_display"),
                                vec![jsast::id("x")],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("e2"),
                            jsast::call(
                                jsast::id("core$fmt$Arguments$new_v1"),
                                vec![
                                    jsast::array(vec![
                                        jsast::string("index out of bounds in hot parser loop: "),
                                        jsast::string(" exceeds slice length"),
                                    ]),
                                    jsast::array(vec![jsast::id("e1")]),
                                ],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("e3"),
                            jsast::call(jsast::id("alloc$fmt$format"), vec![jsast::id("e2")]),
                        ),
                        Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_fmt"),
                            vec![jsast::id("e3")],
                        )),
                    ],
                    None,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("res"),
                    jsast::call(jsast::id("hot_work"), vec![jsast::id("x")]),
                ),
                Stmt::Return(Some(jsast::id("res"))),
            ],
        };
        let mut hoisted_tail = BTreeMap::new();
        outline_large_switch_arms(&mut shape_b_hot_tail, "hot_tail_fn", &mut hoisted_tail);
        let tail_parent_js = jsast::stmt_to_string(&shape_b_hot_tail);
        assert!(
            tail_parent_js.contains("hot_work("),
            "hot Shape B tail (`hot_work`) MUST stay inline in parent:\n{tail_parent_js}"
        );
        for (h_name, h_expr) in &hoisted_tail {
            let h_js = jsast::expr_to_string(h_expr);
            assert!(
                !h_js.contains("hot_work("),
                "hoisted cold helper `{h_name}` must ONLY contain the cold panic arm, never hot tail `hot_work`:\n{h_js}"
            );
        }

        // 4. Short-circuit conditional (`n = ok ? hot_work(x) : new $er(alloc$fmt$format(...))`)
        //    MUST NOT count as unconditionally executing formatting or returning Err.
        let cond_arm = vec![
            jsast::assign_stmt(
                AssignTarget::ident("e1"),
                jsast::call(jsast::id("prep_arg"), vec![jsast::id("x")]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e2"),
                jsast::string("padding literal to exceed the minimum byte threshold for cold arm outlining checks"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("n"),
                jsast::cond(
                    jsast::id("ok"),
                    jsast::call(jsast::id("hot_work"), vec![jsast::id("e1")]),
                    Expr::New(
                        Box::new(jsast::id("$er")),
                        vec![ArgOrElem::Value(jsast::call(
                            jsast::id("alloc$fmt$format"),
                            vec![jsast::id("e2")],
                        ))],
                    ),
                ),
            ),
        ];
        assert!(
            !is_cold_error_or_fmt_arm(&cond_arm, "n", None),
            "ternary with hot Ok branch and cold Err branch must not satisfy MUST-analysis"
        );
    }
}
