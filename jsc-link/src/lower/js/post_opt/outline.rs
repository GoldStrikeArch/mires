//! Giant `switch`-arm outlining for large dispatch functions (`ReleaseSpeed` / `OptimizerMode::On`).
//!
//! Large Rust `match` dispatchers can accumulate hundreds of locals and multiple `try/catch`
//! blocks across cold/heavy arms, inflating V8 Ignition bytecode frames and delaying TurboFan
//! tier-up even for tiny hot arms. Outlining self-contained heavy or `try/catch`-bearing switch
//! arms into module-level helpers (`hoisted_consts`) shrinks the dispatcher's frame and lets each
//! arm tier up independently.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArrowBody, AssignTarget, Expr, Stmt, Visit};
use rcgjs_object::item::JsName;

use super::super::ast_util::{
    collect_fn_locals, tally_ident_mentions, visit_local_writes_stmts, LocalWrite,
};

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

/// Outlines heavy or `try/catch`-bearing `switch` arms of a large function into module-level
/// `const` arrow helpers stored in `hoisted_consts`.
pub(crate) fn outline_large_switch_arms(
    decl: &mut Stmt,
    fn_name: &str,
    hoisted_consts: &mut BTreeMap<JsName, Expr>,
) {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return;
    };
    let (local_names, uninit_locals) = collect_fn_locals(params, body);
    if local_names.len() < MIN_PARENT_LOCALS {
        return;
    }

    // Tally identifier mentions across the function body excluding the top-level `let ...;`
    // declaration statement so declared-only variables have 0 mentions.
    let mut fn_mentions: HashMap<String, usize> = HashMap::new();
    for stmt in body.iter() {
        if matches!(stmt, Stmt::Lets(_) | Stmt::Let(_, None)) {
            continue;
        }
        let m = tally_ident_mentions(std::slice::from_ref(stmt));
        for (k, v) in m {
            *fn_mentions.entry(k).or_insert(0) += v;
        }
    }

    let mut helper_idx = 0usize;
    let mut removed_from_parent: HashSet<String> = HashSet::new();
    let mut ctx = OutlineCtx {
        fn_name,
        local_names: &local_names,
        uninit_locals: &uninit_locals,
        fn_mentions: &fn_mentions,
        helper_idx: &mut helper_idx,
        hoisted_consts,
        removed_from_parent: &mut removed_from_parent,
    };

    visit_blocks_for_switches(body, None, false, &mut ctx);

    if !removed_from_parent.is_empty() {
        strip_removed_locals_from_decls(body, &removed_from_parent);
    }
}

struct OutlineCtx<'a> {
    fn_name: &'a str,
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
                ctx,
            );
            continue;
        }
        match &mut stmts[i] {
            Stmt::Labeled(lbl, inner) => {
                let lbl_name = lbl.clone();
                if let Stmt::Block(inner_stmts) = inner.as_mut() {
                    visit_blocks_for_switches(inner_stmts, Some(&lbl_name), in_loop, ctx);
                } else if let Stmt::Switch(_, cases) = inner.as_mut() {
                    outline_switch_cases(cases, Some(&lbl_name), None, in_loop, ctx);
                } else if let Stmt::While(_, b) | Stmt::LoopForever(b) = inner.as_mut() {
                    visit_blocks_for_switches(b, None, true, ctx);
                }
            }
            Stmt::Block(inner) => visit_blocks_for_switches(inner, None, in_loop, ctx),
            Stmt::If(_, tb, eb) => {
                visit_blocks_for_switches(tb, None, in_loop, ctx);
                if let Some(e) = eb {
                    visit_blocks_for_switches(e, None, in_loop, ctx);
                }
            }
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                visit_blocks_for_switches(b, None, true, ctx);
            }
            Stmt::TryCatch { body, handler, .. } => {
                visit_blocks_for_switches(body, None, in_loop, ctx);
                visit_blocks_for_switches(handler, None, in_loop, ctx);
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
                Stmt::FunctionDecl { .. } | Stmt::Raw(_) | Stmt::Import { .. } => {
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

fn outline_switch_cases(
    cases: &mut [jsast::SwitchCase],
    enclosing_label: Option<&str>,
    trailing_throw_var: Option<&str>,
    in_loop: bool,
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
        let mut exclusive_locals: BTreeSet<String> = BTreeSet::new();
        for (name, &arm_count) in &arm_mentions {
            if arm_count > 0
                && ctx.uninit_locals.contains(name)
                && ctx.fn_mentions.get(name).copied().unwrap_or(0) == arm_count
            {
                exclusive_locals.insert(name.clone());
            }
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
}
