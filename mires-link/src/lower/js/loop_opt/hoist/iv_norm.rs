//! Canonical counted loop normalization (`for (;;)` -> `while`) and induction-variable
//! multiplication strength reduction (`Math.imul(iv, K)` -> additive stride).

use std::collections::{BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, BinOp, CompoundOp, Expr, Stmt, UnOp, Visit, VisitMut,
};

use crate::lower::js::ast_util::{
    alloc_fresh_local, exact_i32, expr_has_call, expr_has_side_effect, expr_reads_ident,
    math_member, negate_bool_expr, num_expr_i32, scan_local_rw_usage, visit_local_writes_stmts,
};

// =================================================================================================
// Pass 1: Canonical `for (;;)` -> `while (cond)` normalization
// =================================================================================================

fn stmts_have_break_or_continue_targeting(
    stmts: &[Stmt],
    target_label: Option<&str>,
    check_break: bool,
    check_continue: bool,
) -> bool {
    struct Scan<'a> {
        target_label: Option<&'a str>,
        check_break: bool,
        check_continue: bool,
        loop_depth: usize,
        switch_depth: usize,
        hit: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.hit {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Break(None) => {
                    if self.check_break && self.loop_depth == 0 && self.switch_depth == 0 {
                        self.hit = true;
                    }
                }
                Stmt::Break(Some(lbl)) => {
                    if self.check_break && self.target_label == Some(lbl.as_str()) {
                        self.hit = true;
                    }
                }
                Stmt::Continue(None) => {
                    if self.check_continue && self.loop_depth == 0 {
                        self.hit = true;
                    }
                }
                Stmt::Continue(Some(lbl)) => {
                    if self.check_continue && self.target_label == Some(lbl.as_str()) {
                        self.hit = true;
                    }
                }
                Stmt::While(c, b) => {
                    self.visit_expr(c);
                    self.loop_depth += 1;
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::LoopForever(b) => {
                    self.loop_depth += 1;
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::Switch(d, cases) => {
                    self.visit_expr(d);
                    self.switch_depth += 1;
                    for case in cases {
                        for t in case.tests() {
                            self.visit_expr(t);
                        }
                        self.visit_stmts(case.body());
                    }
                    self.switch_depth -= 1;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if !self.hit && !matches!(expr, Expr::Arrow(..)) {
                jsast::walk_expr(self, expr);
            }
        }
    }
    let mut scan = Scan {
        target_label,
        check_break,
        check_continue,
        loop_depth: 0,
        switch_depth: 0,
        hit: false,
    };
    scan.visit_stmts(stmts);
    scan.hit
}

fn stmts_have_top_level_lexical_decl(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) | Stmt::FunctionDecl { .. }
        )
    })
}

fn is_pure_loop_cond(expr: &Expr) -> bool {
    !expr_has_side_effect(expr) && !expr_has_call(expr)
}

fn is_clean_negatable_cond(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Binary(
            BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::StrictEq
                | BinOp::StrictNe
                | BinOp::Eq
                | BinOp::Ne,
            _,
            _
        ) | Expr::Unary(UnOp::Not, _)
    )
}

fn is_break_targeting_loop(stmt: &Stmt, loop_label: Option<&str>) -> bool {
    match stmt {
        Stmt::Break(None) => true,
        Stmt::Break(Some(lbl)) => loop_label == Some(lbl.as_str()),
        _ => false,
    }
}

fn try_normalize_loop_forever(
    loop_label: Option<&str>,
    body: &mut Vec<Stmt>,
) -> Option<(Stmt, Vec<Stmt>)> {
    // Pattern A1: `for (;;) { if (cond) { then_body } else { exit_prefix...; break; } }`
    if body.len() == 1 {
        if let Stmt::If(cond, then_body, Some(else_body)) = &body[0] {
            if is_pure_loop_cond(cond)
                && !else_body.is_empty()
                && is_break_targeting_loop(else_body.last().expect("non-empty"), loop_label)
            {
                let exit_prefix = &else_body[..else_body.len() - 1];
                let then_breaks =
                    stmts_have_break_or_continue_targeting(then_body, loop_label, true, false);
                let exit_bad_cf =
                    stmts_have_break_or_continue_targeting(exit_prefix, loop_label, true, true);
                if !then_breaks && !exit_bad_cf && !stmts_have_top_level_lexical_decl(exit_prefix) {
                    let Stmt::If(cond, then_body, Some(mut else_body)) = body.remove(0) else {
                        unreachable!()
                    };
                    else_body.pop(); // drop trailing `break;` / `break label;`
                    let while_stmt = Stmt::While(cond, then_body);
                    let wrapped = match loop_label {
                        Some(lbl)
                            if stmts_have_break_or_continue_targeting(
                                match &while_stmt {
                                    Stmt::While(_, b) => b,
                                    _ => unreachable!(),
                                },
                                Some(lbl),
                                false,
                                true,
                            ) =>
                        {
                            Stmt::Labeled(lbl.to_owned(), Box::new(while_stmt))
                        }
                        _ => while_stmt,
                    };
                    return Some((wrapped, else_body));
                }
            }
        }
    }

    // Pattern A2: `for (;;) { if (exit_cond) { exit_stmts...; break/return/throw; } rest... }`
    if body.len() >= 2 {
        if let Stmt::If(exit_cond, exit_arm, None) = &body[0] {
            let last_exit = exit_arm.last();
            let ends_break = last_exit.is_some_and(|s| is_break_targeting_loop(s, loop_label));
            let ends_term = matches!(last_exit, Some(Stmt::Return(_) | Stmt::Throw(_)));
            if is_pure_loop_cond(exit_cond)
                && is_clean_negatable_cond(exit_cond)
                && (ends_break || ends_term)
            {
                let prefix_len = if ends_break {
                    exit_arm.len() - 1
                } else {
                    exit_arm.len()
                };
                let exit_check_slice = &exit_arm[..prefix_len];
                let rest = &body[1..];
                let rest_breaks =
                    stmts_have_break_or_continue_targeting(rest, loop_label, true, false);
                let exit_bad_cf = stmts_have_break_or_continue_targeting(
                    exit_check_slice,
                    loop_label,
                    true,
                    true,
                );
                if !rest_breaks
                    && !exit_bad_cf
                    && !stmts_have_top_level_lexical_decl(exit_check_slice)
                {
                    let Stmt::If(exit_cond, mut exit_arm, None) = body.remove(0) else {
                        unreachable!()
                    };
                    if ends_break {
                        exit_arm.pop();
                    }
                    let rest_owned = std::mem::take(body);
                    let while_stmt = Stmt::While(negate_bool_expr(&exit_cond), rest_owned);
                    let wrapped = match loop_label {
                        Some(lbl)
                            if stmts_have_break_or_continue_targeting(
                                match &while_stmt {
                                    Stmt::While(_, b) => b,
                                    _ => unreachable!(),
                                },
                                Some(lbl),
                                false,
                                true,
                            ) =>
                        {
                            Stmt::Labeled(lbl.to_owned(), Box::new(while_stmt))
                        }
                        _ => while_stmt,
                    };
                    return Some((wrapped, exit_arm));
                }
            }
        }
    }

    None
}

pub(super) fn normalize_counted_loops_in_block(stmts: &mut Vec<Stmt>) -> bool {
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        // Recurse into children first so inner loops normalize before outer loops inspect them.
        match &mut stmts[i] {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                changed |= normalize_counted_loops_in_block(b);
            }
            Stmt::If(_, tb, eb) => {
                changed |= normalize_counted_loops_in_block(tb);
                if let Some(e) = eb {
                    changed |= normalize_counted_loops_in_block(e);
                }
            }
            Stmt::Labeled(_, inner) => {
                changed |= normalize_counted_loops_in_stmt(inner);
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= normalize_counted_loops_in_block(c.body_mut());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                changed |= normalize_counted_loops_in_block(body);
                changed |= normalize_counted_loops_in_block(handler);
            }
            _ => {}
        }

        let replacement = match &mut stmts[i] {
            Stmt::LoopForever(body) => try_normalize_loop_forever(None, body),
            Stmt::Labeled(lbl, inner) => {
                let lbl_clone = lbl.clone();
                if let Stmt::LoopForever(body) = inner.as_mut() {
                    try_normalize_loop_forever(Some(&lbl_clone), body)
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((while_stmt, trailing)) = replacement {
            let extra_len = trailing.len();
            stmts[i] = while_stmt;
            if extra_len > 0 {
                stmts.splice(i + 1..i + 1, trailing);
            }
            changed = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    changed
}

fn normalize_counted_loops_in_stmt(stmt: &mut Stmt) -> bool {
    match stmt {
        Stmt::FunctionDecl { .. } => false,
        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
            normalize_counted_loops_in_block(b)
        }
        Stmt::If(_, tb, eb) => {
            let mut c = normalize_counted_loops_in_block(tb);
            if let Some(e) = eb {
                c |= normalize_counted_loops_in_block(e);
            }
            c
        }
        Stmt::Labeled(_, inner) => normalize_counted_loops_in_stmt(inner),
        Stmt::Switch(_, cases) => {
            let mut c = false;
            for case in cases {
                c |= normalize_counted_loops_in_block(case.body_mut());
            }
            c
        }
        Stmt::TryCatch { body, handler, .. } => {
            let c1 = normalize_counted_loops_in_block(body);
            let c2 = normalize_counted_loops_in_block(handler);
            c1 || c2
        }
        _ => false,
    }
}

// =================================================================================================
// Pass 2: Induction-variable `Math.imul(iv, K)` strength reduction
// =================================================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IvCmp {
    Lt,
    Le,
    Gt,
    Ge,
    StrictNe,
}

impl IvCmp {
    fn from_binop(op: BinOp) -> Option<Self> {
        match op {
            BinOp::Lt => Some(Self::Lt),
            BinOp::Le => Some(Self::Le),
            BinOp::Gt => Some(Self::Gt),
            BinOp::Ge => Some(Self::Ge),
            BinOp::StrictNe => Some(Self::StrictNe),
            _ => None,
        }
    }

    const fn swap(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::StrictNe => Self::StrictNe,
        }
    }
}

fn unwrap_u32_ident(expr: &Expr) -> Option<(&str, bool)> {
    match expr {
        Expr::Ident(iv) => Some((iv.as_str(), false)),
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => {
            if let Expr::Ident(iv) = l.as_ref() {
                Some((iv.as_str(), true))
            } else {
                None
            }
        }
        _ => None,
    }
}

struct IvCondCandidate<'a> {
    iv: &'a str,
    cmp: IvCmp,
    bound: &'a Expr,
    iv_on_left: bool,
    iv_unsigned: bool,
}

fn match_iv_cond_candidates(cond: &Expr) -> [Option<IvCondCandidate<'_>>; 2] {
    let Expr::Binary(op, l, r) = cond else {
        return [None, None];
    };
    let Some(cmp) = IvCmp::from_binop(*op) else {
        return [None, None];
    };
    let left_cand = unwrap_u32_ident(l.as_ref()).and_then(|(iv, iv_unsigned)| {
        (!expr_reads_ident(r, iv) && !expr_has_side_effect(r) && !expr_has_call(r)).then_some(
            IvCondCandidate {
                iv,
                cmp,
                bound: r.as_ref(),
                iv_on_left: true,
                iv_unsigned,
            },
        )
    });
    let right_cand = unwrap_u32_ident(r.as_ref()).and_then(|(iv, iv_unsigned)| {
        (!expr_reads_ident(l, iv) && !expr_has_side_effect(l) && !expr_has_call(l)).then_some(
            IvCondCandidate {
                iv,
                cmp: cmp.swap(),
                bound: l.as_ref(),
                iv_on_left: false,
                iv_unsigned,
            },
        )
    });
    [left_cand, right_cand]
}

fn match_iv_add_const(expr: &Expr, iv: &str) -> Option<i32> {
    let inner = match expr {
        Expr::Binary(BinOp::BitOr | BinOp::UShr, l, r) if exact_i32(r) == Some(0) => l.as_ref(),
        other => other,
    };
    let Expr::Binary(BinOp::Add, l, r) = inner else {
        return None;
    };
    if matches!(l.as_ref(), Expr::Ident(id) if id == iv) {
        exact_i32(r).filter(|&k| k > 0 && k <= 64)
    } else if matches!(r.as_ref(), Expr::Ident(id) if id == iv) {
        exact_i32(l).filter(|&k| k > 0 && k <= 64)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
enum IvStepForm {
    /// Last statement of loop body is `iv = iv + step [| 0 / >>> 0]` or `iv += step`.
    Direct { step: i32 },
    /// `body[def_idx]` is `tmp = iv + step [| 0 / >>> 0]` and last statement is `iv = tmp`.
    CopySplit {
        tmp: String,
        def_idx: usize,
        step: i32,
    },
}

impl IvStepForm {
    const fn step(&self) -> i32 {
        match self {
            Self::Direct { step } | Self::CopySplit { step, .. } => *step,
        }
    }
}

fn count_writes_of_ident(stmts: &[Stmt], target: &str) -> usize {
    let mut n = 0usize;
    visit_local_writes_stmts(stmts, |ident, _, _| {
        if ident == target {
            n += 1;
        }
    });
    n
}

fn count_reads_of_ident_in_stmts(stmts: &[Stmt], target: &str) -> usize {
    struct Reader<'a> {
        target: &'a str,
        count: usize,
    }
    impl Visit for Reader<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.target => self.count += 1,
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        if id == self.target {
                            self.count += 1;
                        }
                    } else {
                        jsast::walk_assign_target(self, lhs);
                    }
                    self.visit_expr(rhs);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut r = Reader { target, count: 0 };
    r.visit_stmts(stmts);
    r.count
}

fn detect_iv_step(
    body: &[Stmt],
    iv: &str,
    local_names: &HashSet<String>,
    escaped_locals: &HashSet<String>,
) -> Option<IvStepForm> {
    if body.is_empty() {
        return None;
    }
    if count_writes_of_ident(body, iv) != 1 {
        return None;
    }
    let last = body.last()?;
    match last {
        Stmt::ExprStmt(Expr::CompoundAssign(CompoundOp::Add, AssignTarget::Ident(dst), rhs))
            if dst == iv =>
        {
            let step = exact_i32(rhs).filter(|&k| k > 0 && k <= 64)?;
            Some(IvStepForm::Direct { step })
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) if dst == iv => {
            if let Some(step) = match_iv_add_const(rhs, iv) {
                return Some(IvStepForm::Direct { step });
            }
            if let Expr::Ident(tmp) = rhs.as_ref() {
                if tmp == iv || !local_names.contains(tmp) || escaped_locals.contains(tmp) {
                    return None;
                }
                if count_writes_of_ident(body, tmp) != 1 {
                    return None;
                }
                for (idx, stmt) in body[..body.len() - 1].iter().enumerate() {
                    if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(d), trhs)) = stmt {
                        if d == tmp {
                            let step = match_iv_add_const(trhs, iv)?;
                            return Some(IvStepForm::CopySplit {
                                tmp: tmp.clone(),
                                def_idx: idx,
                                step,
                            });
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn find_prior_const_init(stmts: &[Stmt], loop_idx: usize, iv: &str) -> Option<(usize, i32)> {
    for j in (0..loop_idx).rev() {
        match &stmts[j] {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) if dst == iv => {
                return exact_i32(rhs).map(|val| (j, val));
            }
            Stmt::Let(dst, Some(rhs)) if dst == iv => {
                return exact_i32(rhs).map(|val| (j, val));
            }
            Stmt::ExprStmt(e) => {
                if expr_has_call(e) {
                    return None;
                }
                let mut wrote_iv = false;
                visit_local_writes_stmts(std::slice::from_ref(&stmts[j]), |ident, _, _| {
                    if ident == iv {
                        wrote_iv = true;
                    }
                });
                if wrote_iv {
                    return None;
                }
            }
            Stmt::Let(dst, init) => {
                if dst == iv || init.as_ref().is_some_and(expr_has_call) {
                    return None;
                }
            }
            Stmt::Const(dst, init) => {
                if dst == iv || expr_has_call(init) {
                    return None;
                }
            }
            Stmt::Lets(decls) => {
                if decls
                    .iter()
                    .any(|(d, init)| d == iv || init.as_ref().is_some_and(expr_has_call))
                {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

fn match_math_imul_iv(expr: &Expr, iv: &str) -> Option<i32> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if math_member(callee) != Some("imul") {
        return None;
    }
    let [ArgOrElem::Value(a), ArgOrElem::Value(b)] = args.as_slice() else {
        return None;
    };
    let k = if matches!(a, Expr::Ident(id) if id == iv) {
        exact_i32(b)?
    } else if matches!(b, Expr::Ident(id) if id == iv) {
        exact_i32(a)?
    } else {
        return None;
    };
    (k != 0 && k != 1 && k != -1 && k.unsigned_abs() <= 65_536).then_some(k)
}

fn collect_iv_imul_strides(stmts: &[Stmt], iv: &str) -> (BTreeSet<i32>, usize) {
    struct Scan<'a> {
        iv: &'a str,
        strides: BTreeSet<i32>,
        count: usize,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some(k) = match_math_imul_iv(expr, self.iv) {
                self.strides.insert(k);
                self.count += 1;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut scan = Scan {
        iv,
        strides: BTreeSet::new(),
        count: 0,
    };
    scan.visit_stmts(stmts);
    (scan.strides, scan.count)
}

fn replace_iv_imul_in_stmts(stmts: &mut [Stmt], iv: &str, stride: i32, repl_ident: &str) {
    struct Repl<'a> {
        iv: &'a str,
        stride: i32,
        repl_ident: &'a str,
    }
    impl VisitMut for Repl<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if match_math_imul_iv(expr, self.iv) == Some(self.stride) {
                *expr = jsast::id(self.repl_ident);
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Repl {
        iv,
        stride,
        repl_ident,
    }
    .visit_stmts_mut(stmts);
}

fn is_smi_wrap_free(init: i32, cmp: IvCmp, bound: &Expr, step: i32, stride: i32) -> Option<i32> {
    if init < 0 || step <= 0 || stride <= 0 {
        return None;
    }
    if !matches!(cmp, IvCmp::Lt | IvCmp::Le) {
        return None;
    }
    let b = exact_i32(bound)?;
    if b < 0 {
        return None;
    }
    let max_iv = i64::from(b.max(init)).checked_add(i64::from(step))?;
    let max_scaled = max_iv.checked_mul(i64::from(stride))?;
    if max_scaled <= 0x3fff_ffff {
        Some(b)
    } else {
        None
    }
}

struct IvReduceCx<'a> {
    local_names: &'a mut HashSet<String>,
    extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    closure_or_shadowed: &'a HashSet<String>,
    fn_reads: &'a HashMap<String, usize>,
    changed: bool,
}

impl IvReduceCx<'_> {
    fn reduce_block(&mut self, stmts: &mut Vec<Stmt>) {
        if self.local_names.contains("Math") {
            return;
        }
        let mut i = 0usize;
        while i < stmts.len() {
            // Recurse into children first.
            match &mut stmts[i] {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => self.reduce_block(b),
                Stmt::If(_, tb, eb) => {
                    self.reduce_block(tb);
                    if let Some(e) = eb {
                        self.reduce_block(e);
                    }
                }
                Stmt::Labeled(_, inner) => self.reduce_stmt(inner),
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        self.reduce_block(c.body_mut());
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.reduce_block(body);
                    self.reduce_block(handler);
                }
                _ => {}
            }

            let inserted_before = self.try_reduce_while_at(stmts, i);
            i += inserted_before + 1;
        }
    }

    fn reduce_stmt(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => self.reduce_block(b),
            Stmt::If(_, tb, eb) => {
                self.reduce_block(tb);
                if let Some(e) = eb {
                    self.reduce_block(e);
                }
            }
            Stmt::Labeled(_, inner) => self.reduce_stmt(inner),
            Stmt::Switch(_, cases) => {
                for c in cases {
                    self.reduce_block(c.body_mut());
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                self.reduce_block(body);
                self.reduce_block(handler);
            }
            _ => {}
        }
    }

    fn try_reduce_while_at(&mut self, stmts: &mut Vec<Stmt>, idx: usize) -> usize {
        let (loop_label, cond_ref, body_ref) = match &stmts[idx] {
            Stmt::While(c, b) => (None, c, b),
            Stmt::Labeled(lbl, inner) => match inner.as_ref() {
                Stmt::While(c, b) => (Some(lbl.as_str()), c, b),
                _ => return 0,
            },
            _ => return 0,
        };
        if body_ref.is_empty() {
            return 0;
        }
        if stmts_have_break_or_continue_targeting(body_ref, loop_label, false, true) {
            return 0;
        }
        let body_prefix = &body_ref[..body_ref.len() - 1];
        let matched = match_iv_cond_candidates(cond_ref)
            .into_iter()
            .flatten()
            .find_map(|cand| {
                let iv = cand.iv.to_owned();
                if !self.local_names.contains(&iv) || self.closure_or_shadowed.contains(&iv) {
                    return None;
                }
                let mut bound_written = false;
                visit_local_writes_stmts(body_ref, |ident, _, _| {
                    if expr_reads_ident(cand.bound, ident) {
                        bound_written = true;
                    }
                });
                if bound_written {
                    return None;
                }
                let step_form =
                    detect_iv_step(body_ref, &iv, self.local_names, self.closure_or_shadowed)?;
                let (init_idx, init_val) = find_prior_const_init(stmts, idx, &iv)?;
                let (strides, imul_count) = collect_iv_imul_strides(body_prefix, &iv);
                if strides.is_empty() {
                    return None;
                }
                Some((
                    iv,
                    cand.cmp,
                    cand.bound.clone(),
                    cand.iv_on_left,
                    cand.iv_unsigned,
                    step_form,
                    init_idx,
                    init_val,
                    strides,
                    imul_count,
                ))
            });
        let Some((
            iv,
            cmp,
            bound_clone,
            iv_on_left,
            iv_unsigned,
            step_form,
            init_idx,
            init_val,
            strides,
            imul_count,
        )) = matched
        else {
            return 0;
        };

        let step = step_form.step();

        // Mode A: Direct in-place IV scaling (zero extra local!) when `iv` has a single
        // wrap-free positive stride `K` and is read strictly by loop control + `Math.imul(iv, K)`.
        if strides.len() == 1 && !iv_unsigned {
            let k = *strides.iter().next().expect("single stride");
            if let Some(const_bound) = is_smi_wrap_free(init_val, cmp, &bound_clone, step, k) {
                let loop_iv_reads =
                    count_reads_of_ident_in_stmts(std::slice::from_ref(&stmts[idx]), &iv);
                let fn_iv_reads = self.fn_reads.get(&iv).copied().unwrap_or(usize::MAX);
                let step_tmp_ok = match &step_form {
                    IvStepForm::Direct { .. } => true,
                    IvStepForm::CopySplit { tmp, .. } => self.fn_reads.get(tmp).copied() == Some(1),
                };
                if step_tmp_ok && fn_iv_reads == loop_iv_reads && loop_iv_reads == 2 + imul_count {
                    let scaled_init = init_val * k;
                    let scaled_bound = const_bound * k;
                    let scaled_step = step * k;
                    match &mut stmts[init_idx] {
                        Stmt::ExprStmt(Expr::Assign(_, rhs)) => {
                            **rhs = num_expr_i32(scaled_init);
                        }
                        Stmt::Let(_, Some(rhs)) => {
                            *rhs = num_expr_i32(scaled_init);
                        }
                        _ => unreachable!(),
                    }
                    let (cond_mut, body_mut) = match &mut stmts[idx] {
                        Stmt::While(c, b) => (c, b),
                        Stmt::Labeled(_, inner) => match inner.as_mut() {
                            Stmt::While(c, b) => (c, b),
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    if let Expr::Binary(_, l, r) = cond_mut {
                        if iv_on_left {
                            **r = num_expr_i32(scaled_bound);
                        } else {
                            **l = num_expr_i32(scaled_bound);
                        }
                    }
                    let last_idx = body_mut.len() - 1;
                    replace_iv_imul_in_stmts(&mut body_mut[..last_idx], &iv, k, &iv);
                    match step_form {
                        IvStepForm::Direct { .. } => {
                            body_mut[last_idx] = jsast::assign_stmt(
                                AssignTarget::ident(iv.clone()),
                                jsast::binary(BinOp::Add, jsast::id(iv), num_expr_i32(scaled_step)),
                            );
                        }
                        IvStepForm::CopySplit { tmp, def_idx, .. } => {
                            body_mut[def_idx] = jsast::assign_stmt(
                                AssignTarget::ident(tmp),
                                jsast::binary(BinOp::Add, jsast::id(iv), num_expr_i32(scaled_step)),
                            );
                        }
                    }
                    self.changed = true;
                    return 0;
                }
            }
        }

        // Mode B: Companion additive stride variable `$iv_N` for each constant stride `k`.
        let mut pre_stmts = Vec::with_capacity(strides.len());
        let mut post_updates = Vec::with_capacity(strides.len());
        let (_, body_mut) = match &mut stmts[idx] {
            Stmt::While(c, b) => (c, b),
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::While(c, b) => (c, b),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        let last_idx = body_mut.len() - 1;

        for k in strides {
            let s_name = alloc_fresh_local(self.local_names, self.extra_decls, "$iv_");
            let s_init = init_val.wrapping_mul(k);
            let s_delta = step.wrapping_mul(k);
            pre_stmts.push(jsast::assign_stmt(
                AssignTarget::ident(s_name.clone()),
                num_expr_i32(s_init),
            ));
            replace_iv_imul_in_stmts(&mut body_mut[..last_idx], &iv, k, &s_name);
            let add_expr = jsast::binary(BinOp::Add, jsast::id(&s_name), num_expr_i32(s_delta));
            let next_expr = if is_smi_wrap_free(init_val, cmp, &bound_clone, step, k).is_some() {
                add_expr
            } else {
                jsast::i32_wrap(add_expr)
            };
            post_updates.push(jsast::assign_stmt(AssignTarget::ident(s_name), next_expr));
        }
        body_mut.extend(post_updates);
        let inserted = pre_stmts.len();
        stmts.splice(idx..idx, pre_stmts);
        self.changed = true;
        inserted
    }
}

pub(super) fn strength_reduce_loop_iv_muls(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) -> bool {
    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let mut closure_or_shadowed: HashSet<String> = HashSet::new();
    let mut fn_reads: HashMap<String, usize> = HashMap::with_capacity(rw.usage.len());
    for (name, u) in rw.usage {
        if u.in_closure || u.shadowed {
            closure_or_shadowed.insert(name.clone());
        }
        fn_reads.insert(name, u.reads);
    }
    let mut cx = IvReduceCx {
        local_names,
        extra_decls,
        closure_or_shadowed: &closure_or_shadowed,
        fn_reads: &fn_reads,
        changed: false,
    };
    cx.reduce_block(stmts);
    cx.changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::loop_opt::hoist_loop_invariant_props;

    fn run_loop_opt(decl: &mut Stmt) {
        let Stmt::FunctionDecl { params, body, .. } = decl else {
            panic!("expected FunctionDecl");
        };
        let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
        let mut extra = Vec::new();
        hoist_loop_invariant_props(body, &mut locals, &mut extra, &HashSet::new(), None);
        if !extra.is_empty() {
            if let Some(Stmt::Lets(existing)) = body.first_mut() {
                existing.extend(extra);
            } else {
                body.insert(0, jsast::lets(extra));
            }
        }
    }

    #[test]
    fn normalizes_for_forever_counted_loop_and_strength_reduces_copy_split_imul() {
        // Mirrors `for g in 0..5 { M = g + 1 | 0; b = Math.imul(g, 10); ...; g = M; } else { done = 1; break; }`.
        let orig = Stmt::FunctionDecl {
            name: "chi_like".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("g".to_owned(), None),
                    ("M".to_owned(), None),
                    ("b".to_owned(), None),
                    ("acc".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("acc"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("g"), jsast::num(0.0)),
                Stmt::LoopForever(vec![Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("g"), jsast::num(5.0)),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("M"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("g"),
                                jsast::num(1.0),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("b"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![jsast::id("g"), jsast::num(10.0)],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("acc"),
                                jsast::index(jsast::id("a"), jsast::id("b")),
                            )),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("g"), jsast::id("M")),
                    ],
                    Some(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::BitXor,
                                jsast::id("acc"),
                                jsast::num(7.0),
                            )),
                        ),
                        Stmt::Break(None),
                    ]),
                )]),
                Stmt::Return(Some(jsast::id("acc"))),
            ],
        };

        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            !opt_js.contains("for (;;)") && opt_js.contains("while (g < 50)"),
            "expected canonical `while (g < 50)` after normalization + direct IV scaling:\n{opt_js}"
        );
        assert!(
            !opt_js.contains("Math.imul"),
            "expected Math.imul(g, 10) strength-reduced away:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function chi_like", "function orig_chi");
        let script = format!(
            r#"
{orig_js}
{opt_js}
const arr = new Int32Array(50);
for (let i = 0; i < 50; i++) arr[i] = (i * 13 + 5) | 0;
if (orig_chi(arr) !== chi_like(arr)) throw new Error("mismatch");
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn companion_iv_handles_dynamic_bound_and_live_iv_with_wrapping_in_node() {
        let orig = Stmt::FunctionDecl {
            name: "dyn_stride".to_owned(),
            params: vec!["n".to_owned()],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("sum".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("sum"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("n")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("sum"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("sum"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::method_call(
                                        jsast::id("Math"),
                                        "imul",
                                        vec![jsast::id("k"), jsast::num(50000.0)],
                                    ),
                                    jsast::id("k"),
                                ),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("k"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                // `k` is live after the loop too.
                Stmt::Return(Some(jsast::i32_wrap(jsast::binary(
                    BinOp::BitXor,
                    jsast::id("sum"),
                    jsast::id("k"),
                )))),
            ],
        };
        let mut opt = orig.clone();
        run_loop_opt(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            !opt_js.contains("Math.imul")
                && (opt_js.contains("$iv_0 = $iv_0 + 5e4 | 0")
                    || opt_js.contains("$iv_0 = $iv_0 + 50000 | 0")),
            "dynamic bound must use wrap-preserving companion IV:\n{opt_js}"
        );
        let orig_js =
            jsast::stmt_to_string(&orig).replace("function dyn_stride", "function orig_dyn");
        let script = format!(
            r#"
{orig_js}
{opt_js}
for (const n of [0, 1, 5, 100, 60000]) {{
  if (orig_dyn(n) !== dyn_stride(n)) throw new Error(`mismatch at n=${{n}}`);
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
            "Node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn fails_closed_on_early_break_labeled_break_continue_and_post_update_imul() {
        // 1. Early `break` inside `then_body` must NOT move `else` exit assignment after loop.
        let mut early_break = Stmt::FunctionDecl {
            name: "early_break".to_owned(),
            params: vec!["flag".to_owned()],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("out".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("out"), jsast::num(0.0)),
                Stmt::LoopForever(vec![Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(5.0)),
                    vec![
                        Stmt::If(jsast::id("flag"), vec![Stmt::Break(None)], None),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("k"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                    Some(vec![
                        jsast::assign_stmt(AssignTarget::ident("out"), jsast::num(99.0)),
                        Stmt::Break(None),
                    ]),
                )]),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };
        run_loop_opt(&mut early_break);
        let js1 = jsast::stmt_to_string(&early_break);
        assert!(
            js1.contains("for (;;)"),
            "early break in then-body must block normalization:\n{js1}"
        );

        // 2. `break L` inside labeled loop must NOT normalize; `continue L` preserves label.
        let mut labeled_break = Stmt::FunctionDecl {
            name: "lbl_brk".to_owned(),
            params: vec!["flag".to_owned()],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("out".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                Stmt::Labeled(
                    "L".to_owned(),
                    Box::new(Stmt::LoopForever(vec![Stmt::If(
                        jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(5.0)),
                        vec![
                            Stmt::If(
                                jsast::id("flag"),
                                vec![Stmt::Break(Some("L".to_owned()))],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("k"),
                                jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                            ),
                        ],
                        Some(vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), jsast::num(1.0)),
                            Stmt::Break(None),
                        ]),
                    )])),
                ),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };
        run_loop_opt(&mut labeled_break);
        assert!(jsast::stmt_to_string(&labeled_break).contains("for (;;)"));

        let mut labeled_cont = Stmt::FunctionDecl {
            name: "lbl_cont".to_owned(),
            params: vec!["flag".to_owned()],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("out".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                Stmt::Labeled(
                    "L".to_owned(),
                    Box::new(Stmt::LoopForever(vec![Stmt::If(
                        jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(5.0)),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("k"),
                                jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                            ),
                            Stmt::If(
                                jsast::id("flag"),
                                vec![Stmt::Continue(Some("L".to_owned()))],
                                None,
                            ),
                        ],
                        Some(vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), jsast::num(42.0)),
                            Stmt::Break(None),
                        ]),
                    )])),
                ),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };
        run_loop_opt(&mut labeled_cont);
        let js_cont = jsast::stmt_to_string(&labeled_cont);
        assert!(
            js_cont.contains("L: while (k < 5)") && !js_cont.contains("for (;;)"),
            "labeled continue must preserve label on normalized while:\n{js_cont}"
        );

        // 3. `continue` in loop body must block IV strength reduction.
        let mut with_cont = Stmt::FunctionDecl {
            name: "with_cont".to_owned(),
            params: vec!["flag".to_owned()],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("s".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(5.0)),
                    vec![
                        Stmt::If(jsast::id("flag"), vec![Stmt::Continue(None)], None),
                        jsast::assign_stmt(
                            AssignTarget::ident("s"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![jsast::id("k"), jsast::num(10.0)],
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("s"))),
            ],
        };
        run_loop_opt(&mut with_cont);
        assert!(
            jsast::stmt_to_string(&with_cont).contains("Math.imul"),
            "continue in loop body must block IV strength reduction"
        );

        // 4. `Math.imul(k, 10)` evaluated AFTER `k` was already updated must NOT be reduced.
        let mut post_update = Stmt::FunctionDecl {
            name: "post_upd".to_owned(),
            params: vec![],
            body: vec![
                jsast::lets(vec![("k".to_owned(), None), ("s".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("k"), jsast::num(5.0)),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("k"),
                            jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("s"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![jsast::id("k"), jsast::num(10.0)],
                            ),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("s"))),
            ],
        };
        run_loop_opt(&mut post_update);
        assert!(
            jsast::stmt_to_string(&post_update).contains("Math.imul"),
            "post-update Math.imul must NOT be strength-reduced"
        );
    }

    #[test]
    fn strength_reduces_imul_with_unsigned_ushr0_loop_condition() {
        // `while (n > i >>> 0)` with two `Math.imul(i, 3)` uses must strength-reduce to an
        // additive IV (Mode B, keeping `i` because `i >>> 0` uses unsigned wrap semantics).
        let mut func = Stmt::FunctionDecl {
            name: "ushr_imul".to_owned(),
            params: vec!["n".to_owned(), "buf".to_owned()],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None), ("acc".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                jsast::assign_stmt(AssignTarget::ident("acc"), jsast::num(0.0)),
                Stmt::While(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("n"),
                        jsast::binary(BinOp::UShr, jsast::id("i"), jsast::num(0.0)),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("acc"),
                                jsast::index(
                                    jsast::id("buf"),
                                    jsast::method_call(
                                        jsast::id("Math"),
                                        "imul",
                                        vec![jsast::id("i"), jsast::num(3.0)],
                                    ),
                                ),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("acc"),
                                jsast::index(
                                    jsast::id("buf"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::method_call(
                                            jsast::id("Math"),
                                            "imul",
                                            vec![jsast::id("i"), jsast::num(3.0)],
                                        ),
                                        jsast::num(1.0),
                                    ),
                                ),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("i"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("acc"))),
            ],
        };
        run_loop_opt(&mut func);
        let js = jsast::stmt_to_string(&func);
        assert!(
            !js.contains("Math.imul"),
            "expected `while (n > i >>> 0)` loop to strength-reduce `Math.imul(i, 3)`:\n{js}"
        );
        assert!(
            js.contains("i >>> 0"),
            "unsigned `i >>> 0` loop guard must remain intact (Mode B, never Mode A):\n{js}"
        );
    }
}
