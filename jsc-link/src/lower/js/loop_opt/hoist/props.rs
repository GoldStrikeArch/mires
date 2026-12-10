//! Loop-invariant field-property and slice-property candidate analysis and hoisting.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, TryVisit, Visit};

use crate::item::JsName;
use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    is_panic_callee, is_pure_math_callee, rt_shim_call, rt_shim_member, stmts_definitely_diverge,
    WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts,
    extract_iter0_then_body_mut, is_pure_char_callee, loop_guaranteed_iter0_body, stmts_have_loop,
};

use super::alias::{
    collect_first_eval_prop_bases_expr, collect_iter0_non_null_stmts, collect_prop_writes_expr,
    collect_prop_writes_stmts, extract_iter0_guard_and_bases, propagate_loop_slice_aliases_stmts,
    replace_hoisted_props_stmt,
};
use super::window::{
    collect_unwindow_field_reads_expr, collect_unwindow_field_reads_stmts, expr_has_mutating_call,
    hoist_loop_window_ops, match_raw_array_to_ref_ident, stmts_have_mutating_call,
};
use super::{
    hoist_props_in_block, static_prop_access, static_target_prop_access, HoistPropsCx, LicmState,
    LoopHoistAnalysis,
};

struct LoopHoistScan<'a> {
    local_names: &'a HashSet<String>,
    readonly_callees: Option<&'a BTreeSet<JsName>>,
    assigned_in_loop: HashSet<String>,
    props_written_in_loop: HashSet<(String, String)>,
    any_prop_name_written: HashSet<String>,
    field_prop_reads: HashMap<(String, String), usize>,
    unwindow_field_reads: HashSet<(String, String)>,
    unwindow_targets: HashSet<String>,
    unwindow_assigned_fields: Vec<(String, String, String)>,
    has_non_panic: bool,
    has_mutating_call: bool,
    // Per-subanalysis enable/mode flags preserving exact semantics of the 7 individual passes.
    collect_written: bool,
    written_ignore_div: bool,
    collect_field_reads: bool,
    collect_unwindow: bool,
    check_non_panic: bool,
    check_mutating: bool,
    mutating_skip_div: bool,
}

impl<'a> LoopHoistScan<'a> {
    fn new(
        local_names: &'a HashSet<String>,
        readonly_callees: Option<&'a BTreeSet<JsName>>,
    ) -> Self {
        Self {
            local_names,
            readonly_callees,
            assigned_in_loop: HashSet::new(),
            props_written_in_loop: HashSet::new(),
            any_prop_name_written: HashSet::new(),
            field_prop_reads: HashMap::new(),
            unwindow_field_reads: HashSet::new(),
            unwindow_targets: HashSet::new(),
            unwindow_assigned_fields: Vec::new(),
            has_non_panic: false,
            has_mutating_call: false,
            collect_written: true,
            written_ignore_div: true,
            collect_field_reads: true,
            collect_unwindow: true,
            check_non_panic: true,
            check_mutating: true,
            mutating_skip_div: true,
        }
    }

    fn record_unwindow_assign(&mut self, dst: &str, rhs: &Expr) {
        if let Some((Expr::Ident(obj), prop)) = static_prop_access(rhs) {
            if is_hoistable_field_prop(prop) {
                self.unwindow_assigned_fields
                    .push((dst.to_owned(), obj.clone(), prop.to_owned()));
            }
        }
    }

    fn visit_if_arm(&mut self, arm: &[Stmt]) {
        let need_div = (self.collect_written && self.written_ignore_div)
            || self.collect_field_reads
            || (self.check_mutating && !self.has_mutating_call && self.mutating_skip_div);
        if need_div && stmts_definitely_diverge(arm) {
            let prev_cw = self.collect_written;
            let prev_cf = self.collect_field_reads;
            let prev_cm = self.check_mutating;
            if self.written_ignore_div {
                self.collect_written = false;
            }
            self.collect_field_reads = false;
            if self.mutating_skip_div {
                self.check_mutating = false;
            }
            self.visit_stmts(arm);
            self.collect_written = prev_cw;
            self.collect_field_reads = prev_cf;
            self.check_mutating = prev_cm;
        } else {
            self.visit_stmts(arm);
        }
    }

    fn finish_unwindow(&mut self) {
        for (dst, obj, prop) in self.unwindow_assigned_fields.drain(..) {
            if self.unwindow_targets.contains(&dst) {
                self.unwindow_field_reads.insert((obj, prop));
            }
        }
    }
}

impl Visit for LoopHoistScan<'_> {
    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        for (i, stmt) in stmts.iter().enumerate() {
            let skip_mut = self.check_mutating
                && !self.has_mutating_call
                && self.mutating_skip_div
                && matches!(stmt, Stmt::ExprStmt(_))
                && matches!(stmts.get(i + 1), Some(Stmt::Throw(_)));
            if skip_mut {
                let prev = self.check_mutating;
                self.check_mutating = false;
                self.visit_stmt(stmt);
                self.check_mutating = prev;
            } else {
                self.visit_stmt(stmt);
            }
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {
                if self.collect_written {
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut self.assigned_in_loop,
                        WriteScanMode::NON_DIVERGING,
                    );
                }
            }
            Stmt::Let(n, init) => {
                if self.collect_written {
                    self.assigned_in_loop.insert(n.clone());
                }
                if let Some(rhs) = init {
                    if self.collect_unwindow {
                        self.record_unwindow_assign(n, rhs);
                    }
                    self.visit_expr(rhs);
                }
            }
            Stmt::Const(n, rhs) => {
                if self.collect_written {
                    self.assigned_in_loop.insert(n.clone());
                }
                if self.collect_unwindow {
                    self.record_unwindow_assign(n, rhs);
                }
                self.visit_expr(rhs);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if self.collect_written {
                        self.assigned_in_loop.insert(n.clone());
                    }
                    if let Some(rhs) = init {
                        if self.collect_unwindow {
                            self.record_unwindow_assign(n, rhs);
                        }
                        self.visit_expr(rhs);
                    }
                }
            }
            Stmt::Throw(e) => {
                let prev_np = self.check_non_panic;
                let prev_mut = self.check_mutating;
                self.check_non_panic = false;
                self.check_mutating = false;
                self.visit_expr(e);
                self.check_non_panic = prev_np;
                self.check_mutating = prev_mut;
            }
            Stmt::If(c, a, b) => {
                self.visit_expr(c);
                self.visit_if_arm(a);
                if let Some(eb) = b {
                    self.visit_if_arm(eb);
                }
            }
            Stmt::Switch(disc, cases) => {
                self.visit_expr(disc);
                for case in cases {
                    let prev_cf = self.collect_field_reads;
                    self.collect_field_reads = false;
                    for test in case.tests() {
                        self.visit_expr(test);
                    }
                    self.collect_field_reads = prev_cf;
                    self.visit_stmts(case.body());
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if self.collect_written {
                    self.assigned_in_loop.insert(binding.clone());
                }
                let prev_w_div = self.written_ignore_div;
                let prev_m_div = self.mutating_skip_div;
                self.written_ignore_div = false;
                self.mutating_skip_div = false;
                self.visit_stmts(body);
                self.mutating_skip_div = prev_m_div;
                self.visit_stmts(handler);
                self.written_ignore_div = prev_w_div;
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {
                if self.collect_written {
                    collect_written_idents_expr(expr, &mut self.assigned_in_loop);
                }
                return;
            }
            Expr::Raw(_) => {
                if self.check_non_panic {
                    self.has_non_panic = true;
                }
                if self.check_mutating {
                    self.has_mutating_call = true;
                }
                return;
            }
            Expr::New(..) => {
                if self.check_non_panic {
                    self.has_non_panic = true;
                }
                if self.check_mutating {
                    self.has_mutating_call = true;
                }
                jsast::walk_expr(self, expr);
                return;
            }
            Expr::Cond(c, t, _) => {
                if matches!(
                    (c.as_ref(), t.as_ref()),
                    (Expr::Ident(hw), Expr::Ident(hb))
                        if hw.starts_with("$hw_") && hb.starts_with("$hb_")
                ) {
                    let prev_cf = self.collect_field_reads;
                    let prev_cu = self.collect_unwindow;
                    self.collect_field_reads = false;
                    self.collect_unwindow = false;
                    jsast::walk_expr(self, expr);
                    self.collect_field_reads = prev_cf;
                    self.collect_unwindow = prev_cu;
                    return;
                }
                if let Some(p) = match_raw_array_to_ref_ident(expr, self.local_names) {
                    if self.collect_unwindow {
                        self.unwindow_targets.insert(p.to_owned());
                    }
                    let prev_mut = self.check_mutating;
                    self.check_mutating = false;
                    jsast::walk_expr(self, expr);
                    self.check_mutating = prev_mut;
                    return;
                }
                jsast::walk_expr(self, expr);
                return;
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(id) => {
                        if self.collect_written {
                            self.assigned_in_loop.insert(id.clone());
                        }
                        if self.collect_unwindow && matches!(expr, Expr::Assign(..)) {
                            self.record_unwindow_assign(id, rhs);
                        }
                    }
                    AssignTarget::Member(obj, prop) => {
                        self.any_prop_name_written.insert(prop.clone());
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.props_written_in_loop
                                .insert((id.clone(), prop.clone()));
                        }
                    }
                    AssignTarget::Index(obj, key) => {
                        if let Expr::Str(prop) = key.as_ref() {
                            self.any_prop_name_written.insert(prop.clone());
                            if let Expr::Ident(id) = obj.as_ref() {
                                self.props_written_in_loop
                                    .insert((id.clone(), prop.clone()));
                            }
                        }
                    }
                }
                self.visit_assign_target(lhs);
                self.visit_expr(rhs);
                return;
            }
            Expr::Call(callee, args) => {
                if self.collect_unwindow {
                    if let Some((ShimHelper::Unwindow, cargs)) = rt_shim_call(expr) {
                        if let Some(ArgOrElem::Value(arg0)) = cargs.first() {
                            if let Some((Expr::Ident(obj), prop)) = static_prop_access(arg0) {
                                if is_hoistable_field_prop(prop) {
                                    self.unwindow_field_reads
                                        .insert((obj.clone(), prop.to_owned()));
                                }
                            } else if let Expr::Ident(id) = arg0 {
                                self.unwindow_targets.insert(id.clone());
                            }
                        }
                    }
                }
                if is_panic_callee(callee) {
                    let prev_np = self.check_non_panic;
                    let prev_mut = self.check_mutating;
                    self.check_non_panic = false;
                    self.check_mutating = false;
                    jsast::walk_expr(self, expr);
                    self.check_non_panic = prev_np;
                    self.check_mutating = prev_mut;
                    return;
                }
                let has_spread = args.iter().any(|a| a.as_value().is_none());
                if self.check_non_panic
                    && !self.has_non_panic
                    && (has_spread
                        || (!is_pure_math_callee(callee) && !is_pure_char_callee(callee)))
                {
                    self.has_non_panic = true;
                }
                if self.check_mutating && !self.has_mutating_call {
                    let is_readonly_rt = matches!(
                        rt_shim_member(callee),
                        Some(ShimHelper::Unwindow | ShimHelper::ArrayRef)
                    );
                    let is_pure_array_check = matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "isView"
                                && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                                && !self.local_names.contains("ArrayBuffer"))
                                || (prop == "isArray"
                                    && matches!(obj.as_ref(), Expr::Ident(b) if b == "Array")
                                    && !self.local_names.contains("Array"))
                    );
                    let is_readonly_user = matches!(
                        callee.as_ref(),
                        Expr::Ident(name)
                            if !self.local_names.contains(name)
                                && self
                                    .readonly_callees
                                    .is_some_and(|ro| ro.contains(name.as_str()))
                    );
                    if has_spread
                        || (!is_pure_math_callee(callee)
                            && !is_pure_char_callee(callee)
                            && !is_readonly_rt
                            && !is_pure_array_check
                            && !is_readonly_user)
                    {
                        self.has_mutating_call = true;
                    }
                }
                jsast::walk_expr(self, expr);
                return;
            }
            _ => {}
        }
        if self.collect_field_reads {
            if let Some((obj, prop)) = static_prop_access(expr) {
                if is_hoistable_field_prop(prop) {
                    if let Expr::Ident(id) = obj {
                        *self
                            .field_prop_reads
                            .entry((id.clone(), prop.to_owned()))
                            .or_default() += 1;
                    }
                    self.visit_expr(obj);
                    return;
                }
            }
        }
        jsast::walk_expr(self, expr);
    }
}

fn loop_has_invariant_alias_def(stmts: &[Stmt], assigned_in_loop: &HashSet<String>) -> bool {
    struct Finder<'a>(&'a HashSet<String>);
    impl TryVisit for Finder<'_> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            match stmt {
                Stmt::FunctionDecl { .. } => ControlFlow::Continue(()),
                Stmt::Const(dst, Expr::Ident(src)) | Stmt::Let(dst, Some(Expr::Ident(src)))
                    if !self.0.contains(src) && src != dst =>
                {
                    ControlFlow::Break(())
                }
                _ => jsast::try_walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => ControlFlow::Continue(()),
                Expr::Assign(AssignTarget::Ident(dst), rhs) if matches!(rhs.as_ref(), Expr::Ident(src) if !self.0.contains(src) && src != dst) => {
                    ControlFlow::Break(())
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder(assigned_in_loop).visit_stmts(stmts).is_break()
}

pub(super) fn analyze_loop_hoist_candidates(
    stmts: &[Stmt],
    loop_idx: usize,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
    state: &LicmState,
) -> LoopHoistAnalysis {
    let lp = stmts[loop_idx].as_loop().expect("loop");
    let mut scan = LoopHoistScan::new(local_names, readonly_callees);
    if let Some(c) = lp.cond {
        scan.visit_expr(c);
    }
    scan.visit_stmts(lp.body);
    scan.finish_unwindow();

    let mut loop_non_null = state.non_null.clone();
    // Any object unconditionally dereferenced on loop entry (e.g. `while (g < a.len)` or
    // leading straight-line statements of `for (;;)`) is non-null on entry.
    if let Some(c) = lp.cond {
        collect_first_eval_prop_bases_expr(c, local_names, &mut loop_non_null);
    } else {
        for s in lp.body {
            match s {
                Stmt::ExprStmt(e) => {
                    if !collect_first_eval_prop_bases_expr(e, local_names, &mut loop_non_null) {
                        break;
                    }
                }
                Stmt::If(c, _, _) => {
                    collect_first_eval_prop_bases_expr(c, local_names, &mut loop_non_null);
                    break;
                }
                _ => break,
            }
        }
    }
    if let Some(body0) = loop_guaranteed_iter0_body(stmts, loop_idx) {
        collect_iter0_non_null_stmts(body0, local_names, &mut loop_non_null);
    }

    LoopHoistAnalysis {
        assigned_in_loop: scan.assigned_in_loop,
        props_written_in_loop: scan.props_written_in_loop,
        any_prop_name_written: scan.any_prop_name_written,
        field_prop_reads: scan.field_prop_reads,
        unwindow_field_reads: scan.unwindow_field_reads,
        has_non_panic: scan.has_non_panic,
        has_mutating_call: scan.has_mutating_call,
        loop_non_null,
    }
}

/// Round 1 (mutation-free loops only): hoist repeated invariant container fields (`a.field`,
/// `a.b.field`) and propagate straight-line loop-local aliases (`G = $hp_0; G.buf` ->
/// `$hp_0.buf`, `ai = $hp_1; __rt.unwindow(ai)` -> `__rt.unwindow($hp_1)`) so Round 2 / Round 3
/// can hoist the underlying `.buf`/`.off`/`.len` and window-slot lanes out of the loop too.
pub(super) fn hoist_loop_field_props(
    loop_stmt: &mut Stmt,
    analysis: &mut LoopHoistAnalysis,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if analysis.has_mutating_call {
        return;
    }
    let has_nested_loop = loop_stmt
        .as_loop()
        .is_some_and(|lp| stmts_have_loop(lp.body));
    for round in 0..2 {
        if round > 0 {
            analysis.unwindow_field_reads.clear();
            if let Some(lp) = loop_stmt.as_loop() {
                if let Some(c) = lp.cond {
                    collect_field_prop_reads_expr(c, &mut analysis.field_prop_reads);
                    collect_unwindow_field_reads_expr(
                        c,
                        cx.local_names,
                        &mut analysis.unwindow_field_reads,
                    );
                }
                collect_field_prop_reads_stmts(lp.body, &mut analysis.field_prop_reads);
                collect_unwindow_field_reads_stmts(
                    lp.body,
                    cx.local_names,
                    &mut analysis.unwindow_field_reads,
                );
            }
        }
        let mut field_cands: Vec<(String, String)> = analysis
            .field_prop_reads
            .drain()
            .filter_map(|((obj, prop), count)| {
                let key = (obj.clone(), prop.clone());
                let allow_single = has_nested_loop
                    || state.non_null_props.contains(&key)
                    || analysis.unwindow_field_reads.contains(&key);
                if (count < 2 && !allow_single)
                    || matches!(
                        obj.as_str(),
                        "__rt"
                            | "Math"
                            | "BigInt"
                            | "Object"
                            | "Array"
                            | "ArrayBuffer"
                            | "String"
                            | "Number"
                            | "Reflect"
                    )
                    || analysis.assigned_in_loop.contains(&obj)
                    || analysis.any_prop_name_written.contains(&prop)
                    || !analysis.loop_non_null.contains(&obj)
                {
                    return None;
                }
                Some((obj, prop))
            })
            .collect();
        field_cands.sort();
        let hoisted_any = !field_cands.is_empty();
        if hoisted_any {
            let mut f_subst: HashMap<(String, String), String> = HashMap::new();
            for (obj, prop) in field_cands {
                let tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hp_");
                // `$hp_*` is loaded from an object field (`obj.prop`), so it aliases whatever
                // mutable container lives at `obj.prop` (e.g. a backing `Vec` field).
                // Marking it escaped prevents Round 2 from hoisting mutable `.len`/`.buf`/`.off`
                // properties across writes through another alias (`c.len = f`) or calls.
                cx.escaped_locals.insert(tmp.clone());
                pre_hoisted_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(&tmp),
                    Expr::Member(Box::new(Expr::Ident(obj.clone())), prop.clone()),
                ));
                if state.non_null_props.contains(&(obj.clone(), prop.clone())) {
                    analysis.loop_non_null.insert(tmp.clone());
                }
                f_subst.insert((obj, prop), tmp);
            }
            replace_hoisted_props_stmt(loop_stmt, &f_subst);
        }
        if let Some(lp) = loop_stmt.as_loop_mut() {
            if loop_has_invariant_alias_def(lp.body, &analysis.assigned_in_loop) {
                let mut aliases = HashMap::new();
                propagate_loop_slice_aliases_stmts(
                    lp.body,
                    &analysis.assigned_in_loop,
                    cx.local_names,
                    &mut aliases,
                );
                cx.changed = true;
            }
        }
        // Refresh per-(ident, prop) writes after Round 1 rewrites (e.g. `a.entries.len = f` ->
        // `$hp_0.len = f`) so Round 2 observes direct writes to hoisted temps too.
        if hoisted_any {
            if let Some(lp) = loop_stmt.as_loop() {
                if let Some(c) = lp.cond {
                    collect_prop_writes_expr(c, &mut analysis.props_written_in_loop);
                    collect_any_prop_name_writes_expr(c, &mut analysis.any_prop_name_written);
                }
                collect_prop_writes_stmts(lp.body, &mut analysis.props_written_in_loop);
                collect_any_prop_name_writes_stmts(lp.body, &mut analysis.any_prop_name_written);
            }
        } else {
            break;
        }
    }
}

pub(super) type PropPairList = Vec<(String, String)>;

pub(super) fn find_hoistable_props(
    analysis: &LoopHoistAnalysis,
    prop_reads: HashMap<(String, String), usize>,
    iter0_bases: Option<&HashSet<String>>,
    cx: &HoistPropsCx<'_>,
) -> (PropPairList, PropPairList) {
    let mut uncond_cands: Vec<(String, String)> = Vec::new();
    let mut guarded_cands: Vec<(String, String)> = Vec::new();
    for ((obj, prop), _count) in prop_reads {
        if !is_slice_prop(&prop)
            || analysis.assigned_in_loop.contains(&obj)
            || analysis
                .props_written_in_loop
                .contains(&(obj.clone(), prop.clone()))
        {
            continue;
        }
        if analysis.any_prop_name_written.contains(&prop)
            && cx.escaped_locals.contains(&obj)
            && !cx.immutable_slices.contains(&obj)
        {
            continue;
        }
        if analysis.has_non_panic
            && !cx.immutable_slices.contains(&obj)
            && (!cx.local_names.contains(&obj) || cx.escaped_locals.contains(&obj))
        {
            continue;
        }
        if analysis.loop_non_null.contains(&obj) {
            uncond_cands.push((obj, prop));
        } else if iter0_bases.is_some_and(|bases| bases.contains(&obj)) {
            guarded_cands.push((obj, prop));
        }
    }
    uncond_cands.sort();
    guarded_cands.sort();
    (uncond_cands, guarded_cands)
}

pub(super) fn slice_prop_prefix(prop: &str) -> &'static str {
    match prop {
        "buf" | mires_jsast::ptr::BUF => "$hb_",
        "off" | mires_jsast::ptr::OFF => "$ho_",
        _ => "$hl_",
    }
}

/// Round 2: hoist invariant `.buf`/`.off`/`.len` property loads (including single-use loads
/// inside call-free hot loops).
pub(super) fn hoist_loop_slice_props(
    loop_stmt: &mut Stmt,
    analysis: &LoopHoistAnalysis,
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    let mut prop_reads: HashMap<(String, String), usize> = HashMap::new();
    let lp = loop_stmt.as_loop().expect("loop");
    if let Some(c) = lp.cond {
        collect_slice_prop_reads_expr(c, &mut prop_reads);
    }
    collect_slice_prop_reads_stmts(lp.body, &mut prop_reads);

    let iter0_guard = if !analysis.has_non_panic {
        extract_iter0_guard_and_bases(loop_stmt)
    } else {
        None
    };

    let (uncond_cands, guarded_cands) = find_hoistable_props(
        analysis,
        prop_reads,
        iter0_guard.as_ref().map(|(_, bases)| bases),
        cx,
    );

    if !uncond_cands.is_empty() {
        let mut subst: HashMap<(String, String), String> = HashMap::new();
        for (obj, prop) in uncond_cands {
            let tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, slice_prop_prefix(&prop));
            pre_hoisted_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(&tmp),
                Expr::Member(Box::new(Expr::Ident(obj.clone())), prop.clone()),
            ));
            subst.insert((obj, prop), tmp);
        }
        replace_hoisted_props_stmt(loop_stmt, &subst);
    }

    if !guarded_cands.is_empty() {
        if let Some((guard_cond, _)) = iter0_guard {
            let mut g_stmts = Vec::with_capacity(guarded_cands.len());
            let mut g_subst: HashMap<(String, String), String> = HashMap::new();
            for (obj, prop) in guarded_cands {
                let tmp =
                    alloc_fresh_local(cx.local_names, cx.extra_decls, slice_prop_prefix(&prop));
                g_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(&tmp),
                    Expr::Member(Box::new(Expr::Ident(obj.clone())), prop.clone()),
                ));
                g_subst.insert((obj, prop), tmp);
            }
            if let Some(then_body) = extract_iter0_then_body_mut(loop_stmt) {
                for s in then_body.iter_mut() {
                    replace_hoisted_props_stmt(s, &g_subst);
                }
                pre_hoisted_stmts.push(Stmt::If(guard_cond, g_stmts, None));
            }
        }
    }
}

pub(super) fn hoist_loop_props(
    stmts: &mut Vec<Stmt>,
    i: usize,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) -> usize {
    let mut pre_hoisted_stmts: Vec<Stmt> = Vec::new();
    let has_nested = stmts[i]
        .as_loop()
        .is_some_and(|lp| stmts_have_loop(lp.body));
    let mut extra_inner_non_null: HashSet<String> = HashSet::new();

    // For mutation-free nested loops, hoist outer-loop-invariant field chains and window-slot
    // unpackings (`__rt.unwindow` / `raw_array_to_ref`) BEFORE recursing so they are hoisted ONCE
    // out of the outermost invariant loop instead of inside an outer loop.
    if has_nested {
        let mut pre_analysis =
            analyze_loop_hoist_candidates(stmts, i, cx.local_names, cx.readonly_callees, state);
        if !pre_analysis.has_mutating_call {
            let prev_nn = pre_analysis.loop_non_null.clone();
            hoist_loop_field_props(
                &mut stmts[i],
                &mut pre_analysis,
                cx,
                state,
                &mut pre_hoisted_stmts,
            );
            for nn in &pre_analysis.loop_non_null {
                if !prev_nn.contains(nn) {
                    extra_inner_non_null.insert(nn.clone());
                }
            }
            hoist_loop_window_ops(&mut stmts[i], &pre_analysis, cx, &mut pre_hoisted_stmts);
        }
    }

    // Recurse into nested loops to hoist inner-only invariants.
    if has_nested {
        if let Some(lp) = stmts[i].as_loop_mut() {
            let mut written = HashSet::new();
            let mut prop_w = HashSet::new();
            if let Some(cond) = lp.cond.as_deref() {
                collect_written_idents_expr(cond, &mut written);
                collect_any_prop_name_writes_expr(cond, &mut prop_w);
            }
            collect_written_idents_stmts_with(lp.body, &mut written, WriteScanMode::NON_DIVERGING);
            collect_any_prop_name_writes_stmts(lp.body, &mut prop_w);
            let has_call =
                lp.cond.as_deref().is_some_and(|c| {
                    expr_has_mutating_call(c, cx.local_names, cx.readonly_callees)
                }) || stmts_have_mutating_call(lp.body, cx.local_names, cx.readonly_callees, true);
            let mut inner_st = state.clone();
            inner_st.non_null.extend(extra_inner_non_null);
            inner_st.invalidate_effects(written, prop_w, has_call);
            hoist_props_in_block(lp.body, cx, &mut inner_st);
        }
    }

    let mut analysis =
        analyze_loop_hoist_candidates(stmts, i, cx.local_names, cx.readonly_callees, state);
    hoist_loop_field_props(
        &mut stmts[i],
        &mut analysis,
        cx,
        state,
        &mut pre_hoisted_stmts,
    );
    hoist_loop_slice_props(&mut stmts[i], &analysis, cx, &mut pre_hoisted_stmts);
    hoist_loop_window_ops(&mut stmts[i], &analysis, cx, &mut pre_hoisted_stmts);

    let spliced = pre_hoisted_stmts.len();
    if spliced > 0 {
        cx.changed = true;
        stmts.splice(i..i, pre_hoisted_stmts);
    }

    let post_has_mutating_call = analysis.has_mutating_call
        || stmts[i + spliced].as_loop().is_some_and(|lp| {
            lp.cond
                .is_some_and(|c| expr_has_mutating_call(c, cx.local_names, cx.readonly_callees))
                || stmts_have_mutating_call(lp.body, cx.local_names, cx.readonly_callees, false)
        });
    state.invalidate_effects(
        analysis.assigned_in_loop,
        analysis.any_prop_name_written,
        post_has_mutating_call,
    );
    spliced
}

pub(super) fn is_slice_prop(prop: &str) -> bool {
    matches!(
        prop,
        "buf"
            | "off"
            | "len"
            | mires_jsast::ptr::BUF
            | mires_jsast::ptr::OFF
            | mires_jsast::ptr::LEN
    )
}

pub(super) fn is_non_null_rt_helper(helper: ShimHelper) -> bool {
    matches!(
        helper,
        ShimHelper::Sfp
            | ShimHelper::BstrBytes
            | ShimHelper::BstrBytesConst
            | ShimHelper::UnwindowSlice
            | ShimHelper::Scale
            | ShimHelper::ScaleScalar
            | ShimHelper::Unscale
            | ShimHelper::UnscaleScalar
            | ShimHelper::UnscalePodScalar
            | ShimHelper::NvWithCapU8
            | ShimHelper::NvWithCapI8
            | ShimHelper::NvWithCapU16
            | ShimHelper::NvWithCapI16
            | ShimHelper::NvWithCapU32
            | ShimHelper::NvWithCapI32
            | ShimHelper::NvWithCapF32
            | ShimHelper::NvWithCapF64
            | ShimHelper::NvZeroedU8
            | ShimHelper::NvZeroedI8
            | ShimHelper::NvZeroedU16
            | ShimHelper::NvZeroedI16
            | ShimHelper::NvZeroedU32
            | ShimHelper::NvZeroedI32
            | ShimHelper::NvZeroedF32
            | ShimHelper::NvZeroedF64
    )
}

pub(super) fn is_non_null_rt_method_name(name: &str) -> bool {
    ShimHelper::from_name(name).is_some_and(is_non_null_rt_helper)
}

pub(super) fn is_guaranteed_non_null_rhs_in(expr: &Expr, state: &LicmState) -> bool {
    if let Some((Expr::Ident(b), prop)) = static_prop_access(expr) {
        return state.non_null_props.contains(&(b.clone(), prop.to_owned()));
    }
    match expr {
        Expr::Object(_) | Expr::Array(_) | Expr::New(..) => true,
        Expr::Ident(src) => state.non_null.contains(src),
        Expr::Cond(_, t, e) => {
            is_guaranteed_non_null_rhs_in(t, state) && is_guaranteed_non_null_rhs_in(e, state)
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => {
                n.contains("_deref$")
                    || n.contains("_deref_mut$")
                    || n.contains("_as_slice$")
                    || n.contains("_as_mut_slice$")
                    || n.contains("_index$")
                    || n.contains("_index_mut$")
                    || n.contains("$deref$")
                    || n.contains("$deref_mut$")
                    || n.contains("$as_slice$")
                    || n.contains("$as_mut_slice$")
                    || n.strip_prefix("$rt_")
                        .is_some_and(is_non_null_rt_method_name)
            }
            _ => rt_shim_member(callee).is_some_and(is_non_null_rt_helper),
        },
        _ => false,
    }
}

pub(super) struct UncondPropVisitor<'a> {
    pub(super) bases: &'a mut HashSet<String>,
    pub(super) nested: Option<&'a mut HashSet<(String, String)>>,
}

impl Visit for UncondPropVisitor<'_> {
    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let Some((obj, _)) = static_target_prop_access(target) {
            match obj {
                Expr::Ident(id) => {
                    self.bases.insert(id.clone());
                }
                other => {
                    if let Some((Expr::Ident(id), inner_prop)) = static_prop_access(other) {
                        if let Some(nested) = self.nested.as_deref_mut() {
                            nested.insert((id.clone(), inner_prop.to_owned()));
                        }
                    }
                }
            }
            self.visit_expr(obj);
            return;
        }
        jsast::walk_assign_target(self, target);
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if let Some((obj, _)) = static_prop_access(expr) {
            match obj {
                Expr::Ident(id) => {
                    self.bases.insert(id.clone());
                }
                other => {
                    if let Some((Expr::Ident(id), inner_prop)) = static_prop_access(other) {
                        if let Some(nested) = self.nested.as_deref_mut() {
                            nested.insert((id.clone(), inner_prop.to_owned()));
                        }
                    }
                }
            }
            self.visit_expr(obj);
            return;
        }
        match expr {
            Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
                self.visit_expr(r);
                if !matches!(l, AssignTarget::Ident(_)) {
                    self.visit_assign_target(l);
                }
            }
            Expr::Binary(op, l, r) => {
                self.visit_expr(l);
                if !matches!(op, BinOp::And | BinOp::Or) {
                    self.visit_expr(r);
                }
            }
            Expr::Cond(c, _, _) => self.visit_expr(c),
            Expr::Arrow(..) => {}
            _ => jsast::walk_expr(self, expr),
        }
    }
}

pub(super) fn collect_unconditional_prop_bases_expr(expr: &Expr, out: &mut HashSet<String>) {
    UncondPropVisitor {
        bases: out,
        nested: None,
    }
    .visit_expr(expr);
}

pub(super) fn is_hoistable_field_prop(prop: &str) -> bool {
    !is_slice_prop(prop)
        && prop != "length"
        && !prop.is_empty()
        && prop
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        && !prop.as_bytes()[0].is_ascii_digit()
}

pub(super) struct PropReadCollector<'a> {
    pred: fn(&str) -> bool,
    out: &'a mut HashMap<(String, String), usize>,
}

impl Visit for PropReadCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::If(c, a, b) => {
                self.visit_expr(c);
                if !stmts_definitely_diverge(a) {
                    self.visit_stmts(a);
                }
                if let Some(b) = b {
                    if !stmts_definitely_diverge(b) {
                        self.visit_stmts(b);
                    }
                }
            }
            Stmt::Switch(d, cases) => {
                self.visit_expr(d);
                for c in cases {
                    self.visit_stmts(c.body());
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let Some((obj, prop)) = static_prop_access(expr) {
            if (self.pred)(prop) {
                if let Expr::Ident(id) = obj {
                    *self.out.entry((id.clone(), prop.to_owned())).or_default() += 1;
                }
                self.visit_expr(obj);
                return;
            }
        }
        match expr {
            Expr::Arrow(..) => {}
            Expr::Cond(c, t, _)
                if matches!(
                    (c.as_ref(), t.as_ref()),
                    (Expr::Ident(hw), Expr::Ident(hb))
                        if hw.starts_with("$hw_") && hb.starts_with("$hb_")
                ) => {}
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                if let Some((base, _)) = static_target_prop_access(lhs) {
                    self.visit_expr(base);
                } else {
                    self.visit_assign_target(lhs);
                }
                self.visit_expr(rhs);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

pub(super) fn collect_field_prop_reads_expr(
    expr: &Expr,
    out: &mut HashMap<(String, String), usize>,
) {
    PropReadCollector {
        pred: is_hoistable_field_prop,
        out,
    }
    .visit_expr(expr);
}

pub(super) fn collect_field_prop_reads_stmts(
    stmts: &[Stmt],
    out: &mut HashMap<(String, String), usize>,
) {
    PropReadCollector {
        pred: is_hoistable_field_prop,
        out,
    }
    .visit_stmts(stmts);
}

pub(super) fn collect_slice_prop_reads_expr(
    expr: &Expr,
    out: &mut HashMap<(String, String), usize>,
) {
    PropReadCollector {
        pred: is_slice_prop,
        out,
    }
    .visit_expr(expr);
}

pub(super) fn collect_slice_prop_reads_stmts(
    stmts: &[Stmt],
    out: &mut HashMap<(String, String), usize>,
) {
    PropReadCollector {
        pred: is_slice_prop,
        out,
    }
    .visit_stmts(stmts);
}

#[cfg(test)]
mod fused_scan_tests {
    use super::*;
    use crate::lower::js::loop_opt::util::{expr_has_non_panic_call, stmts_have_non_panic_call};

    #[test]
    fn fused_loop_hoist_scan_matches_seven_individual_visitors() {
        let local_names: HashSet<String> = ["a", "b", "c", "i", "tmp", "$hw_0", "$hb_0", "e"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let readonly_callees = BTreeSet::from([JsName::new("ro_helper".to_owned())]);

        let loop_stmt = jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id("i"),
                jsast::member(jsast::id("a"), "count"),
            ),
            vec![
                // Diverging if arm: skipped by written_idents, field_prop_reads, mutating_call;
                // visited by prop_writes, any_prop_name_writes, unwindow, non_panic_call.
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("i"), jsast::num(0.0)),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("div_var"), jsast::num(1.0)),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("b"), "div_prop"),
                            jsast::member(jsast::id("a"), "div_field"),
                        ),
                        jsast::expr_stmt(jsast::call(
                            jsast::id("core$panicking$panic"),
                            vec![jsast::id("a")],
                        )),
                        Stmt::Throw(jsast::call(jsast::id("throw_ctor"), vec![])),
                    ],
                ),
                // TryCatch: written_idents stops ignoring diverging arms in both body & handler,
                // mutating_call stops ignoring diverging arms only in body (not handler).
                Stmt::TryCatch {
                    body: vec![jsast::if_(
                        jsast::id("c"),
                        vec![
                            jsast::assign_stmt(AssignTarget::ident("try_div"), jsast::num(2.0)),
                            Stmt::Throw(jsast::num(0.0)),
                        ],
                    )],
                    binding: "e".to_owned(),
                    handler: vec![
                        jsast::if_(
                            jsast::id("c"),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("catch_div"),
                                    jsast::num(3.0),
                                ),
                                jsast::expr_stmt(jsast::call(jsast::id("mut_in_div"), vec![])),
                                Stmt::Throw(jsast::id("e")),
                            ],
                        ),
                        jsast::expr_stmt(jsast::call(jsast::id("ro_helper"), vec![jsast::id("i")])),
                    ],
                },
                // Switch: case tests skipped by field_prop_reads only.
                Stmt::Switch(
                    jsast::member(jsast::id("a"), "tag"),
                    vec![jsast::SwitchCase::single(
                        jsast::member(jsast::id("a"), "case_test_prop"),
                        vec![
                            jsast::let_("tmp", jsast::member(jsast::id("a"), "inner")),
                            jsast::expr_stmt(jsast::call(
                                jsast::member(jsast::id("__rt"), "unwindow"),
                                vec![jsast::id("tmp")],
                            )),
                            jsast::expr_stmt(jsast::cond(
                                jsast::id("$hw_0"),
                                jsast::id("$hb_0"),
                                jsast::member(jsast::id("a"), "skipped_hw"),
                            )),
                            Stmt::Break(None),
                        ],
                    )],
                ),
                // Compound assign & ExprStmt immediately before Throw.
                jsast::expr_stmt(Expr::CompoundAssign(
                    jsast::CompoundOp::Add,
                    AssignTarget::ident("i"),
                    Box::new(jsast::num(1.0)),
                )),
            ],
        );

        let stmts = vec![loop_stmt];
        let lp = stmts[0].as_loop().expect("loop");

        // Reference: all 7 individual visitors.
        let mut ref_assigned = HashSet::new();
        let mut ref_prop_writes = HashSet::new();
        let mut ref_any_prop_writes = HashSet::new();
        let mut ref_field_reads = HashMap::new();
        let mut ref_unwindow_reads = HashSet::new();
        if let Some(c) = lp.cond {
            collect_written_idents_expr(c, &mut ref_assigned);
            collect_prop_writes_expr(c, &mut ref_prop_writes);
            collect_any_prop_name_writes_expr(c, &mut ref_any_prop_writes);
            collect_field_prop_reads_expr(c, &mut ref_field_reads);
            collect_unwindow_field_reads_expr(c, &local_names, &mut ref_unwindow_reads);
        }
        collect_written_idents_stmts_with(lp.body, &mut ref_assigned, WriteScanMode::NON_DIVERGING);
        collect_prop_writes_stmts(lp.body, &mut ref_prop_writes);
        collect_any_prop_name_writes_stmts(lp.body, &mut ref_any_prop_writes);
        collect_field_prop_reads_stmts(lp.body, &mut ref_field_reads);
        collect_unwindow_field_reads_stmts(lp.body, &local_names, &mut ref_unwindow_reads);
        let ref_non_panic =
            lp.cond.is_some_and(expr_has_non_panic_call) || stmts_have_non_panic_call(lp.body);
        let ref_mutating = lp
            .cond
            .is_some_and(|c| expr_has_mutating_call(c, &local_names, Some(&readonly_callees)))
            || stmts_have_mutating_call(lp.body, &local_names, Some(&readonly_callees), true);

        let fused = analyze_loop_hoist_candidates(
            &stmts,
            0,
            &local_names,
            Some(&readonly_callees),
            &LicmState::default(),
        );
        assert_eq!(fused.assigned_in_loop, ref_assigned);
        assert_eq!(fused.props_written_in_loop, ref_prop_writes);
        assert_eq!(fused.any_prop_name_written, ref_any_prop_writes);
        assert_eq!(fused.field_prop_reads, ref_field_reads);
        assert_eq!(fused.unwindow_field_reads, ref_unwindow_reads);
        assert_eq!(fused.has_non_panic, ref_non_panic);
        assert_eq!(fused.has_mutating_call, ref_mutating);
        assert!(
            !fused.has_mutating_call,
            "mut_in_div inside catch diverging arm must stay skipped"
        );
        assert!(fused.has_non_panic, "ro_helper is still a non-panic call");
        assert!(fused
            .unwindow_field_reads
            .contains(&("a".to_owned(), "inner".to_owned())));
        assert!(!fused
            .field_prop_reads
            .contains_key(&("a".to_owned(), "case_test_prop".to_owned())));
        assert!(!fused
            .field_prop_reads
            .contains_key(&("a".to_owned(), "skipped_hw".to_owned())));
        assert!(!fused
            .field_prop_reads
            .contains_key(&("a".to_owned(), "div_field".to_owned())));
    }
}
