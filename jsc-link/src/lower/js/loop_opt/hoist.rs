//! Loop-invariant property hoisting (LICM across cold diverging calls).

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt, Visit, VisitMut};

use super::super::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    count_ident_reads_stmts, exact_u32, expr_has_side_effect, expr_reads_ident, is_panic_callee,
    negate_bool_expr, rt_call, rt_member, scan_local_rw_usage, stmts_definitely_diverge,
    WriteScanMode,
};
use super::unroll::detect_loop_counter;
use super::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts, expr_has_non_panic_call,
    extract_iter0_then_body_mut, stmts_definitely_exit_loop, stmts_have_loop,
    stmts_have_mutating_nested_fn, stmts_have_non_panic_call,
};

#[derive(Clone, Default)]
struct LicmState {
    non_null: HashSet<String>,
    non_null_props: HashSet<(String, String)>,
    prop_aliases: HashMap<String, (String, String)>,
}

impl LicmState {
    fn invalidate_ident(&mut self, w: &str) {
        self.non_null.remove(w);
        self.prop_aliases.remove(w);
        self.prop_aliases.retain(|_, (base, _)| base != w);
        self.non_null_props.retain(|(base, _)| base != w);
    }

    fn invalidate_prop_name(&mut self, prop: &str) {
        self.prop_aliases.retain(|_, (_, p)| p != prop);
        self.non_null_props.retain(|(_, p)| p != prop);
    }

    fn invalidate_calls(&mut self) {
        self.prop_aliases.clear();
        self.non_null_props.clear();
    }

    fn invalidate_effects(
        &mut self,
        written: impl IntoIterator<Item = String>,
        prop_writes: impl IntoIterator<Item = String>,
        has_call: bool,
    ) {
        for w in written {
            self.invalidate_ident(&w);
        }
        for p in prop_writes {
            self.invalidate_prop_name(&p);
        }
        if has_call {
            self.invalidate_calls();
        }
    }

    fn record_unconditional_expr(&mut self, expr: &Expr) {
        let mut bases = HashSet::new();
        UncondPropVisitor {
            bases: &mut bases,
            nested: Some(&mut self.non_null_props),
        }
        .visit_expr(expr);
        for b in bases {
            if let Some((orig_obj, orig_prop)) = self.prop_aliases.get(&b).cloned() {
                self.non_null_props.insert((orig_obj, orig_prop));
            }
            self.non_null.insert(b);
        }
        if expr_has_non_panic_call(expr) {
            self.invalidate_calls();
        }
        let mut prop_w = HashSet::new();
        collect_prop_writes_expr(expr, &mut prop_w);
        for (_, p) in prop_w {
            self.invalidate_prop_name(&p);
        }
    }
}

struct HoistPropsCx<'a> {
    local_names: &'a mut HashSet<String>,
    extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    escaped_locals: &'a mut HashSet<String>,
    immutable_slices: &'a HashSet<String>,
}

struct LoopHoistAnalysis {
    assigned_in_loop: HashSet<String>,
    props_written_in_loop: HashSet<(String, String)>,
    any_prop_name_written: HashSet<String>,
    field_prop_reads: HashMap<(String, String), usize>,
    has_non_panic: bool,
    loop_non_null: HashSet<String>,
}

pub(in super::super) fn hoist_loop_invariant_props(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    immutable_slices: &HashSet<String>,
) {
    if !stmts_have_loop(stmts) || stmts_have_mutating_nested_fn(stmts) {
        return;
    }
    simplify_clean_bstr_slice_ops(stmts, local_names);
    sink_speculative_loop_stmts(stmts, local_names);
    let mut escaped_locals: HashSet<String> = HashSet::new();
    collect_escaped_idents_stmts(stmts, local_names, &mut escaped_locals);
    let mut state = LicmState::default();
    state.non_null.extend(immutable_slices.iter().cloned());
    let mut cx = HoistPropsCx {
        local_names,
        extra_decls,
        escaped_locals: &mut escaped_locals,
        immutable_slices,
    };
    hoist_props_in_block(stmts, &mut cx, &mut state);
}

fn hoist_props_in_block(stmts: &mut Vec<Stmt>, cx: &mut HoistPropsCx<'_>, state: &mut LicmState) {
    let Some(mut last_loop) = stmts
        .iter()
        .rposition(|s| stmts_have_loop(std::slice::from_ref(s)))
    else {
        return;
    };
    let mut i = 0;
    while i <= last_loop {
        if stmts[i].as_loop().is_some() {
            let spliced = hoist_loop_props(stmts, i, cx, state);
            last_loop += spliced;
            i += spliced + 1;
        } else {
            hoist_props_in_stmt(&mut stmts[i], cx, state);
            i += 1;
        }
    }
}

fn static_prop_access(expr: &Expr) -> Option<(&Expr, &str)> {
    match expr {
        Expr::Member(obj, prop) => Some((obj.as_ref(), prop.as_str())),
        Expr::Index(obj, key) => match key.as_ref() {
            Expr::Str(prop) => Some((obj.as_ref(), prop.as_str())),
            _ => None,
        },
        _ => None,
    }
}

fn record_binding_init(name: &str, init: Option<&Expr>, state: &mut LicmState) {
    if let Some(rhs) = init {
        state.record_unconditional_expr(rhs);
        let alias = static_prop_access(rhs).and_then(|(base, prop)| match base {
            Expr::Ident(b) => Some((b.clone(), prop.to_owned())),
            _ => None,
        });
        let guaranteed_nn = is_guaranteed_non_null_rhs_in(rhs, state);
        state.invalidate_ident(name);
        if guaranteed_nn {
            state.non_null.insert(name.to_owned());
        }
        if let Some((b, p)) = alias {
            if b != name {
                state.prop_aliases.insert(name.to_owned(), (b, p));
            }
        }
    } else {
        state.invalidate_ident(name);
    }
}

fn step_expr_licm_state(expr: &Expr, state: &mut LicmState) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                step_expr_licm_state(item, state);
            }
        }
        Expr::Assign(lhs, rhs) => {
            state.record_unconditional_expr(rhs);
            if let Expr::Ident(dst) = lhs.as_ref() {
                let dst_clone = dst.clone();
                let alias = static_prop_access(rhs.as_ref()).and_then(|(base, prop)| match base {
                    Expr::Ident(b) => Some((b.clone(), prop.to_owned())),
                    _ => None,
                });
                let guaranteed_nn = is_guaranteed_non_null_rhs_in(rhs, state);
                state.invalidate_ident(&dst_clone);
                if guaranteed_nn {
                    state.non_null.insert(dst_clone.clone());
                }
                if let Some((b, p)) = alias {
                    if b != dst_clone {
                        state.prop_aliases.insert(dst_clone, (b, p));
                    }
                }
            } else {
                state.record_unconditional_expr(lhs);
                match lhs.as_ref() {
                    Expr::Member(_, prop) => {
                        state.invalidate_prop_name(prop);
                    }
                    Expr::Index(_, key) => match key.as_ref() {
                        Expr::Str(prop) => state.invalidate_prop_name(prop),
                        Expr::Member(_, p) if p == rcgjs_object::ptr::OFF => {
                            state.invalidate_calls();
                        }
                        _ => {}
                    },
                    _ => {}
                }
                let mut written = HashSet::new();
                collect_written_idents_expr(lhs, &mut written);
                for w in written {
                    state.invalidate_ident(&w);
                }
            }
        }
        other => {
            state.record_unconditional_expr(other);
            let mut written = HashSet::new();
            collect_written_idents_expr(other, &mut written);
            for w in written {
                state.invalidate_ident(&w);
            }
        }
    }
}

fn join_licm_states(a: &LicmState, b: &LicmState) -> LicmState {
    let non_null = a.non_null.intersection(&b.non_null).cloned().collect();
    let non_null_props = a
        .non_null_props
        .intersection(&b.non_null_props)
        .cloned()
        .collect();
    let prop_aliases = a
        .prop_aliases
        .iter()
        .filter(|(k, v)| b.prop_aliases.get(*k) == Some(*v))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    LicmState {
        non_null,
        non_null_props,
        prop_aliases,
    }
}

fn update_licm_state_stmts(stmts: &[Stmt], state: &mut LicmState) {
    for stmt in stmts {
        match stmt {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                step_expr_licm_state(e, state);
            }
            Stmt::Let(n, init) => record_binding_init(n, init.as_ref(), state),
            Stmt::Const(n, rhs) => record_binding_init(n, Some(rhs), state),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    record_binding_init(n, init.as_ref(), state);
                }
            }
            Stmt::Block(b) => update_licm_state_stmts(b, state),
            Stmt::If(cond, a, b) => {
                state.record_unconditional_expr(cond);
                let mut a_st = state.clone();
                update_licm_state_stmts(a, &mut a_st);
                let a_div = stmts_definitely_diverge(a);
                if let Some(eb) = b {
                    let mut b_st = state.clone();
                    update_licm_state_stmts(eb, &mut b_st);
                    let b_div = stmts_definitely_diverge(eb);
                    if b_div && !a_div {
                        *state = a_st;
                    } else if a_div && !b_div {
                        *state = b_st;
                    } else {
                        *state = join_licm_states(&a_st, &b_st);
                    }
                } else if !a_div {
                    *state = join_licm_states(state, &a_st);
                }
            }
            other => {
                let mut written = HashSet::new();
                let mut prop_w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut written,
                    WriteScanMode::NON_DIVERGING,
                );
                collect_any_prop_name_writes_stmts(std::slice::from_ref(other), &mut prop_w);
                let has_call = stmts_have_non_panic_call(std::slice::from_ref(other));
                state.invalidate_effects(written, prop_w, has_call);
            }
        }
    }
}

fn hoist_props_if(
    cond: &Expr,
    a: &mut Vec<Stmt>,
    b: &mut Option<Vec<Stmt>>,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) {
    state.record_unconditional_expr(cond);
    let mut a_st = state.clone();
    if stmts_have_loop(a) {
        hoist_props_in_block(a, cx, &mut a_st);
        // Step any trailing loop-free statements after the last loop in `a`.
        if let Some(last_lp) = a
            .iter()
            .rposition(|s| stmts_have_loop(std::slice::from_ref(s)))
        {
            update_licm_state_stmts(&a[last_lp + 1..], &mut a_st);
        }
    } else {
        update_licm_state_stmts(a, &mut a_st);
    }
    let a_div = stmts_definitely_diverge(a);

    if let Some(eb) = b {
        let mut b_st = state.clone();
        if stmts_have_loop(eb) {
            hoist_props_in_block(eb, cx, &mut b_st);
            if let Some(last_lp) = eb
                .iter()
                .rposition(|s| stmts_have_loop(std::slice::from_ref(s)))
            {
                update_licm_state_stmts(&eb[last_lp + 1..], &mut b_st);
            }
        } else {
            update_licm_state_stmts(eb, &mut b_st);
        }
        let b_div = stmts_definitely_diverge(eb);
        if b_div && !a_div {
            *state = a_st;
        } else if a_div && !b_div {
            *state = b_st;
        } else {
            *state = join_licm_states(&a_st, &b_st);
        }
    } else if !a_div {
        *state = join_licm_states(state, &a_st);
    }
}

fn hoist_props_switch(
    disc: &Expr,
    cases: &mut [jsast::SwitchCase],
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) {
    state.record_unconditional_expr(disc);
    let mut written = HashSet::new();
    let mut prop_w = HashSet::new();
    let mut has_call = false;
    for c in cases.iter_mut() {
        if stmts_have_loop(&c.body) {
            let mut c_st = state.clone();
            hoist_props_in_block(&mut c.body, cx, &mut c_st);
        }
        collect_written_idents_stmts_with(&c.body, &mut written, WriteScanMode::NON_DIVERGING);
        collect_any_prop_name_writes_stmts(&c.body, &mut prop_w);
        has_call |= stmts_have_non_panic_call(&c.body);
    }
    state.invalidate_effects(written, prop_w, has_call);
}

fn hoist_props_in_stmt(stmt: &mut Stmt, cx: &mut HoistPropsCx<'_>, state: &mut LicmState) {
    match stmt {
        Stmt::If(cond, a, b) => hoist_props_if(cond, a, b, cx, state),
        Stmt::Switch(disc, cases) => hoist_props_switch(disc, cases, cx, state),
        Stmt::Block(b) => hoist_props_in_block(b, cx, state),
        Stmt::TryCatch { body, handler, .. } => {
            if stmts_have_loop(body) {
                let mut b_st = state.clone();
                hoist_props_in_block(body, cx, &mut b_st);
            }
            let mut written = HashSet::new();
            collect_written_idents_stmts_with(body, &mut written, WriteScanMode::ALL);
            state.invalidate_effects(written, std::iter::empty(), true);
            if stmts_have_loop(handler) {
                let mut h_st = state.clone();
                hoist_props_in_block(handler, cx, &mut h_st);
            }
            let mut h_written = HashSet::new();
            collect_written_idents_stmts_with(handler, &mut h_written, WriteScanMode::ALL);
            state.invalidate_effects(h_written, std::iter::empty(), true);
        }
        Stmt::Labeled(_, inner) => match inner.as_mut() {
            Stmt::Block(b) => {
                let mut written = HashSet::new();
                let mut prop_w = HashSet::new();
                collect_written_idents_stmts_with(b, &mut written, WriteScanMode::ALL);
                collect_any_prop_name_writes_stmts(b, &mut prop_w);
                let has_call = stmts_have_non_panic_call(b);
                if stmts_have_loop(b) {
                    let mut b_st = state.clone();
                    hoist_props_in_block(b, cx, &mut b_st);
                }
                state.invalidate_effects(written, prop_w, has_call);
            }
            Stmt::Switch(disc, cases) => hoist_props_switch(disc, cases, cx, state),
            Stmt::If(cond, a, b) => hoist_props_if(cond, a, b, cx, state),
            _ => {
                let mut written = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(inner.as_ref()),
                    &mut written,
                    WriteScanMode::NON_DIVERGING,
                );
                state.invalidate_effects(written, std::iter::empty(), true);
            }
        },
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
            step_expr_licm_state(e, state);
        }
        Stmt::Let(n, init) => record_binding_init(n, init.as_ref(), state),
        Stmt::Const(n, rhs) => record_binding_init(n, Some(rhs), state),
        Stmt::Lets(decls) => {
            for (n, init) in decls {
                record_binding_init(n, init.as_ref(), state);
            }
        }
        _ => {}
    }
}

fn analyze_loop_hoist_candidates(
    stmts: &[Stmt],
    loop_idx: usize,
    local_names: &HashSet<String>,
    state: &LicmState,
) -> LoopHoistAnalysis {
    let mut assigned_in_loop = HashSet::new();
    let mut props_written_in_loop = HashSet::new();
    let mut any_prop_name_written = HashSet::new();
    let mut field_prop_reads: HashMap<(String, String), usize> = HashMap::new();
    let lp = stmts[loop_idx].as_loop().expect("loop");
    if let Some(c) = lp.cond {
        collect_written_idents_expr(c, &mut assigned_in_loop);
        collect_prop_writes_expr(c, &mut props_written_in_loop);
        collect_any_prop_name_writes_expr(c, &mut any_prop_name_written);
        collect_field_prop_reads_expr(c, &mut field_prop_reads);
    }
    collect_written_idents_stmts_with(lp.body, &mut assigned_in_loop, WriteScanMode::NON_DIVERGING);
    collect_prop_writes_stmts(lp.body, &mut props_written_in_loop);
    collect_any_prop_name_writes_stmts(lp.body, &mut any_prop_name_written);
    collect_field_prop_reads_stmts(lp.body, &mut field_prop_reads);
    let has_non_panic =
        lp.cond.is_some_and(expr_has_non_panic_call) || stmts_have_non_panic_call(lp.body);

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
    if let Some(c) = detect_loop_counter(stmts, loop_idx, &assigned_in_loop, None) {
        if let (Some(c_start), Some(c_end)) = (c.iv_min, exact_u32(&c.bound)) {
            if c_start < c_end {
                let iter0_body: Option<&[Stmt]> = if lp.cond.is_some() {
                    Some(lp.body)
                } else {
                    match lp.body {
                        [Stmt::If(_, then_b, Some(else_b))]
                        | [_, Stmt::If(_, then_b, Some(else_b))]
                            if stmts_definitely_exit_loop(else_b, lp.label) =>
                        {
                            Some(then_b.as_slice())
                        }
                        _ => None,
                    }
                };
                if let Some(body0) = iter0_body {
                    for s in body0 {
                        match s {
                            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e))
                                if !expr_has_non_panic_call(e) =>
                            {
                                collect_unconditional_prop_bases_expr(e, &mut loop_non_null);
                            }
                            Stmt::If(cond, then_b, None)
                                if stmts_definitely_diverge(then_b)
                                    && !expr_has_non_panic_call(cond) =>
                            {
                                collect_unconditional_prop_bases_expr(cond, &mut loop_non_null);
                            }
                            Stmt::If(cond, _, _) if !expr_has_non_panic_call(cond) => {
                                collect_unconditional_prop_bases_expr(cond, &mut loop_non_null);
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
        }
    }

    LoopHoistAnalysis {
        assigned_in_loop,
        props_written_in_loop,
        any_prop_name_written,
        field_prop_reads,
        has_non_panic,
        loop_non_null,
    }
}

/// Round 1 (call-free loops only): hoist repeated invariant container fields (`a.matrix`,
/// `a.query`) and propagate straight-line loop-local aliases (`G = $hp_0; G.buf` -> `$hp_0.buf`)
/// so Round 2 can hoist the underlying `.buf`/`.off`/`.len` lanes out of the loop too.
fn hoist_loop_field_props(
    loop_stmt: &mut Stmt,
    analysis: &mut LoopHoistAnalysis,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if analysis.has_non_panic {
        return;
    }
    let has_nested_loop = loop_stmt
        .as_loop()
        .is_some_and(|lp| stmts_have_loop(lp.body));
    for round in 0..2 {
        if round > 0 {
            if let Some(lp) = loop_stmt.as_loop() {
                if let Some(c) = lp.cond {
                    collect_field_prop_reads_expr(c, &mut analysis.field_prop_reads);
                }
                collect_field_prop_reads_stmts(lp.body, &mut analysis.field_prop_reads);
            }
        }
        let mut field_cands: Vec<(String, String)> = analysis
            .field_prop_reads
            .drain()
            .filter_map(|((obj, prop), count)| {
                let allow_single =
                    has_nested_loop || state.non_null_props.contains(&(obj.clone(), prop.clone()));
                if (count < 2 && !allow_single)
                    || matches!(
                        obj.as_str(),
                        "__rt"
                            | "Math"
                            | "BigInt"
                            | "Object"
                            | "Array"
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
                // mutable container lives at `obj.prop` (e.g. `self.entries` in `Slab::shrink_to_fit`).
                // Marking it escaped prevents Round 2 from hoisting mutable `.len`/`.buf`/`.off`
                // properties across writes through another alias (`c.len = f`) or calls.
                cx.escaped_locals.insert(tmp.clone());
                pre_hoisted_stmts.push(jsast::assign_stmt(
                    jsast::id(&tmp),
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
            let mut aliases = HashMap::new();
            propagate_loop_slice_aliases_stmts(lp.body, &analysis.assigned_in_loop, &mut aliases);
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

type PropPairList = Vec<(String, String)>;

fn find_hoistable_props(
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

fn slice_prop_prefix(prop: &str) -> &'static str {
    match prop {
        "buf" | rcgjs_object::ptr::BUF => "$hb_",
        "off" | rcgjs_object::ptr::OFF => "$ho_",
        _ => "$hl_",
    }
}

/// Round 2: hoist invariant `.buf`/`.off`/`.len` property loads (including single-use loads
/// inside panic-free hot loops like `fflate::framing::gzip_sync`).
fn hoist_loop_slice_props(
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
                jsast::id(&tmp),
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
                    jsast::id(&tmp),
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

fn hoist_loop_props(
    stmts: &mut Vec<Stmt>,
    i: usize,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) -> usize {
    // First recurse into nested loops (innermost loops first!).
    if let Some(lp) = stmts[i].as_loop_mut() {
        let mut written = HashSet::new();
        let mut prop_w = HashSet::new();
        if let Some(cond) = lp.cond.as_deref() {
            collect_written_idents_expr(cond, &mut written);
            collect_any_prop_name_writes_expr(cond, &mut prop_w);
        }
        collect_written_idents_stmts_with(lp.body, &mut written, WriteScanMode::NON_DIVERGING);
        collect_any_prop_name_writes_stmts(lp.body, &mut prop_w);
        let has_call = lp.cond.as_deref().is_some_and(expr_has_non_panic_call)
            || stmts_have_non_panic_call(lp.body);
        let mut inner_st = state.clone();
        inner_st.invalidate_effects(written, prop_w, has_call);
        hoist_props_in_block(lp.body, cx, &mut inner_st);
    }

    let mut analysis = analyze_loop_hoist_candidates(stmts, i, cx.local_names, state);
    let mut pre_hoisted_stmts: Vec<Stmt> = Vec::new();
    hoist_loop_field_props(
        &mut stmts[i],
        &mut analysis,
        cx,
        state,
        &mut pre_hoisted_stmts,
    );
    hoist_loop_slice_props(&mut stmts[i], &analysis, cx, &mut pre_hoisted_stmts);

    let spliced = pre_hoisted_stmts.len();
    if spliced > 0 {
        stmts.splice(i..i, pre_hoisted_stmts);
    }

    state.invalidate_effects(
        analysis.assigned_in_loop,
        analysis.any_prop_name_written,
        analysis.has_non_panic,
    );
    spliced
}

fn is_slice_prop(prop: &str) -> bool {
    matches!(
        prop,
        "buf"
            | "off"
            | "len"
            | rcgjs_object::ptr::BUF
            | rcgjs_object::ptr::OFF
            | rcgjs_object::ptr::LEN
    )
}

fn is_non_null_rt_method(name: &str) -> bool {
    matches!(
        name,
        "sfp"
            | "bstr_bytes"
            | "str_bytes"
            | "slice"
            | "subslice"
            | "unwindow_slice"
            | "scale"
            | "scale_scalar"
            | "unscale"
            | "unscale_scalar"
            | "unscale_pod_scalar"
    ) || name.starts_with("nv_with_cap_")
        || name.starts_with("nv_zeroed_")
        || name.starts_with("nv_from_slice_")
}

fn is_guaranteed_non_null_rhs_in(expr: &Expr, state: &LicmState) -> bool {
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
                    || n.strip_prefix("$rt_").is_some_and(is_non_null_rt_method)
            }
            _ => rt_member(callee).is_some_and(is_non_null_rt_method),
        },
        _ => false,
    }
}

struct UncondPropVisitor<'a> {
    bases: &'a mut HashSet<String>,
    nested: Option<&'a mut HashSet<(String, String)>>,
}

impl Visit for UncondPropVisitor<'_> {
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
                if !matches!(l.as_ref(), Expr::Ident(_)) {
                    self.visit_expr(l);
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

fn collect_unconditional_prop_bases_expr(expr: &Expr, out: &mut HashSet<String>) {
    UncondPropVisitor {
        bases: out,
        nested: None,
    }
    .visit_expr(expr);
}

fn is_hoistable_field_prop(prop: &str) -> bool {
    !is_slice_prop(prop)
        && prop != "length"
        && !prop.is_empty()
        && prop
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
        && !prop.as_bytes()[0].is_ascii_digit()
}

struct PropReadCollector<'a> {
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
                    self.visit_stmts(&c.body);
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
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                if let Some((base, _)) = static_prop_access(lhs.as_ref()) {
                    self.visit_expr(base);
                } else {
                    self.visit_expr(lhs);
                }
                self.visit_expr(rhs);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

fn collect_field_prop_reads_expr(expr: &Expr, out: &mut HashMap<(String, String), usize>) {
    PropReadCollector {
        pred: is_hoistable_field_prop,
        out,
    }
    .visit_expr(expr);
}

fn collect_field_prop_reads_stmts(stmts: &[Stmt], out: &mut HashMap<(String, String), usize>) {
    PropReadCollector {
        pred: is_hoistable_field_prop,
        out,
    }
    .visit_stmts(stmts);
}

fn collect_slice_prop_reads_expr(expr: &Expr, out: &mut HashMap<(String, String), usize>) {
    PropReadCollector {
        pred: is_slice_prop,
        out,
    }
    .visit_expr(expr);
}

fn collect_slice_prop_reads_stmts(stmts: &[Stmt], out: &mut HashMap<(String, String), usize>) {
    PropReadCollector {
        pred: is_slice_prop,
        out,
    }
    .visit_stmts(stmts);
}

/// Propagates straight-line loop-local invariant aliases (`G = $hp_0; an = G.buf, ao = G.len;` ->
/// `an = $hp_0.buf, ao = $hp_0.len;`) so a 2nd-level slice-prop LICM pass sees invariant bases.
fn propagate_loop_slice_aliases_expr(expr: &mut Expr, aliases: &HashMap<String, String>) {
    struct Rewriter<'a>(&'a HashMap<String, String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            match expr {
                Expr::Member(obj, prop) if is_slice_prop(prop) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if let Some(inv) = self.0.get(id) {
                            *id = inv.clone();
                            return;
                        }
                    }
                }
                Expr::Index(obj, key) if matches!(key.as_ref(), Expr::Str(prop) if is_slice_prop(prop)) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if let Some(inv) = self.0.get(id) {
                            *id = inv.clone();
                            return;
                        }
                    }
                }
                _ => {}
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Member(base, _) = lhs.as_mut() {
                        self.visit_expr_mut(base);
                    } else if let Expr::Index(base, key) = lhs.as_mut() {
                        if matches!(key.as_ref(), Expr::Str(_)) {
                            self.visit_expr_mut(base);
                        } else {
                            self.visit_expr_mut(lhs);
                        }
                    } else {
                        self.visit_expr_mut(lhs);
                    }
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    Rewriter(aliases).visit_expr_mut(expr);
}

fn propagate_loop_slice_aliases_assign(
    expr: &mut Expr,
    assigned_in_loop: &HashSet<String>,
    aliases: &mut HashMap<String, String>,
) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                propagate_loop_slice_aliases_assign(item, assigned_in_loop, aliases);
            }
        }
        Expr::Assign(lhs, rhs) => {
            propagate_loop_slice_aliases_expr(rhs, aliases);
            if let Expr::Ident(dst) = lhs.as_ref() {
                let dst = dst.clone();
                aliases.remove(&dst);
                if let Expr::Ident(src) = rhs.as_ref() {
                    if !assigned_in_loop.contains(src) && src != &dst {
                        aliases.insert(dst, src.clone());
                    }
                }
            } else {
                if let Expr::Member(base, _) = lhs.as_mut() {
                    propagate_loop_slice_aliases_expr(base, aliases);
                } else if let Expr::Index(base, key) = lhs.as_mut() {
                    if matches!(key.as_ref(), Expr::Str(_)) {
                        propagate_loop_slice_aliases_expr(base, aliases);
                    } else {
                        propagate_loop_slice_aliases_expr(lhs, aliases);
                    }
                } else {
                    propagate_loop_slice_aliases_expr(lhs, aliases);
                }
                let mut w = HashSet::new();
                collect_written_idents_expr(lhs, &mut w);
                for k in w {
                    aliases.remove(&k);
                }
            }
        }
        other => {
            propagate_loop_slice_aliases_expr(other, aliases);
            let mut w = HashSet::new();
            collect_written_idents_expr(other, &mut w);
            for k in w {
                aliases.remove(&k);
            }
        }
    }
}

fn propagate_loop_slice_aliases_stmts(
    stmts: &mut [Stmt],
    assigned_in_loop: &HashSet<String>,
    aliases: &mut HashMap<String, String>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::ExprStmt(e) => {
                propagate_loop_slice_aliases_assign(e, assigned_in_loop, aliases);
            }
            Stmt::Const(dst, rhs) | Stmt::Let(dst, Some(rhs)) => {
                propagate_loop_slice_aliases_expr(rhs, aliases);
                let dst = dst.clone();
                aliases.remove(&dst);
                if let Expr::Ident(src) = rhs {
                    if !assigned_in_loop.contains(src) && src != &dst {
                        aliases.insert(dst, src.clone());
                    }
                }
            }
            Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                propagate_loop_slice_aliases_expr(e, aliases);
                let mut w = HashSet::new();
                collect_written_idents_expr(e, &mut w);
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::If(c, a, b) => {
                propagate_loop_slice_aliases_expr(c, aliases);
                let mut cw = HashSet::new();
                collect_written_idents_expr(c, &mut cw);
                for k in cw {
                    aliases.remove(&k);
                }
                let mut a_al = aliases.clone();
                propagate_loop_slice_aliases_stmts(a, assigned_in_loop, &mut a_al);
                if let Some(b) = b {
                    let mut b_al = aliases.clone();
                    propagate_loop_slice_aliases_stmts(b, assigned_in_loop, &mut b_al);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(a, &mut w, WriteScanMode::NON_DIVERGING);
                if let Some(b) = b {
                    collect_written_idents_stmts_with(b, &mut w, WriteScanMode::NON_DIVERGING);
                }
                for k in w {
                    aliases.remove(&k);
                }
            }
            Stmt::Block(b) => {
                propagate_loop_slice_aliases_stmts(b, assigned_in_loop, aliases);
            }
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) = inner.as_mut() {
                    let mut b_al = aliases.clone();
                    propagate_loop_slice_aliases_stmts(b, assigned_in_loop, &mut b_al);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(inner.as_ref()),
                    &mut w,
                    WriteScanMode::ALL,
                );
                for k in w {
                    aliases.remove(&k);
                }
            }
            other => {
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(
                    std::slice::from_ref(other),
                    &mut w,
                    WriteScanMode::NON_DIVERGING,
                );
                for k in w {
                    aliases.remove(&k);
                }
            }
        }
    }
}

/// Collects object identifiers whose property is unconditionally evaluated before any possible
/// exception, short-circuit, or side effect when `expr` begins executing. Returns `true` iff
/// evaluating `expr` completed without any possible exception or short-circuit.
fn collect_first_eval_prop_bases_expr(
    expr: &Expr,
    local_names: &HashSet<String>,
    out: &mut HashSet<String>,
) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Ident(id) => local_names.contains(id),
        Expr::Member(obj, _) => {
            if !collect_first_eval_prop_bases_expr(obj, local_names, out) {
                return false;
            }
            if let Expr::Ident(id) = obj.as_ref() {
                if local_names.contains(id) {
                    if out.contains(id) {
                        return true;
                    }
                    out.insert(id.clone());
                }
            }
            false
        }
        Expr::Index(obj, idx) => {
            if !collect_first_eval_prop_bases_expr(obj, local_names, out) {
                return false;
            }
            if matches!(idx.as_ref(), Expr::Str(_)) {
                if let Expr::Ident(id) = obj.as_ref() {
                    if local_names.contains(id) {
                        if out.contains(id) {
                            return true;
                        }
                        out.insert(id.clone());
                    }
                }
                return false;
            }
            collect_first_eval_prop_bases_expr(idx, local_names, out);
            false
        }
        Expr::Unary(_, inner) => collect_first_eval_prop_bases_expr(inner, local_names, out),
        Expr::Binary(op, l, r) => {
            if !collect_first_eval_prop_bases_expr(l, local_names, out) {
                return false;
            }
            if matches!(op, BinOp::And | BinOp::Or) {
                return false;
            }
            collect_first_eval_prop_bases_expr(r, local_names, out)
        }
        Expr::Assign(lhs, rhs) if matches!(lhs.as_ref(), Expr::Ident(id) if local_names.contains(id)) => {
            collect_first_eval_prop_bases_expr(rhs, local_names, out)
        }
        Expr::Seq(items) => {
            for item in items {
                if !collect_first_eval_prop_bases_expr(item, local_names, out) {
                    return false;
                }
            }
            true
        }
        Expr::Call(callee, _) => {
            collect_first_eval_prop_bases_expr(callee, local_names, out);
            false
        }
        _ => false,
    }
}

fn extract_iter0_guard_and_bases(stmt: &Stmt) -> Option<(Expr, HashSet<String>)> {
    let lp = stmt.as_loop()?;
    let (guard, body0): (Expr, &[Stmt]) = if let Some(c) = lp.cond {
        if expr_has_side_effect(c) {
            return None;
        }
        (c.clone(), lp.body)
    } else {
        match lp.body {
            [Stmt::If(c, then_b, Some(else_b))]
                if !expr_has_side_effect(c) && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (c.clone(), then_b.as_slice())
            }
            [Stmt::ExprStmt(Expr::Assign(fl, fr)), Stmt::If(Expr::Ident(fu), then_b, Some(else_b))]
                if matches!(fl.as_ref(), Expr::Ident(fn_) if fn_ == fu)
                    && !expr_has_side_effect(fr)
                    && stmts_definitely_exit_loop(else_b, lp.label) =>
            {
                (fr.as_ref().clone(), then_b.as_slice())
            }
            [Stmt::If(c, exit_b, None), rest @ ..]
                if !rest.is_empty()
                    && !expr_has_side_effect(c)
                    && stmts_definitely_exit_loop(exit_b, lp.label) =>
            {
                (negate_bool_expr(c), rest)
            }
            _ => return None,
        }
    };
    let mut bases = HashSet::new();
    for s in body0 {
        match s {
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e))
                if !expr_has_non_panic_call(e) =>
            {
                collect_unconditional_prop_bases_expr(e, &mut bases);
            }
            Stmt::If(cond, then_b, None)
                if stmts_definitely_diverge(then_b) && !expr_has_non_panic_call(cond) =>
            {
                collect_unconditional_prop_bases_expr(cond, &mut bases);
                break;
            }
            Stmt::If(cond, _, _) if !expr_has_non_panic_call(cond) => {
                collect_unconditional_prop_bases_expr(cond, &mut bases);
                break;
            }
            _ => break,
        }
    }
    (!bases.is_empty()).then_some((guard, bases))
}

fn is_fresh_unaliased_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Object(_) | Expr::Array(_) | Expr::New(..) => true,
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => n.strip_prefix("$rt_").is_some_and(is_non_null_rt_method),
            _ => rt_member(callee).is_some_and(is_non_null_rt_method),
        },
        _ => false,
    }
}

fn collect_escaped_idents_stmts(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
    escaped: &mut HashSet<String>,
) {
    struct EscapedCollector<'a> {
        escaped: &'a mut HashSet<String>,
        fresh_defs: HashSet<String>,
        non_fresh_defs: HashSet<String>,
    }
    impl EscapedCollector<'_> {
        fn record_def(&mut self, dst: &str, rhs: &Expr) {
            if is_fresh_unaliased_rhs(rhs) {
                self.fresh_defs.insert(dst.to_owned());
            } else {
                self.non_fresh_defs.insert(dst.to_owned());
            }
        }
    }
    impl Visit for EscapedCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.record_def(n, rhs);
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.record_def(n, rhs);
                            self.visit_expr(rhs);
                        }
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Some((Expr::Ident(_), prop)) = static_prop_access(expr) {
                if is_slice_prop(prop) {
                    return;
                }
            }
            match expr {
                Expr::Ident(id) => {
                    self.escaped.insert(id.clone());
                }
                Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
                    if let Expr::Ident(dst) = l.as_ref() {
                        self.record_def(dst, r);
                    } else {
                        self.visit_expr(l);
                    }
                    if !matches!(static_prop_access(r.as_ref()), Some((Expr::Ident(_), p)) if is_slice_prop(p))
                    {
                        self.visit_expr(r);
                    }
                }
                Expr::Call(c, args) | Expr::New(c, args) => {
                    if !is_panic_callee(c) {
                        self.visit_expr(c);
                        for a in args {
                            self.visit_expr(a);
                        }
                    }
                }
                Expr::Arrow(params, ArrowBody::Expr(body)) => {
                    let mut inner = HashSet::new();
                    let mut sub = EscapedCollector {
                        escaped: &mut inner,
                        fresh_defs: HashSet::new(),
                        non_fresh_defs: HashSet::new(),
                    };
                    sub.visit_expr(body);
                    for id in inner {
                        if !params.iter().any(|p| p == &id) {
                            self.escaped.insert(id);
                        }
                    }
                }
                Expr::Arrow(_, ArrowBody::Block(_)) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut collector = EscapedCollector {
        escaped,
        fresh_defs: HashSet::new(),
        non_fresh_defs: HashSet::new(),
    };
    collector.visit_stmts(stmts);
    // Any local that is never initialized from a fresh allocation (e.g. a function parameter) or
    // is ever assigned a non-fresh expression (e.g. `b = a.entries`, `b = arr[i]`, `b = helper()`)
    // may already alias another reference to the same JS object at birth.
    for id in local_names {
        if !collector.fresh_defs.contains(id) || collector.non_fresh_defs.contains(id) {
            collector.escaped.insert(id.clone());
        }
    }
}

struct PropWriteCollector<'a>(&'a mut HashSet<(String, String)>);
impl Visit for PropWriteCollector<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt(self, stmt);
        }
    }
    fn visit_expr(&mut self, expr: &Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
            match lhs.as_ref() {
                Expr::Member(obj, prop) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        self.0.insert((id.clone(), prop.clone()));
                    }
                }
                Expr::Index(obj, key) => {
                    if let (Expr::Ident(id), Expr::Str(prop)) = (obj.as_ref(), key.as_ref()) {
                        self.0.insert((id.clone(), prop.clone()));
                    }
                }
                _ => {}
            }
        }
        jsast::walk_expr(self, expr);
    }
}

fn collect_prop_writes_expr(expr: &Expr, out: &mut HashSet<(String, String)>) {
    PropWriteCollector(out).visit_expr(expr);
}

fn collect_prop_writes_stmts(stmts: &[Stmt], out: &mut HashSet<(String, String)>) {
    PropWriteCollector(out).visit_stmts(stmts);
}

fn replace_hoisted_props_stmt(stmt: &mut Stmt, subst: &HashMap<(String, String), String>) {
    struct Rewriter<'a>(&'a HashMap<(String, String), String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Some((Expr::Ident(id), prop)) = static_prop_access(expr) {
                if let Some(tmp) = self.0.get(&(id.clone(), prop.to_owned())) {
                    *expr = Expr::Ident(tmp.clone());
                    return;
                }
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Member(base, _) = lhs.as_mut() {
                        self.visit_expr_mut(base);
                    } else if let Expr::Index(base, key) = lhs.as_mut() {
                        if matches!(key.as_ref(), Expr::Str(_)) {
                            self.visit_expr_mut(base);
                        } else {
                            self.visit_expr_mut(lhs);
                        }
                    } else {
                        self.visit_expr_mut(lhs);
                    }
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_expr_mut(self, expr),
            }
        }
    }
    Rewriter(subst).visit_stmt_mut(stmt);
}

// =================================================================================================
// Clean `bstr_bytes` Slice-Wrapper Elision & Speculative Hot-Path Statement Sinking
// (`serde_json::serialize_str` / `split_at` + `split_first` hot loops)
// =================================================================================================

fn flatten_seq_expr_into(expr: Expr, out: &mut Vec<Stmt>) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                flatten_seq_expr_into(item, out);
            }
        }
        other => out.push(Stmt::ExprStmt(other)),
    }
}

fn split_seq_stmts_in_block(block: &mut Vec<Stmt>) {
    let mut i = 0;
    while i < block.len() {
        if matches!(&block[i], Stmt::ExprStmt(Expr::Seq(_))) {
            let Stmt::ExprStmt(seq_expr) = block.remove(i) else {
                unreachable!()
            };
            let mut expanded = Vec::new();
            flatten_seq_expr_into(seq_expr, &mut expanded);
            let n = expanded.len();
            block.splice(i..i, expanded);
            i += n;
            continue;
        }
        match &mut block[i] {
            Stmt::If(_, a, b) => {
                split_seq_stmts_in_block(a);
                if let Some(eb) = b {
                    split_seq_stmts_in_block(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                split_seq_stmts_in_block(b);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    split_seq_stmts_in_block(b);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    split_seq_stmts_in_block(&mut c.body);
                }
            }
            _ => {}
        }
        i += 1;
    }
}

fn match_slice_obj_fields(expr: &Expr) -> Option<(&Expr, &Expr, Option<&Expr>)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() < 2 || entries.len() > 4 {
        return None;
    }
    let mut buf = None;
    let mut off = None;
    let mut len = None;
    for (k, v) in entries {
        if k == rcgjs_object::ptr::BUF {
            buf = Some(v);
        } else if k == rcgjs_object::ptr::OFF {
            off = Some(v);
        } else if k == rcgjs_object::ptr::LEN {
            len = Some(v);
        } else if k != rcgjs_object::ptr::SCALE {
            return None;
        }
    }
    Some((buf?, off?, len))
}

fn is_bstr_bytes_call(expr: &Expr) -> bool {
    matches!(rt_call(expr), Some(("bstr_bytes" | "bstr_bytes_const", _)))
}

/// Checks if `expr` is a clean slice expression given currently known `clean_slices` and
/// `clean_bufs` sets.
fn is_clean_slice_expr(
    expr: &Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
) -> bool {
    if is_bstr_bytes_call(expr) {
        return true;
    }
    if let Expr::Ident(id) = expr {
        return clean_slices.contains(id);
    }
    if let Some((buf, _, _)) = match_slice_obj_fields(expr) {
        return is_clean_buf_expr(buf, clean_slices, clean_bufs);
    }
    if let Expr::Cond(_, t, e) = expr {
        return is_clean_slice_expr(t, clean_slices, clean_bufs)
            && is_clean_slice_expr(e, clean_slices, clean_bufs);
    }
    if let Some((method, args)) = rt_call(expr) {
        if matches!(method, "sfp" | "slice_from_parts") && args.len() >= 2 {
            // `slice_from_parts(p, len, 1)` or `sfp(p, len)`: clean if `p` is clean and byte arg
            // is absent or `1` (u8 byte slice).
            let byte_ok = args.len() == 2 || exact_u32(&args[2]) == Some(1);
            return byte_ok && is_clean_slice_expr(&args[0], clean_slices, clean_bufs);
        }
        if method == "byte_slice_ref" && args.len() == 1 {
            return is_clean_slice_expr(&args[0], clean_slices, clean_bufs);
        }
    }
    false
}

fn is_clean_buf_expr(
    expr: &Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => clean_bufs.contains(id),
        Expr::Member(obj, prop) if prop == rcgjs_object::ptr::BUF => {
            is_clean_slice_expr(obj, clean_slices, clean_bufs)
        }
        _ => false,
    }
}

/// Identifies local slice variables rooted at `__rt.bstr_bytes` / `__rt.bstr_bytes_const` whose
/// underlying `$b` buffer is guaranteed to be a plain `Uint8Array` (never a scaled pointer, wide
/// byte view, dangling address, or freed heap block), then simplifies `__rt.slice_from_parts(..., 1)`,
/// `__rt.sfp(...)`, and `__rt.byte_slice_ref(...)` inside loops into direct object literals and
/// scalarizes immediate `.$b`/`$o`/`$l` field reads on those literals.
fn simplify_clean_bstr_slice_ops(stmts: &mut [Stmt], local_names: &HashSet<String>) {
    // Quick bail if the function never calls `bstr_bytes`/`bstr_bytes_const`.
    let mut has_bstr_bytes = false;
    struct BstrCheck<'a>(&'a mut bool);
    impl Visit for BstrCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !*self.0 && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if *self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if is_bstr_bytes_call(expr) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    BstrCheck(&mut has_bstr_bytes).visit_stmts(stmts);
    if !has_bstr_bytes {
        return;
    }

    // Flatten top-level `Expr::Seq` statements inside loops first so `A = ..., B = ...;` and
    // `(ax = O, ay = Q), C = ...;` are clean individual statements.
    for stmt in stmts.iter_mut() {
        if let Some(lp) = stmt.as_loop_mut() {
            split_seq_stmts_in_block(lp.body);
        } else {
            struct LoopSplitter;
            impl VisitMut for LoopSplitter {
                fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                    if matches!(s, Stmt::FunctionDecl { .. }) {
                        return;
                    }
                    if let Some(lp) = s.as_loop_mut() {
                        split_seq_stmts_in_block(lp.body);
                        return;
                    }
                    jsast::walk_stmt_mut(self, s);
                }
                fn visit_expr_mut(&mut self, _: &mut Expr) {}
            }
            LoopSplitter.visit_stmt_mut(stmt);
        }
    }

    // Collect every assignment to every local variable across the function and track any property
    // mutations (`x.$b = ...`, `x.$s = ...`).
    let mut writes: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut prop_mutated: HashSet<String> = HashSet::new();
    struct WriteScan<'a> {
        writes: &'a mut HashMap<String, Vec<Expr>>,
        prop_mutated: &'a mut HashSet<String>,
    }
    impl Visit for WriteScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => return,
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.writes.entry(n.clone()).or_default().push(rhs.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.writes.entry(n.clone()).or_default().push(rhs.clone());
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Assign(lhs, rhs) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        self.writes
                            .entry(n.clone())
                            .or_default()
                            .push(rhs.as_ref().clone());
                    } else if let Expr::Member(obj, _) = lhs.as_ref() {
                        if let Expr::Ident(n) = obj.as_ref() {
                            self.prop_mutated.insert(n.clone());
                        }
                    }
                }
                Expr::CompoundAssign(_, lhs, _) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        self.prop_mutated.insert(n.clone());
                    } else if let Expr::Member(obj, _) = lhs.as_ref() {
                        if let Expr::Ident(n) = obj.as_ref() {
                            self.prop_mutated.insert(n.clone());
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    WriteScan {
        writes: &mut writes,
        prop_mutated: &mut prop_mutated,
    }
    .visit_stmts(stmts);

    // Greatest fixed point: keep only locals in `local_names` (not prop-mutated) whose EVERY
    // assignment is a clean slice or clean buffer expression.
    let mut clean_slices: HashSet<String> = writes
        .keys()
        .filter(|k| local_names.contains(*k) && !prop_mutated.contains(*k))
        .cloned()
        .collect();
    let mut clean_bufs: HashSet<String> = clean_slices.clone();
    loop {
        let next_slices: HashSet<String> = clean_slices
            .iter()
            .filter(|k| {
                writes.get(*k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_slice_expr(e, &clean_slices, &clean_bufs))
                })
            })
            .cloned()
            .collect();
        let next_bufs: HashSet<String> = clean_bufs
            .iter()
            .filter(|k| {
                writes.get(*k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_buf_expr(e, &next_slices, &clean_bufs))
                })
            })
            .cloned()
            .collect();
        let changed =
            next_slices.len() != clean_slices.len() || next_bufs.len() != clean_bufs.len();
        clean_slices = next_slices;
        clean_bufs = next_bufs;
        if !changed {
            break;
        }
    }

    // Least-fixed-point reachability check: ensure every surviving clean slice/buf is actually
    // rooted at a `bstr_bytes` / `bstr_bytes_const` call (ruling out self-referential empty cycles).
    let mut rooted_slices: HashSet<String> = HashSet::new();
    let mut rooted_bufs: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for k in &clean_slices {
            if !rooted_slices.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_slice_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_slices.insert(k.clone());
                grew = true;
            }
        }
        for k in &clean_bufs {
            if !rooted_bufs.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_buf_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_bufs.insert(k.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    clean_slices.retain(|k| rooted_slices.contains(k));
    clean_bufs.retain(|k| rooted_bufs.contains(k));
    if clean_slices.is_empty() {
        return;
    }

    // Rewrite clean `slice_from_parts`/`sfp`/`byte_slice_ref` calls and scalarize immediate
    // slice-object field reads inside loops.
    struct LoopCleanRewriter<'a> {
        clean_slices: &'a HashSet<String>,
        clean_bufs: &'a HashSet<String>,
    }
    impl VisitMut for LoopCleanRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                let mut fields: HashMap<String, (Expr, Expr, Option<Expr>)> = HashMap::new();
                simplify_clean_slice_block(
                    lp.body,
                    self.clean_slices,
                    self.clean_bufs,
                    &mut fields,
                );
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    LoopCleanRewriter {
        clean_slices: &clean_slices,
        clean_bufs: &clean_bufs,
    }
    .visit_stmts_mut(stmts);
}

fn is_cheap_slice_field_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) => true,
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            matches!(l.as_ref(), Expr::Ident(_) | Expr::Num(_))
                && matches!(r.as_ref(), Expr::Ident(_) | Expr::Num(_))
        }
        Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
            is_cheap_slice_field_expr(l)
        }
        _ => false,
    }
}

fn resolve_clean_ptr_parts(
    ptr: &Expr,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) -> Option<(Expr, Expr)> {
    match ptr {
        Expr::Ident(id) => {
            if let Some((b, o, _)) = fields.get(id) {
                return Some((b.clone(), o.clone()));
            }
            Some((
                jsast::member(jsast::id(id), rcgjs_object::ptr::BUF),
                jsast::member(jsast::id(id), rcgjs_object::ptr::OFF),
            ))
        }
        Expr::Cond(cond, t, e) => {
            let zero_var = match cond.as_ref() {
                Expr::Binary(BinOp::StrictEq, l, r) if exact_u32(r) == Some(0) => Some(l.as_ref()),
                Expr::Binary(BinOp::StrictEq, l, r) if exact_u32(l) == Some(0) => Some(r.as_ref()),
                _ => None,
            }?;
            let (bt, ot) = resolve_clean_ptr_parts(t, fields)?;
            let (be, oe) = resolve_clean_ptr_parts(e, fields)?;
            if bt != be {
                return None;
            }
            // `d === 0 ? { $b: ao, $o: aq } : { $b: ao, $o: aq + d }` -> `(ao, aq + d)`.
            let matches_add = matches!(
                &oe,
                Expr::Binary(BinOp::Add, l, r)
                    if (l.as_ref() == &ot && r.as_ref() == zero_var)
                        || (r.as_ref() == &ot && l.as_ref() == zero_var)
            );
            if matches_add {
                Some((be, oe))
            } else {
                None
            }
        }
        other => {
            let (b, o, _) = match_slice_obj_fields(other)?;
            let mut b_res = b.clone();
            let mut o_res = o.clone();
            subst_slice_fields_expr(&mut b_res, fields);
            subst_slice_fields_expr(&mut o_res, fields);
            Some((b_res, o_res))
        }
    }
}

fn subst_slice_fields_expr(expr: &mut Expr, fields: &HashMap<String, (Expr, Expr, Option<Expr>)>) {
    struct Sub<'a>(&'a HashMap<String, (Expr, Expr, Option<Expr>)>);
    impl VisitMut for Sub<'_> {
        fn visit_expr_mut(&mut self, e: &mut Expr) {
            if matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Member(obj, prop) = e {
                if let Expr::Ident(id) = obj.as_ref() {
                    if let Some((b, o, l)) = self.0.get(id) {
                        if prop == rcgjs_object::ptr::BUF && is_cheap_slice_field_expr(b) {
                            *e = b.clone();
                            return;
                        }
                        if prop == rcgjs_object::ptr::OFF && is_cheap_slice_field_expr(o) {
                            *e = o.clone();
                            return;
                        }
                        if prop == rcgjs_object::ptr::LEN {
                            if let Some(len_e) = l {
                                if is_cheap_slice_field_expr(len_e) {
                                    *e = len_e.clone();
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, e);
        }
    }
    Sub(fields).visit_expr_mut(expr);
}

fn simplify_clean_slice_expr(
    expr: &mut Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    // 1. Simplify `__rt.byte_slice_ref(x)` -> `x` when `x` is clean.
    if let Some(("byte_slice_ref", args)) = rt_call(expr) {
        if args.len() == 1 && is_clean_slice_expr(&args[0], clean_slices, clean_bufs) {
            let mut inner = args[0].clone();
            simplify_clean_slice_expr(&mut inner, clean_slices, clean_bufs, fields);
            *expr = inner;
            return;
        }
    }
    // 2. Simplify `__rt.slice_from_parts(p, len, 1)` / `__rt.sfp(p, len)` -> `{ $b, $o, $l }`.
    if let Some((method, args)) = rt_call(expr) {
        let byte_ok = (method == "sfp" && args.len() == 2)
            || (method == "slice_from_parts"
                && (args.len() == 2 || (args.len() == 3 && exact_u32(&args[2]) == Some(1))));
        if byte_ok && is_clean_slice_expr(&args[0], clean_slices, clean_bufs) {
            if let Some((b, o)) = resolve_clean_ptr_parts(&args[0], fields) {
                let mut len = args[1].clone();
                subst_slice_fields_expr(&mut len, fields);
                *expr = jsast::object_of(vec![
                    (rcgjs_object::ptr::BUF, b),
                    (rcgjs_object::ptr::OFF, o),
                    (rcgjs_object::ptr::LEN, len),
                ]);
                return;
            }
        }
    }
    // 3. Substitute tracked object-literal slice fields (`h.$b`, `u.$o`, `B.$l`, `C.$b`).
    subst_slice_fields_expr(expr, fields);
}

fn invalidate_slice_fields(
    fields: &mut HashMap<String, (Expr, Expr, Option<Expr>)>,
    written: &str,
) {
    fields.remove(written);
    fields.retain(|_, (b, o, l)| {
        !expr_reads_ident(b, written)
            && !expr_reads_ident(o, written)
            && l.as_ref().is_none_or(|e| !expr_reads_ident(e, written))
    });
}

fn simplify_clean_slice_block(
    stmts: &mut [Stmt],
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
    fields: &mut HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
                if let Expr::Ident(dst) = lhs.as_ref() {
                    let dst = dst.clone();
                    let new_entry = match_slice_obj_fields(rhs).and_then(|(b, o, l)| {
                        (!expr_has_side_effect(b)
                            && !expr_has_side_effect(o)
                            && l.is_none_or(|e| !expr_has_side_effect(e))
                            && !expr_reads_ident(b, &dst)
                            && !expr_reads_ident(o, &dst)
                            && l.is_none_or(|e| !expr_reads_ident(e, &dst)))
                        .then(|| (b.clone(), o.clone(), l.cloned()))
                    });
                    if expr_has_non_panic_call(rhs) {
                        fields.clear();
                    }
                    invalidate_slice_fields(fields, &dst);
                    if let Some(entry) = new_entry {
                        fields.insert(dst, entry);
                    }
                } else {
                    subst_slice_fields_expr(lhs, fields);
                    fields.clear();
                }
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
                let n = n.clone();
                let new_entry = match_slice_obj_fields(rhs).and_then(|(b, o, l)| {
                    (!expr_has_side_effect(b)
                        && !expr_has_side_effect(o)
                        && l.is_none_or(|e| !expr_has_side_effect(e))
                        && !expr_reads_ident(b, &n)
                        && !expr_reads_ident(o, &n)
                        && l.is_none_or(|e| !expr_reads_ident(e, &n)))
                    .then(|| (b.clone(), o.clone(), l.cloned()))
                });
                if expr_has_non_panic_call(rhs) {
                    fields.clear();
                }
                invalidate_slice_fields(fields, &n);
                if let Some(entry) = new_entry {
                    fields.insert(n, entry);
                }
            }
            Stmt::If(c, then_b, else_b) => {
                subst_slice_fields_expr(c, fields);
                let mut t_fields = fields.clone();
                simplify_clean_slice_block(then_b, clean_slices, clean_bufs, &mut t_fields);
                if let Some(eb) = else_b {
                    let mut e_fields = fields.clone();
                    simplify_clean_slice_block(eb, clean_slices, clean_bufs, &mut e_fields);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(then_b, &mut w, WriteScanMode::ALL);
                if let Some(eb) = else_b {
                    collect_written_idents_stmts_with(eb, &mut w, WriteScanMode::ALL);
                }
                if stmts_have_non_panic_call(then_b)
                    || else_b.as_deref().is_some_and(stmts_have_non_panic_call)
                {
                    fields.clear();
                } else {
                    for id in w {
                        invalidate_slice_fields(fields, &id);
                    }
                }
            }
            Stmt::Block(b) => simplify_clean_slice_block(b, clean_slices, clean_bufs, fields),
            Stmt::Labeled(_, inner) => {
                simplify_clean_slice_block(
                    std::slice::from_mut(inner.as_mut()),
                    clean_slices,
                    clean_bufs,
                    fields,
                );
            }
            Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                fields.clear();
                let mut inner_fields = HashMap::new();
                simplify_clean_slice_block(b, clean_slices, clean_bufs, &mut inner_fields);
            }
            Stmt::ExprStmt(e) => {
                subst_slice_fields_expr(e, fields);
                if expr_has_non_panic_call(e) {
                    fields.clear();
                }
            }
            _ => {
                fields.clear();
            }
        }
    }
}

/// Checks if `expr` is completely pure and non-throwing to sink into a branch (assuming no
/// referenced local or object property is mutated across the intervening statements).
fn is_sinkable_pure_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Unary(_, inner) => is_sinkable_pure_rhs(inner),
        Expr::Binary(_, l, r) => is_sinkable_pure_rhs(l) && is_sinkable_pure_rhs(r),
        Expr::Cond(c, t, e) => {
            is_sinkable_pure_rhs(c) && is_sinkable_pure_rhs(t) && is_sinkable_pure_rhs(e)
        }
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_sinkable_pure_rhs(v)),
        Expr::Array(items) => items.iter().all(is_sinkable_pure_rhs),
        // Member read on a pure base (`u.$b`, `C.$o`, `e.$l`) is pure when the base is non-null
        // (verified by caller or same-block def).
        Expr::Member(obj, prop) => {
            matches!(
                prop.as_str(),
                rcgjs_object::ptr::BUF
                    | rcgjs_object::ptr::OFF
                    | rcgjs_object::ptr::LEN
                    | "buf"
                    | "len"
                    | "length"
            ) && is_sinkable_pure_rhs(obj)
        }
        _ => false,
    }
}

fn expr_reads_any_member_or_index(expr: &Expr) -> bool {
    let mut hit = false;
    struct Check<'a>(&'a mut bool);
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.0 || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if matches!(e, Expr::Member(..) | Expr::Index(..)) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, e);
        }
    }
    Check(&mut hit).visit_expr(expr);
    hit
}

fn expr_reads_any_in(expr: &Expr, set: &HashSet<String>) -> bool {
    let mut hit = false;
    struct Check<'a> {
        set: &'a HashSet<String>,
        hit: &'a mut bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Ident(id) = e {
                if self.set.contains(id) {
                    *self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    Check { set, hit: &mut hit }.visit_expr(expr);
    hit
}

/// Returns `true` when `expr` reads any non-local identifier (module-scope globals such as
/// `$__mires_i64_hi`, flat-ABI spill registers `$r1..$rN`, or mutable `static` bindings) that
/// an intervening function call could overwrite.
fn expr_reads_non_local_ident(expr: &Expr, local_names: &HashSet<String>) -> bool {
    let mut hit = false;
    struct Check<'a> {
        local_names: &'a HashSet<String>,
        hit: &'a mut bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Ident(id) = e {
                if !self.local_names.contains(id)
                    && !matches!(
                        id.as_str(),
                        "undefined"
                            | "NaN"
                            | "Infinity"
                            | "Math"
                            | "Number"
                            | "BigInt"
                            | "Object"
                            | "Array"
                            | "String"
                            | "Boolean"
                            | "Symbol"
                            | "Uint8Array"
                            | "Int8Array"
                            | "Uint16Array"
                            | "Int16Array"
                            | "Uint32Array"
                            | "Int32Array"
                            | "Float32Array"
                            | "Float64Array"
                            | "BigInt64Array"
                            | "BigUint64Array"
                            | "DataView"
                            | "ArrayBuffer"
                            | "__rt"
                    )
                {
                    *self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    Check {
        local_names,
        hit: &mut hit,
    }
    .visit_expr(expr);
    hit
}

fn stmts_have_any_call(stmts: &[Stmt]) -> bool {
    let mut hit = false;
    struct Scan<'a>(&'a mut bool);
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, s: &Stmt) {
            if !*self.0 && !matches!(s, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if *self.0 || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if matches!(e, Expr::Call(..) | Expr::New(..)) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, e);
        }
    }
    Scan(&mut hit).visit_stmts(stmts);
    hit
}

fn expr_has_any_call(expr: &Expr) -> bool {
    let mut hit = false;
    struct Scan<'a>(&'a mut bool);
    impl Visit for Scan<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.0 || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if matches!(e, Expr::Call(..) | Expr::New(..)) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, e);
        }
    }
    Scan(&mut hit).visit_expr(expr);
    hit
}

/// Checks whether a speculative `__rt.slice_from_parts`/`__rt.sfp`/`__rt.byte_slice_ref` call is
/// dominated in side-effects by another call of the same kind in `between` on the same buffer.
fn is_sinkable_speculative_slice_call(rhs: &Expr, between: &[Stmt]) -> bool {
    let Some((method, args)) = rt_call(rhs) else {
        return false;
    };
    if !matches!(method, "slice_from_parts" | "sfp" | "byte_slice_ref") {
        return false;
    }
    if !args.iter().all(is_sinkable_pure_rhs) {
        return false;
    }
    // Check that `between` contains another `slice_from_parts`/`sfp`/`byte_slice_ref` call
    // (which validates any `$s` / `_blk_get` / `_view_sym` invariant on the buffer) without any
    // non-slice side-effecting call.
    let mut has_matching_call = false;
    let mut has_other_call = false;
    struct CallScan<'a> {
        want_method: &'a str,
        has_matching: &'a mut bool,
        has_other: &'a mut bool,
    }
    impl Visit for CallScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(..) = expr {
                if let Some((m, _)) = rt_call(expr) {
                    if m == self.want_method
                        || (matches!(self.want_method, "slice_from_parts" | "sfp")
                            && matches!(m, "slice_from_parts" | "sfp"))
                    {
                        *self.has_matching = true;
                    } else if !matches!(m, "slice_from_parts" | "sfp" | "byte_slice_ref") {
                        *self.has_other = true;
                    }
                } else {
                    *self.has_other = true;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    CallScan {
        want_method: method,
        has_matching: &mut has_matching_call,
        has_other: &mut has_other_call,
    }
    .visit_stmts(between);
    has_matching_call && !has_other_call
}

/// Sinks dead-on-hot-path speculative pure definitions and slice wrapper allocations (`split_at`,
/// `split_first`) inside loop bodies into the single `if`/`else` arm that actually consumes them,
/// and prunes newly-dead zero-read pure local assignments.
fn sink_speculative_loop_stmts(stmts: &mut [Stmt], local_names: &HashSet<String>) {
    // First ensure `Expr::Seq` statements inside loops are split so `A = ..., B = ...;` can sink
    // `A` independently of `B`.
    struct SeqSplit;
    impl VisitMut for SeqSplit {
        fn visit_stmt_mut(&mut self, s: &mut Stmt) {
            if matches!(s, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = s.as_loop_mut() {
                split_seq_stmts_in_block(lp.body);
                return;
            }
            jsast::walk_stmt_mut(self, s);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    SeqSplit.visit_stmts_mut(stmts);

    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return;
    }
    let usage = rw.usage;

    struct LoopSinker<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, super::super::ast_util::LocalRwUsage>,
    }
    impl VisitMut for LoopSinker<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                sink_in_loop_block(lp.body, self.local_names, self.usage);
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    LoopSinker {
        local_names,
        usage: &usage,
    }
    .visit_stmts_mut(stmts);

    // Final dead-pure-local sweep inside loops (cleaning up object literals like `h`, `v`, `B`
    // whose field reads were scalarized above and now have 0 remaining reads).
    let rw2 = scan_local_rw_usage(stmts, Some(local_names));
    if rw2.has_raw {
        return;
    }
    struct DeadPureSweep<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, super::super::ast_util::LocalRwUsage>,
    }
    impl DeadPureSweep<'_> {
        fn prune_block(&self, block: &mut Vec<Stmt>) {
            block.retain(|s| {
                if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = s {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        if self.local_names.contains(dst)
                            && is_sinkable_pure_rhs(rhs)
                            && !expr_reads_any_member_or_index(rhs)
                            && self
                                .usage
                                .get(dst)
                                .is_some_and(|u| u.reads == 0 && !u.in_closure && !u.shadowed)
                        {
                            return false;
                        }
                    }
                }
                true
            });
            for s in block.iter_mut() {
                match s {
                    Stmt::If(_, a, b) => {
                        self.prune_block(a);
                        if let Some(eb) = b {
                            self.prune_block(eb);
                        }
                    }
                    Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                        self.prune_block(b);
                    }
                    Stmt::Labeled(_, inner) => match inner.as_mut() {
                        Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                            self.prune_block(b);
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }
    impl VisitMut for DeadPureSweep<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                self.prune_block(lp.body);
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    DeadPureSweep {
        local_names,
        usage: &rw2.usage,
    }
    .visit_stmts_mut(stmts);
}

fn sink_in_loop_block(
    block: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, super::super::ast_util::LocalRwUsage>,
) {
    let mut i = 0usize;
    while i < block.len() {
        if matches!(&block[i], Stmt::If(_, _, Some(_))) && i > 0 {
            // Walk backwards from `i - 1` down to `0`, sinking any pure or dominated slice-wrapper
            // local definition whose ONLY reads in the entire function live inside one arm.
            let mut sunk_then_rev: Vec<Stmt> = Vec::new();
            let mut sunk_else_rev: Vec<Stmt> = Vec::new();
            let mut removed_indices: Vec<usize> = Vec::new();
            let mut kept_between: Vec<usize> = Vec::new();

            let (cond_clone, then_clone, else_clone) = match &block[i] {
                Stmt::If(c, t, Some(e)) => (c.clone(), t.clone(), e.clone()),
                _ => unreachable!(),
            };
            // Mutable working copies of arms so transitive chains (e.g. `az = C.$b` sunk first,
            // then `C = ...` becomes single-arm-only!) cascade in a single backwards pass.
            let mut then_work = then_clone;
            let mut else_work = else_clone;

            let mut k = i;
            while k > 0 {
                k -= 1;
                let sink_decision = (|| -> Option<bool> {
                    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &block[k] else {
                        return None;
                    };
                    let Expr::Ident(dst) = lhs.as_ref() else {
                        return None;
                    };
                    if !local_names.contains(dst) {
                        return None;
                    }
                    let u = usage.get(dst)?;
                    if u.in_closure || u.shadowed || u.reads == 0 {
                        return None;
                    }
                    // Every read of `dst` across the entire function must sit strictly inside ONE
                    // arm (`then_work` OR `else_work`) and NOT in `cond` or `kept_between`.
                    let reads_then = count_ident_reads_stmts(&then_work, dst);
                    let reads_else = count_ident_reads_stmts(&else_work, dst);
                    let target_is_then = if reads_then == u.reads && reads_else == 0 {
                        true
                    } else if reads_else == u.reads && reads_then == 0 {
                        false
                    } else {
                        return None;
                    };
                    // Also check `dst` is not read by `cond` or any kept statement between `k` and `i`.
                    if expr_reads_ident(&cond_clone, dst) {
                        return None;
                    }
                    let between: Vec<Stmt> = kept_between
                        .iter()
                        .rev()
                        .map(|&idx| block[idx].clone())
                        .collect();
                    if stmts_read_ident_local(&between, dst) {
                        return None;
                    }
                    let pure = is_sinkable_pure_rhs(rhs);
                    let dom_slice = !pure && is_sinkable_speculative_slice_call(rhs, &between);
                    if !pure && !dom_slice {
                        return None;
                    }
                    // Ensure neither `dst` itself (WAW hazard: e.g. `had_errors = false` sunk past
                    // an inner loop setting `had_errors = true`) nor any operand read by `rhs` is
                    // overwritten in `between` or `cond`.
                    let mut written_between = HashSet::new();
                    collect_written_idents_stmts_with(
                        &between,
                        &mut written_between,
                        WriteScanMode::ALL,
                    );
                    collect_written_idents_expr(&cond_clone, &mut written_between);
                    if written_between.contains(dst) || expr_reads_any_in(rhs, &written_between) {
                        return None;
                    }
                    if expr_reads_non_local_ident(rhs, local_names)
                        && (stmts_have_any_call(&between) || expr_has_any_call(&cond_clone))
                    {
                        return None;
                    }
                    if expr_reads_any_member_or_index(rhs) {
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_stmts(&between, &mut prop_w);
                        collect_any_prop_name_writes_expr(&cond_clone, &mut prop_w);
                        if !prop_w.is_empty()
                            || stmts_have_non_panic_call(&between)
                            || expr_has_non_panic_call(&cond_clone)
                        {
                            return None;
                        }
                    }
                    Some(target_is_then)
                })();

                if let Some(target_is_then) = sink_decision {
                    let s = block[k].clone();
                    if target_is_then {
                        then_work.insert(0, s.clone());
                        sunk_then_rev.push(s);
                    } else {
                        else_work.insert(0, s.clone());
                        sunk_else_rev.push(s);
                    }
                    removed_indices.push(k);
                } else {
                    kept_between.push(k);
                }
            }

            if !removed_indices.is_empty() {
                if let Stmt::If(_, then_b, Some(else_b)) = &mut block[i] {
                    if !sunk_then_rev.is_empty() {
                        sunk_then_rev.reverse();
                        then_b.splice(0..0, sunk_then_rev);
                    }
                    if !sunk_else_rev.is_empty() {
                        sunk_else_rev.reverse();
                        else_b.splice(0..0, sunk_else_rev);
                    }
                }
                // `removed_indices` is already strictly descending (`i-1` down to `0`).
                let removed_count = removed_indices.len();
                for idx in removed_indices {
                    block.remove(idx);
                }
                i -= removed_count;
            }
        }

        // Recurse top-down into nested blocks so newly-sunk statements cascade into inner branches.
        match &mut block[i] {
            Stmt::If(_, then_b, else_b) => {
                sink_in_loop_block(then_b, local_names, usage);
                if let Some(eb) = else_b {
                    sink_in_loop_block(eb, local_names, usage);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                sink_in_loop_block(b, local_names, usage);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    sink_in_loop_block(b, local_names, usage);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    sink_in_loop_block(&mut c.body, local_names, usage);
                }
            }
            _ => {}
        }
        i += 1;
    }
}

fn stmts_read_ident_local(stmts: &[Stmt], ident: &str) -> bool {
    count_ident_reads_stmts(stmts, ident) > 0
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "explicit JS AST fixture for serde_json serialize_str loop"
    )]
    fn serde_json_serialize_str_sinks_speculative_slices_and_eliminates_hot_allocs() {
        // Exact `serde_json` `serialize_str` (`$B`) loop shape.
        let mut body = vec![
            jsast::assign_stmt(jsast::id("d"), jsast::num(0.0)),
            jsast::assign_stmt(
                jsast::id("e"),
                jsast::rt_call("bstr_bytes", vec![jsast::id("b")]),
            ),
            Stmt::LoopForever(
                None,
                vec![
                    jsast::assign_stmt(
                        jsast::id("z"),
                        jsast::member(jsast::id("e"), rcgjs_object::ptr::LEN),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("z")),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("ao"),
                                jsast::member(jsast::id("e"), rcgjs_object::ptr::BUF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("aq"),
                                jsast::member(jsast::id("e"), rcgjs_object::ptr::OFF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("ap"),
                                jsast::member(jsast::id("e"), rcgjs_object::ptr::LEN),
                            ),
                            jsast::assign_stmt(
                                jsast::id("h"),
                                jsast::object_of(vec![
                                    (rcgjs_object::ptr::BUF, jsast::id("ao")),
                                    (rcgjs_object::ptr::OFF, jsast::id("aq")),
                                    (rcgjs_object::ptr::LEN, jsast::id("ap")),
                                ]),
                            ),
                            jsast::assign_stmt(
                                jsast::id("u"),
                                jsast::rt_call(
                                    "slice_from_parts",
                                    vec![jsast::id("h"), jsast::id("d"), jsast::num(1.0)],
                                ),
                            ),
                            jsast::assign_stmt(
                                jsast::id("ar"),
                                jsast::member(jsast::id("u"), rcgjs_object::ptr::BUF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("at"),
                                jsast::member(jsast::id("u"), rcgjs_object::ptr::OFF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("as"),
                                jsast::member(jsast::id("u"), rcgjs_object::ptr::LEN),
                            ),
                            jsast::assign_stmt(
                                jsast::id("v"),
                                jsast::rt_call(
                                    "slice_from_parts",
                                    vec![
                                        jsast::cond(
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::id("d"),
                                                jsast::num(0.0),
                                            ),
                                            jsast::id("h"),
                                            jsast::object_of(vec![
                                                (
                                                    rcgjs_object::ptr::BUF,
                                                    jsast::member(
                                                        jsast::id("h"),
                                                        rcgjs_object::ptr::BUF,
                                                    ),
                                                ),
                                                (
                                                    rcgjs_object::ptr::OFF,
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::member(
                                                            jsast::id("h"),
                                                            rcgjs_object::ptr::OFF,
                                                        ),
                                                        jsast::id("d"),
                                                    ),
                                                ),
                                                (
                                                    rcgjs_object::ptr::SCALE,
                                                    jsast::member(
                                                        jsast::id("h"),
                                                        rcgjs_object::ptr::SCALE,
                                                    ),
                                                ),
                                            ]),
                                        ),
                                        jsast::binary(
                                            BinOp::UShr,
                                            jsast::binary(
                                                BinOp::Sub,
                                                jsast::id("z"),
                                                jsast::id("d"),
                                            ),
                                            jsast::num(0.0),
                                        ),
                                        jsast::num(1.0),
                                    ],
                                ),
                            ),
                            jsast::assign_stmt(
                                jsast::id("au"),
                                jsast::member(jsast::id("v"), rcgjs_object::ptr::BUF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("aw"),
                                jsast::member(jsast::id("v"), rcgjs_object::ptr::OFF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("av"),
                                jsast::member(jsast::id("v"), rcgjs_object::ptr::LEN),
                            ),
                            Stmt::ExprStmt(Expr::Seq(vec![
                                jsast::assign(
                                    jsast::id("A"),
                                    jsast::rt_call(
                                        "byte_slice_ref",
                                        vec![jsast::object_of(vec![
                                            (rcgjs_object::ptr::BUF, jsast::id("ar")),
                                            (rcgjs_object::ptr::OFF, jsast::id("at")),
                                            (rcgjs_object::ptr::LEN, jsast::id("as")),
                                        ])],
                                    ),
                                ),
                                jsast::assign(
                                    jsast::id("B"),
                                    jsast::rt_call(
                                        "byte_slice_ref",
                                        vec![jsast::object_of(vec![
                                            (rcgjs_object::ptr::BUF, jsast::id("au")),
                                            (rcgjs_object::ptr::OFF, jsast::id("aw")),
                                            (rcgjs_object::ptr::LEN, jsast::id("av")),
                                        ])],
                                    ),
                                ),
                            ])),
                            jsast::assign_stmt(
                                jsast::id("O"),
                                jsast::member(jsast::id("B"), rcgjs_object::ptr::BUF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("Q"),
                                jsast::member(jsast::id("B"), rcgjs_object::ptr::OFF),
                            ),
                            jsast::assign_stmt(
                                jsast::id("P"),
                                jsast::member(jsast::id("B"), rcgjs_object::ptr::LEN),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::Ge, jsast::id("P"), jsast::num(1.0)),
                                vec![
                                    Stmt::ExprStmt(Expr::Seq(vec![
                                        Expr::Seq(vec![
                                            jsast::assign(jsast::id("ax"), jsast::id("O")),
                                            jsast::assign(jsast::id("ay"), jsast::id("Q")),
                                        ]),
                                        jsast::assign(
                                            jsast::id("C"),
                                            jsast::rt_call(
                                                "byte_slice_ref",
                                                vec![jsast::object_of(vec![
                                                    (rcgjs_object::ptr::BUF, jsast::id("O")),
                                                    (
                                                        rcgjs_object::ptr::OFF,
                                                        jsast::binary(
                                                            BinOp::Add,
                                                            jsast::id("Q"),
                                                            jsast::num(1.0),
                                                        ),
                                                    ),
                                                    (
                                                        rcgjs_object::ptr::LEN,
                                                        jsast::binary(
                                                            BinOp::Sub,
                                                            jsast::id("P"),
                                                            jsast::num(1.0),
                                                        ),
                                                    ),
                                                ])],
                                            ),
                                        ),
                                    ])),
                                    jsast::assign_stmt(
                                        jsast::id("az"),
                                        jsast::member(jsast::id("C"), rcgjs_object::ptr::BUF),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("aB"),
                                        jsast::member(jsast::id("C"), rcgjs_object::ptr::OFF),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("aA"),
                                        jsast::member(jsast::id("C"), rcgjs_object::ptr::LEN),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("R"),
                                        Expr::Index(
                                            Box::new(jsast::id("ax")),
                                            Box::new(jsast::id("ay")),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("S"),
                                        Expr::Index(
                                            Box::new(jsast::id("tbl")),
                                            Box::new(jsast::id("R")),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("aC"),
                                        jsast::binary(
                                            BinOp::UShr,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("d"),
                                                jsast::num(1.0),
                                            ),
                                            jsast::num(0.0),
                                        ),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("S"),
                                            jsast::num(0.0),
                                        ),
                                        vec![jsast::assign_stmt(jsast::id("d"), jsast::id("aC"))],
                                        Some(vec![
                                            Stmt::ExprStmt(jsast::call(
                                                jsast::id("emit"),
                                                vec![jsast::id("A"), jsast::id("R")],
                                            )),
                                            jsast::assign_stmt(jsast::id("d"), jsast::num(0.0)),
                                            jsast::assign_stmt(
                                                jsast::id("e"),
                                                jsast::object_of(vec![
                                                    (rcgjs_object::ptr::BUF, jsast::id("az")),
                                                    (rcgjs_object::ptr::OFF, jsast::id("aB")),
                                                    (rcgjs_object::ptr::LEN, jsast::id("aA")),
                                                ]),
                                            ),
                                        ]),
                                    ),
                                ],
                                Some(vec![Stmt::Throw(jsast::num(0.0))]),
                            ),
                        ],
                        Some(vec![Stmt::Break(None)]),
                    ),
                ],
            ),
        ];

        let mut locals: HashSet<String> = [
            "d", "e", "z", "ao", "aq", "ap", "h", "u", "ar", "at", "as", "v", "au", "aw", "av",
            "A", "B", "O", "Q", "P", "ax", "ay", "C", "az", "aB", "aA", "R", "S", "aC",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());

        let js = jsast::stmt_to_string(&jsast::function(
            "ser",
            vec!["b".into(), "tbl".into(), "emit".into()],
            body,
        ));
        assert!(
            !js.contains("slice_from_parts") && !js.contains("byte_slice_ref"),
            "clean bstr_bytes slice_from_parts and byte_slice_ref should be eliminated:\n{js}"
        );
        // `A = { ... }` must be sunk AFTER `if (S === 0) { d = aC; } else { ... }`, NOT before it!
        let pos_hot_if = js.find("if (S === 0)").expect("if (S === 0) present");
        let pos_a_alloc = js.find("A = {").expect("A = { ... } present in cold else");
        assert!(
            pos_a_alloc > pos_hot_if,
            "speculative prefix slice A must sink into cold else arm:\n{js}"
        );
    }

    #[test]
    fn sink_does_not_move_non_local_i64_hi_read_across_call() {
        let mut body = vec![Stmt::LoopForever(
            None,
            vec![
                jsast::assign_stmt(
                    jsast::id("lo"),
                    jsast::call(
                        jsast::id("$__mires_i64_mul"),
                        vec![jsast::id("a"), jsast::id("b")],
                    ),
                ),
                jsast::assign_stmt(jsast::id("hi"), jsast::id("$__mires_i64_hi")),
                jsast::assign_stmt(jsast::id("ok"), jsast::call(jsast::id("helper"), vec![])),
                Stmt::If(
                    jsast::id("ok"),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("out"),
                            jsast::binary(BinOp::Add, jsast::id("lo"), jsast::id("hi")),
                        ),
                        Stmt::Break(None),
                    ],
                    Some(vec![Stmt::Break(None)]),
                ),
            ],
        )];
        let mut locals: HashSet<String> = ["a", "b", "lo", "hi", "ok", "out"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());

        let js = jsast::stmt_to_string(&jsast::function("f", vec!["a".into(), "b".into()], body));
        let pos_hi = js.find("hi = $__mires_i64_hi").expect("hi read preserved");
        let pos_helper = js.find("helper()").expect("helper call preserved");
        assert!(
            pos_hi < pos_helper,
            "hi = $__mires_i64_hi must stay before helper() call:\n{js}"
        );
    }

    #[test]
    fn bracket_index_prop_write_blocks_field_hoisting() {
        // `mem::swap(&mut f.i1, &mut f.i2)` lowers to `f["i1"] = f["i2"]`, which mutates `f.i1`
        // inside the loop; LICM must NOT hoist `f.i1` out of the loop.
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("init"),
                Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
            ),
            Stmt::LoopForever(
                None,
                vec![
                    jsast::assign_stmt(
                        jsast::id("a"),
                        Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
                    ),
                    jsast::assign_stmt(
                        jsast::id("b"),
                        Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
                    ),
                    jsast::assign_stmt(
                        Expr::Index(Box::new(jsast::id("f")), Box::new(jsast::string("i1"))),
                        Expr::Index(Box::new(jsast::id("f")), Box::new(jsast::string("i2"))),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                ],
            ),
        ];
        let mut locals: HashSet<String> =
            ["init", "a", "b"].into_iter().map(str::to_owned).collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function("swap_loop", vec!["f".into()], body));
        assert!(
            !js.contains("$hp_"),
            "f.i1 written via f[\"i1\"] = ... must not be hoisted out of loop:\n{js}"
        );
    }

    #[test]
    fn hoisted_field_alias_does_not_hoist_mutated_len_across_other_alias() {
        // Mirrors `slab::Slab::shrink_to_fit` (`MIRES-ECO-025`): `a.entries` is loaded twice inside
        // the loop (`b = a.entries` reads `.buf`/`.len`; `c = a.entries` mutates `c.len`).
        // Round 1 hoists `a.entries` to `$hp_0`; Round 2 MUST NOT hoist `$hp_0.len` because
        // `$hp_0` aliases `c` whose `.len` is mutated inside the loop!
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("init"),
                jsast::member(jsast::member(jsast::id("a"), "entries"), "len"),
            ),
            Stmt::LoopForever(
                None,
                vec![
                    jsast::assign_stmt(jsast::id("b"), jsast::member(jsast::id("a"), "entries")),
                    jsast::assign_stmt(jsast::id("buf"), jsast::member(jsast::id("b"), "buf")),
                    jsast::assign_stmt(jsast::id("len"), jsast::member(jsast::id("b"), "len")),
                    Stmt::If(
                        jsast::binary(BinOp::Ge, jsast::id("len"), Expr::Num(1.0)),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("c"),
                                jsast::member(jsast::id("a"), "entries"),
                            ),
                            jsast::assign_stmt(
                                jsast::member(jsast::id("c"), "len"),
                                jsast::binary(
                                    BinOp::Sub,
                                    jsast::member(jsast::id("c"), "len"),
                                    Expr::Num(1.0),
                                ),
                            ),
                        ],
                        Some(vec![Stmt::Break(None)]),
                    ),
                ],
            ),
        ];
        let mut locals: HashSet<String> = ["a", "init", "b", "c", "buf", "len"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function("shrink_like", vec!["a".into()], body));
        assert!(
            !js.contains("$hl_"),
            "mutated `entries.len` must NOT be hoisted out of the loop:\n{js}"
        );
    }

    #[test]
    fn non_fresh_local_alias_does_not_hoist_len_across_call_or_len_write() {
        // `v = a.entries` before the loop aliases `a.entries`: a call `mutate(a)` inside the loop
        // may mutate `a.entries.len`, so `v.len` must not be hoisted.
        let mut body = vec![
            jsast::assign_stmt(jsast::id("v"), jsast::member(jsast::id("a"), "entries")),
            Stmt::LoopForever(
                None,
                vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id("v"), "len"),
                            Expr::Num(0.0),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("a")])),
                ],
            ),
        ];
        let mut locals: HashSet<String> = ["a", "v"].into_iter().map(str::to_owned).collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function("call_mut", vec!["a".into()], body));
        assert!(
            !js.contains("$hl_"),
            "non-fresh field alias `v = a.entries` must not hoist `v.len` across a call:\n{js}"
        );
    }

    #[test]
    fn sink_does_not_move_write_past_intermediate_write_to_same_local() {
        // Mirrors `encoding_rs` `decode_*_to_cow` (`MIRES-ECO-002`): `had_errors = false` before an
        // inner loop that conditionally sets `had_errors = true`, followed by an `if` reading
        // `had_errors` in only one arm. Sinking `had_errors = false` past the inner loop clobbers
        // `had_errors = true` (WAW hazard).
        let mut body = vec![Stmt::LoopForever(
            None,
            vec![
                jsast::assign_stmt(jsast::id("had_errors"), Expr::Bool(false)),
                Stmt::LoopForever(
                    None,
                    vec![Stmt::If(
                        jsast::id("bad"),
                        vec![
                            jsast::assign_stmt(jsast::id("had_errors"), Expr::Bool(true)),
                            Stmt::Break(None),
                        ],
                        Some(vec![Stmt::Break(None)]),
                    )],
                ),
                Stmt::If(
                    jsast::id("done"),
                    vec![
                        jsast::assign_stmt(jsast::id("out"), jsast::id("had_errors")),
                        Stmt::Break(None),
                    ],
                    Some(vec![Stmt::Break(None)]),
                ),
            ],
        )];
        let mut locals: HashSet<String> = ["bad", "done", "had_errors", "out"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function(
            "decode_like",
            vec!["bad".into(), "done".into()],
            body,
        ));
        let pos_false = js
            .find("had_errors = false")
            .expect("had_errors = false preserved");
        let pos_true = js
            .find("had_errors = true")
            .expect("had_errors = true preserved");
        assert!(
            pos_false < pos_true,
            "had_errors = false must stay BEFORE inner loop's had_errors = true:\n{js}"
        );
    }

    #[test]
    fn bracket_string_two_level_slice_prop_licm() {
        // Mirrors `minisearch` `$8` prefix-compare loop: `Y = i["label"].$l; ... while (c < _)
        // { ... i["label"].$b[i["label"].$o + c] ... }`.
        let label = || Expr::Index(Box::new(jsast::id("i")), Box::new(jsast::string("label")));
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("Y"),
                jsast::member(label(), rcgjs_object::ptr::LEN),
            ),
            jsast::assign_stmt(jsast::id("c"), Expr::Num(1.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("lim")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("ap"),
                        Expr::Index(
                            Box::new(jsast::member(jsast::id("b"), rcgjs_object::ptr::BUF)),
                            Box::new(jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("b"), rcgjs_object::ptr::OFF),
                                jsast::id("c"),
                            )),
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("ap"),
                            Expr::Index(
                                Box::new(jsast::member(label(), rcgjs_object::ptr::BUF)),
                                Box::new(jsast::binary(
                                    BinOp::Add,
                                    jsast::member(label(), rcgjs_object::ptr::OFF),
                                    jsast::id("c"),
                                )),
                            ),
                        ),
                        vec![jsast::assign_stmt(
                            jsast::id("c"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        )],
                        Some(vec![Stmt::Break(None)]),
                    ),
                ],
            ),
        ];
        let mut locals: HashSet<String> = ["Y", "c", "ap", "lim"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function(
            "prefix_cmp",
            vec!["i".into(), "b".into()],
            body,
        ));
        assert!(
            js.contains("$hp_0 = i.label;")
                && js.contains("$hb_0 = $hp_0.$b;")
                && js.contains("$ho_0 = $hp_0.$o;"),
            "expected 2-level LICM for i[\"label\"].$b/$o:\n{js}"
        );
        let while_pos = js.find("while (c < lim)").expect("while preserved");
        assert!(
            !js[while_pos..].contains("label"),
            "loop body must not reload i[\"label\"]:\n{js}"
        );
    }

    #[test]
    fn bracket_string_prop_write_blocks_two_level_licm() {
        let label = || Expr::Index(Box::new(jsast::id("i")), Box::new(jsast::string("label")));
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("Y"),
                jsast::member(label(), rcgjs_object::ptr::LEN),
            ),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("lim")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("x"),
                        Expr::Index(
                            Box::new(jsast::member(label(), rcgjs_object::ptr::BUF)),
                            Box::new(jsast::id("c")),
                        ),
                    ),
                    jsast::assign_stmt(label(), jsast::id("other")),
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                    ),
                ],
            ),
        ];
        let mut locals: HashSet<String> = ["Y", "c", "x", "lim"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function(
            "mut_label",
            vec!["i".into(), "other".into()],
            body,
        ));
        assert!(
            !js.contains("$hp_") && !js.contains("$hb_"),
            "mutated i[\"label\"] must NOT be hoisted:\n{js}"
        );
    }

    /// Regression test (std-ast seed 1015): in `for (;;) { if (d === g) { k = b.$b[b.$o]; return k; } else { d = d + 1 >>> 0; } }`,
    /// the `else` branch continues the loop (mutating `d`) rather than exiting it, so `d === g`
    /// can be false on iteration 0 and become true on a later iteration. Hoisting `b.$b` / `b.$o`
    /// under a pre-loop `if (d === g)` leaves the hoisted temps `undefined` when `d === g` finally
    /// fires!
    #[test]
    fn non_exiting_else_blocks_iter0_guarded_licm() {
        let mut body = vec![
            jsast::assign_stmt(
                jsast::id("g"),
                jsast::member(jsast::id("a"), rcgjs_object::ptr::LEN),
            ),
            jsast::assign_stmt(jsast::id("d"), Expr::Num(0.0)),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("g")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("k"),
                            Expr::Index(
                                Box::new(jsast::member(jsast::id("b"), rcgjs_object::ptr::BUF)),
                                Box::new(jsast::member(jsast::id("b"), rcgjs_object::ptr::OFF)),
                            ),
                        ),
                        Stmt::Return(Some(jsast::id("k"))),
                    ],
                    Some(vec![jsast::assign_stmt(
                        jsast::id("d"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("d"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    )]),
                )],
            ),
        ];
        let mut locals: HashSet<String> = ["g", "d", "k"].into_iter().map(str::to_owned).collect();
        let mut extra_decls = Vec::new();
        hoist_loop_invariant_props(&mut body, &mut locals, &mut extra_decls, &HashSet::new());
        let js = jsast::stmt_to_string(&jsast::function(
            "exit_in_then",
            vec!["a".into(), "b".into()],
            body,
        ));
        assert!(
            !js.contains("$hb_") && !js.contains("$ho_"),
            "must NOT hoist b.$b/b.$o under pre-loop `if (d === g)` when else does not exit:\n{js}"
        );
    }
}
