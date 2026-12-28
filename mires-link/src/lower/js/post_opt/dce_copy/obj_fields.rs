//! Dead write-only object literal fields, single-field object unwrap, dead write-only local
//! cell arrays, and redundant unaliased NativeVec `{ buf, len }` rewrap elision.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, AssignTarget, Expr, Stmt, SwitchCase, TryVisit, UnOp, Visit, VisitMut,
};

use super::super::super::ast_util::{
    exact_u32, expr_has_side_effect, expr_reads_ident, scan_local_rw_usage, visit_local_blocks_mut,
    visit_local_writes_stmts, LocalRwSummary, LocalWrite,
};
use super::{
    extract_obj_lit_defs, is_finite_num_lit, is_numeric_compound_op, is_pure_numeric_expr,
    is_valid_plain_obj_lit, static_ident_prop_expr, static_ident_prop_target,
    visit_ident_reads_expr, visit_ident_reads_stmt, visit_local_blocks,
};

fn expr_reads_static_prop_in_num_tree(expr: &Expr, obj: &str, prop: &str) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if static_ident_prop_expr(cur) == Some((obj, prop)) {
            return true;
        }
        match cur {
            Expr::Unary(_, inner) => stack.push(inner),
            Expr::Binary(_, lhs, rhs) => {
                stack.push(lhs);
                stack.push(rhs);
            }
            _ => {}
        }
    }
    false
}

struct ObjLitProps {
    own_props: BTreeSet<String>,
    num_init_props: BTreeSet<String>,
}

struct ObjWriteScan {
    total_decls: HashMap<String, usize>,
    safe_no_tdz: HashSet<String>,
    raw_single_cands: HashSet<String>,
    single_write_obj_props: HashMap<String, BTreeSet<String>>,
    multi_disqualified: HashSet<String>,
}

fn scan_obj_write_candidates(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
    collect_multi_meta: bool,
) -> ObjWriteScan {
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut init_decl_names: HashSet<String> = HashSet::new();
    let mut raw_single_cands: HashSet<String> = HashSet::new();
    let mut single_write_obj_props: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut multi_disqualified: HashSet<String> = HashSet::new();

    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
                return;
            }
            LocalWrite::LetInit(_) | LocalWrite::ConstInit(_) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
                init_decl_names.insert(name.to_owned());
            }
            LocalWrite::Assign(_) => {}
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                if collect_multi_meta {
                    multi_disqualified.insert(name.to_owned());
                }
                return;
            }
        }
        if !local_names.contains(name) {
            return;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries) {
                if u.reads > 0 {
                    raw_single_cands.insert(name.to_owned());
                }
                if collect_multi_meta {
                    let props: BTreeSet<String> =
                        entries.iter().map(|(k, _)| k.as_str().to_owned()).collect();
                    single_write_obj_props.insert(name.to_owned(), props);
                }
            }
        }
    });

    // Require explicit local declaration (`total_decls == 1`) so function parameters are excluded.
    raw_single_cands.retain(|n| total_decls.get(n).copied() == Some(1));
    if collect_multi_meta {
        single_write_obj_props.retain(|n, _| total_decls.get(n).copied() == Some(1));
    }

    let safe_no_tdz: HashSet<String> = local_names
        .iter()
        .filter(|n| {
            !init_decl_names.contains(*n)
                && rw
                    .usage
                    .get(*n)
                    .is_none_or(|u| !u.shadowed && !u.in_closure)
        })
        .cloned()
        .collect();

    ObjWriteScan {
        total_decls,
        safe_no_tdz,
        raw_single_cands,
        single_write_obj_props,
        multi_disqualified,
    }
}

fn collect_non_escaping_obj_lit_candidates_from_scan(
    body: &[Stmt],
    raw_cands: &HashSet<String>,
    rw: &LocalRwSummary,
) -> BTreeMap<String, ObjLitProps> {
    if raw_cands.is_empty() {
        return BTreeMap::new();
    }

    type PropEntries<'a> = &'a [(jsast::PropKey, Expr)];
    type SeqArmDef<'a> = (usize, usize, PropEntries<'a>);
    type WholeObjDef<'a> = (usize, PropEntries<'a>);

    enum ObjDefSite<'a> {
        Seq {
            stmt_idx: usize,
            arms: Vec<SeqArmDef<'a>>,
        },
        Whole {
            stmt_idx: usize,
            defs: Vec<WholeObjDef<'a>>,
        },
    }
    impl ObjDefSite<'_> {
        fn stmt_idx(&self) -> usize {
            match self {
                Self::Seq { stmt_idx, .. } | Self::Whole { stmt_idx, .. } => *stmt_idx,
            }
        }
    }

    let mut dominated: BTreeMap<String, ObjLitProps> = BTreeMap::new();
    visit_local_blocks(body, |stmts| {
        let mut cand_id: HashMap<&str, usize> = HashMap::new();
        let mut cand_names: Vec<&str> = Vec::new();
        let mut cand_totals: Vec<usize> = Vec::new();
        let mut def_sites: Vec<ObjDefSite<'_>> = Vec::new();

        for (i, stmt) in stmts.iter().enumerate() {
            if let Stmt::ExprStmt(Expr::Seq(arms)) = stmt {
                let mut seq_defs: Vec<SeqArmDef<'_>> = Vec::new();
                for (arm_idx, arm) in arms.iter().enumerate() {
                    let Expr::Assign(AssignTarget::Ident(name), rhs) = arm else {
                        continue;
                    };
                    if !raw_cands.contains(name.as_str()) {
                        continue;
                    }
                    let Expr::Object(entries) = rhs.as_ref() else {
                        continue;
                    };
                    if !is_valid_plain_obj_lit(entries) {
                        continue;
                    }
                    let id = *cand_id.entry(name.as_str()).or_insert_with(|| {
                        let next = cand_names.len();
                        cand_names.push(name.as_str());
                        cand_totals.push(rw.usage.get(name.as_str()).map_or(0, |u| u.reads));
                        next
                    });
                    seq_defs.push((arm_idx, id, entries.as_slice()));
                }
                if !seq_defs.is_empty() {
                    def_sites.push(ObjDefSite::Seq {
                        stmt_idx: i,
                        arms: seq_defs,
                    });
                }
                continue;
            }
            let extracted = extract_obj_lit_defs(stmt, |n| raw_cands.contains(n));
            if !extracted.is_empty() {
                let mut whole_defs: Vec<(usize, &[(jsast::PropKey, Expr)])> =
                    Vec::with_capacity(extracted.len());
                for (name, entries) in extracted {
                    let id = *cand_id.entry(name).or_insert_with(|| {
                        let next = cand_names.len();
                        cand_names.push(name);
                        cand_totals.push(rw.usage.get(name).map_or(0, |u| u.reads));
                        next
                    });
                    whole_defs.push((id, entries));
                }
                def_sites.push(ObjDefSite::Whole {
                    stmt_idx: i,
                    defs: whole_defs,
                });
            }
        }
        if def_sites.is_empty() {
            return;
        }

        // Single linear backward suffix scan over `stmts`: at statement `j`, `suffix_reads[id]`
        // holds the exact read count of candidate `id` in `stmts[j + 1..]`.
        let mut suffix_reads = vec![0usize; cand_names.len()];
        let mut def_cursor = def_sites.len();
        let insert_dom = |dominated: &mut BTreeMap<String, ObjLitProps>,
                          name: &str,
                          entries: &[(jsast::PropKey, Expr)]| {
            let mut own_props = BTreeSet::new();
            let mut num_init_props = BTreeSet::new();
            for (k, v) in entries {
                own_props.insert(k.as_str().to_owned());
                if is_finite_num_lit(v) {
                    num_init_props.insert(k.as_str().to_owned());
                }
            }
            dominated.insert(
                name.to_owned(),
                ObjLitProps {
                    own_props,
                    num_init_props,
                },
            );
        };

        for j in (0..stmts.len()).rev() {
            if def_cursor > 0 && def_sites[def_cursor - 1].stmt_idx() == j {
                def_cursor -= 1;
                match &def_sites[def_cursor] {
                    ObjDefSite::Whole { defs, .. } => {
                        let after_reads: Vec<usize> =
                            defs.iter().map(|&(id, _)| suffix_reads[id]).collect();
                        visit_ident_reads_stmt(&stmts[j], |id_name| {
                            if let Some(&id) = cand_id.get(id_name) {
                                suffix_reads[id] += 1;
                            }
                        });
                        for (&(id, entries), after) in defs.iter().zip(after_reads) {
                            let reads_in_def = suffix_reads[id] - after;
                            if reads_in_def == 0 && after == cand_totals[id] {
                                insert_dom(&mut dominated, cand_names[id], entries);
                            }
                        }
                    }
                    ObjDefSite::Seq { arms: arm_defs, .. } => {
                        let Stmt::ExprStmt(Expr::Seq(arms)) = &stmts[j] else {
                            unreachable!("ObjDefSite::Seq only recorded for Expr::Seq")
                        };
                        let after_stmt: Vec<usize> = arm_defs
                            .iter()
                            .map(|&(_, id, _)| suffix_reads[id])
                            .collect();
                        let mut reads_before_or_in = vec![0usize; arm_defs.len()];
                        let mut def_pos = 0usize;
                        for (arm_idx, arm) in arms.iter().enumerate() {
                            visit_ident_reads_expr(arm, |id_name| {
                                if let Some(&id) = cand_id.get(id_name) {
                                    suffix_reads[id] += 1;
                                }
                            });
                            while def_pos < arm_defs.len() && arm_defs[def_pos].0 == arm_idx {
                                let id = arm_defs[def_pos].1;
                                reads_before_or_in[def_pos] =
                                    suffix_reads[id] - after_stmt[def_pos];
                                def_pos += 1;
                            }
                        }
                        for (&(_, id, entries), before_or_in) in
                            arm_defs.iter().zip(reads_before_or_in)
                        {
                            // When `before_or_in == 0`, every read of `id` in `stmts[j..]` occurs
                            // strictly after `arm_idx` in `arms` or in `stmts[j + 1..]`, so
                            // `reads_after == suffix_reads[id]`.
                            if before_or_in == 0 && suffix_reads[id] == cand_totals[id] {
                                insert_dom(&mut dominated, cand_names[id], entries);
                            }
                        }
                    }
                }
            } else {
                visit_ident_reads_stmt(&stmts[j], |id_name| {
                    if let Some(&id) = cand_id.get(id_name) {
                        suffix_reads[id] += 1;
                    }
                });
            }
        }
    });
    dominated
}

fn is_pure_non_throwing_overwrite_rhs(
    rhs: &Expr,
    obj_name: &str,
    safe_no_tdz: &HashSet<String>,
    cands: &BTreeMap<String, ObjLitProps>,
) -> bool {
    match rhs {
        Expr::Num(n) => n.is_finite(),
        Expr::Unary(UnOp::Neg, inner) => matches!(inner.as_ref(), Expr::Num(n) if n.is_finite()),
        Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::Undefined | Expr::BigInt(_) => true,
        Expr::Ident(v) => v != obj_name && safe_no_tdz.contains(v) && !cands.contains_key(v),
        _ => is_pure_numeric_expr(rhs, None),
    }
}

struct ObjFieldAudit {
    dead_writes: BTreeSet<(String, String)>,
    single_read_fields: BTreeMap<String, String>,
}

fn audit_obj_fields(
    body: &[Stmt],
    cands: &mut BTreeMap<String, ObjLitProps>,
    safe_no_tdz: &HashSet<String>,
) -> ObjFieldAudit {
    struct Audit<'a> {
        cands: &'a mut BTreeMap<String, ObjLitProps>,
        safe_no_tdz: &'a HashSet<String>,
        externally_read: BTreeSet<(String, String)>,
        pure_written: BTreeSet<(String, String)>,
        self_read_written: BTreeSet<(String, String)>,
        non_num_pure_written: BTreeSet<(String, String)>,
        unsafe_written: BTreeSet<(String, String)>,
    }

    impl Audit<'_> {
        fn check_standalone_write(&mut self, expr: &Expr) -> bool {
            match expr {
                Expr::Assign(lhs, rhs) => {
                    let Some((obj, prop)) = static_ident_prop_target(lhs) else {
                        return false;
                    };
                    let Some(props) = self.cands.get(obj) else {
                        return false;
                    };
                    let key = (obj.to_owned(), prop.to_owned());
                    if !props.own_props.contains(prop) {
                        self.unsafe_written.insert(key);
                        self.visit_expr(rhs);
                        return true;
                    }
                    if is_pure_numeric_expr(rhs, Some((obj, Some(prop)))) {
                        let reads_self = expr_reads_static_prop_in_num_tree(rhs, obj, prop);
                        if reads_self {
                            if props.num_init_props.contains(prop) {
                                self.self_read_written.insert(key.clone());
                                self.pure_written.insert(key);
                            } else {
                                self.unsafe_written.insert(key);
                            }
                        } else {
                            self.pure_written.insert(key);
                        }
                        return true;
                    }
                    if is_pure_non_throwing_overwrite_rhs(rhs, obj, self.safe_no_tdz, self.cands) {
                        self.non_num_pure_written.insert(key.clone());
                        self.pure_written.insert(key);
                        return true;
                    }
                    self.unsafe_written.insert(key);
                    self.visit_expr(rhs);
                    true
                }
                Expr::CompoundAssign(op, lhs, rhs) => {
                    let Some((obj, prop)) = static_ident_prop_target(lhs) else {
                        return false;
                    };
                    let Some(props) = self.cands.get(obj) else {
                        return false;
                    };
                    let key = (obj.to_owned(), prop.to_owned());
                    if props.own_props.contains(prop)
                        && props.num_init_props.contains(prop)
                        && is_numeric_compound_op(*op)
                        && is_pure_numeric_expr(rhs, Some((obj, Some(prop))))
                    {
                        self.self_read_written.insert(key.clone());
                        self.pure_written.insert(key);
                        return true;
                    }
                    self.unsafe_written.insert(key);
                    self.visit_expr(rhs);
                    true
                }
                _ => false,
            }
        }
    }

    impl Visit for Audit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if !self.check_standalone_write(arm) {
                            self.visit_expr(arm);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if !self.check_standalone_write(expr) {
                        self.visit_expr(expr);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    // Method call `g.m(...)` passes `g` as `this`, escaping `g`.
                    if let Some((obj, _)) = static_ident_prop_expr(callee) {
                        self.cands.remove(obj);
                    }
                    self.visit_expr(callee);
                    for arg in args {
                        self.visit_expr(arg.expr());
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if let Some((obj, prop)) = static_ident_prop_target(lhs) {
                        if self.cands.contains_key(obj) {
                            self.unsafe_written
                                .insert((obj.to_owned(), prop.to_owned()));
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                    if !matches!(lhs, AssignTarget::Ident(_)) {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Some((obj, prop)) = static_ident_prop_target(lhs) {
                        if self.cands.contains_key(obj) {
                            let key = (obj.to_owned(), prop.to_owned());
                            self.unsafe_written.insert(key.clone());
                            self.externally_read.insert(key);
                            self.visit_expr(rhs);
                            return;
                        }
                    }
                    if let AssignTarget::Ident(id) = lhs {
                        self.cands.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Member(obj, prop) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.cands.contains_key(id) {
                            if prop == "__proto__" {
                                self.cands.remove(id);
                            } else {
                                self.externally_read.insert((id.clone(), prop.clone()));
                            }
                            return;
                        }
                    }
                    self.visit_expr(obj);
                }
                Expr::Index(obj, key) => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if self.cands.contains_key(id) {
                            if let Expr::Str(prop) = key.as_ref() {
                                if prop != "__proto__" {
                                    self.externally_read.insert((id.clone(), prop.clone()));
                                    return;
                                }
                            }
                            self.cands.remove(id);
                        }
                    }
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
                Expr::Ident(id) => {
                    self.cands.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut audit = Audit {
        cands,
        safe_no_tdz,
        externally_read: BTreeSet::new(),
        pure_written: BTreeSet::new(),
        self_read_written: BTreeSet::new(),
        non_num_pure_written: BTreeSet::new(),
        unsafe_written: BTreeSet::new(),
    };
    audit.visit_stmts(body);

    let mut dead_writes = BTreeSet::new();
    for key in &audit.pure_written {
        if audit.cands.contains_key(&key.0)
            && !audit.externally_read.contains(key)
            && !audit.unsafe_written.contains(key)
            && !(audit.self_read_written.contains(key) && audit.non_num_pure_written.contains(key))
        {
            dead_writes.insert(key.clone());
        }
    }

    let mut written_objs: BTreeSet<&str> = BTreeSet::new();
    for (obj, _) in audit.pure_written.iter().chain(audit.unsafe_written.iter()) {
        written_objs.insert(obj.as_str());
    }
    let mut read_fields_by_obj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (obj, prop) in &audit.externally_read {
        if audit.cands.contains_key(obj) && !written_objs.contains(obj.as_str()) {
            read_fields_by_obj
                .entry(obj.as_str())
                .or_default()
                .push(prop.as_str());
        }
    }
    let mut single_read_fields = BTreeMap::new();
    for (obj, props) in read_fields_by_obj {
        if let [sole] = props.as_slice() {
            if audit
                .cands
                .get(obj)
                .is_some_and(|p| p.own_props.contains(*sole))
            {
                single_read_fields.insert(obj.to_owned(), (*sole).to_owned());
            }
        }
    }

    ObjFieldAudit {
        dead_writes,
        single_read_fields,
    }
}

fn is_dead_obj_field_write(expr: &Expr, dead: &BTreeSet<(String, String)>) -> bool {
    let target = match expr {
        Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => lhs,
        _ => return false,
    };
    let Some((obj, prop)) = static_ident_prop_target(target) else {
        return false;
    };
    dead.contains(&(obj.to_owned(), prop.to_owned()))
}

fn strip_dead_obj_field_writes(body: &mut Vec<Stmt>, dead: &BTreeSet<(String, String)>) -> bool {
    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        let mut write_idx = 0usize;
        for read_idx in 0..stmts.len() {
            let mut drop_stmt = false;
            match &mut stmts[read_idx] {
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    let before = arms.len();
                    arms.retain(|arm| !is_dead_obj_field_write(arm, dead));
                    if arms.len() != before {
                        changed = true;
                        if arms.is_empty() {
                            drop_stmt = true;
                        } else if arms.len() == 1 {
                            let sole = arms.pop().expect("single arm");
                            stmts[read_idx] = Stmt::ExprStmt(sole);
                        }
                    }
                }
                Stmt::ExprStmt(expr) if is_dead_obj_field_write(expr, dead) => {
                    drop_stmt = true;
                    changed = true;
                }
                _ => {}
            }
            if !drop_stmt {
                if write_idx != read_idx {
                    stmts.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        stmts.truncate(write_idx);
    });
    changed
}

/// Removes pure standalone writes (`g.p = ...` / `g["p"] = ...` / `g.p op= ...`) to write-only
/// fields of non-escaping local object literals whose values are never observed outside their own
/// pure numeric self-updates.
pub(super) fn remove_dead_write_only_obj_fields(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let write_scan = scan_obj_write_candidates(body, local_names, &rw, false);
    let mut cands =
        collect_non_escaping_obj_lit_candidates_from_scan(body, &write_scan.raw_single_cands, &rw);
    if cands.is_empty() {
        return false;
    }
    let audit = audit_obj_fields(body, &mut cands, &write_scan.safe_no_tdz);
    if audit.dead_writes.is_empty() {
        return false;
    }
    strip_dead_obj_field_writes(body, &audit.dead_writes)
}

/// Unwraps non-escaping, never-mutated local object literals (`g = { used: expr, other: 0 }`)
/// when every read of `g` accesses the same single own property `used` and all other property
/// initializers are strictly pure, replacing `g = { ... }` with `g = expr` and `g.used` with `g`.
/// Also handles multi-write locals across `if/else` / labeled-block joins whose every write is a
/// plain `{ used: expr, ... }` literal (or a safe copy `g = other` from a single-write `{ used }`
/// local with no intervening call/heap-write before `g.used`).
pub(super) fn unwrap_single_field_read_obj_lits(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let write_scan = scan_obj_write_candidates(body, local_names, &rw, true);
    let mut changed = unwrap_single_write_obj_lits_with_scan(body, &rw, &write_scan);
    if changed {
        changed |= unwrap_multi_write_single_field_obj_lits(body, local_names, None, None);
    } else {
        changed |= unwrap_multi_write_single_field_obj_lits(
            body,
            local_names,
            Some(&rw),
            Some(write_scan),
        );
    }
    changed
}

fn unwrap_single_write_obj_lits_with_scan(
    body: &mut [Stmt],
    rw: &LocalRwSummary,
    write_scan: &ObjWriteScan,
) -> bool {
    let mut cands =
        collect_non_escaping_obj_lit_candidates_from_scan(body, &write_scan.raw_single_cands, rw);
    if cands.is_empty() {
        return false;
    }
    let safe_no_tdz = &write_scan.safe_no_tdz;
    let audit = audit_obj_fields(body, &mut cands, safe_no_tdz);
    if audit.single_read_fields.is_empty() {
        return false;
    }

    // Verify all dropped sibling initializers are strictly pure and non-throwing.
    let mut approved: BTreeMap<String, String> = BTreeMap::new();
    visit_local_blocks(body, |stmts| {
        for stmt in stmts {
            for (name, entries) in
                extract_obj_lit_defs(stmt, |n| audit.single_read_fields.contains_key(n))
            {
                let sole = &audit.single_read_fields[name];
                let mut found_sole = false;
                let mut others_pure = true;
                for (k, v) in entries {
                    if k.as_str() == sole.as_str() {
                        found_sole = true;
                    } else if !is_pure_non_throwing_overwrite_rhs(v, name, safe_no_tdz, &cands) {
                        others_pure = false;
                        break;
                    }
                }
                if found_sole && others_pure {
                    approved.insert(name.to_owned(), sole.clone());
                }
            }
        }
    });
    if approved.is_empty() {
        return false;
    }

    fn take_sole_field(rhs: &mut Expr, sole: &str) -> bool {
        let Expr::Object(entries) = rhs else {
            return false;
        };
        let Some(pos) = entries.iter().position(|(k, _)| k == sole) else {
            return false;
        };
        let (_, val) = entries.swap_remove(pos);
        *rhs = val;
        true
    }

    struct Unwrapper<'a> {
        approved: &'a BTreeMap<String, String>,
        changed: bool,
    }
    impl VisitMut for Unwrapper<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => return,
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Some(sole) = self.approved.get(name.as_str()) {
                        if take_sole_field(rhs, sole) {
                            self.changed = true;
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if let Expr::Assign(AssignTarget::Ident(name), rhs) = arm {
                            if let Some(sole) = self.approved.get(name.as_str()) {
                                if take_sole_field(rhs, sole) {
                                    self.changed = true;
                                }
                            }
                        }
                    }
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    if let Some(sole) = self.approved.get(name.as_str()) {
                        if take_sole_field(rhs, sole) {
                            self.changed = true;
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(rhs) = init {
                            if let Some(sole) = self.approved.get(name.as_str()) {
                                if take_sole_field(rhs, sole) {
                                    self.changed = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((obj, prop)) = static_ident_prop_expr(expr) {
                if self.approved.get(obj).is_some_and(|sole| sole == prop) {
                    *expr = Expr::Ident(obj.to_owned());
                    self.changed = true;
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut unwrapper = Unwrapper {
        approved: &approved,
        changed: false,
    };
    for stmt in body.iter_mut() {
        unwrapper.visit_stmt_mut(stmt);
    }
    unwrapper.changed
}

fn expr_has_call_or_heap_write(expr: &Expr) -> bool {
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..)
                | Expr::Assign(AssignTarget::Member { .. } | AssignTarget::Index(..), _)
                | Expr::CompoundAssign(
                    _,
                    AssignTarget::Member { .. } | AssignTarget::Index(..),
                    _,
                ) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder.visit_expr(expr).is_break()
}

fn stmts_have_call_or_heap_write(stmts: &[Stmt]) -> bool {
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> std::ops::ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return std::ops::ControlFlow::Continue(());
            }
            jsast::try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> std::ops::ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => std::ops::ControlFlow::Continue(()),
                Expr::Call(..)
                | Expr::New(..)
                | Expr::Raw(..)
                | Expr::Assign(AssignTarget::Member { .. } | AssignTarget::Index(..), _)
                | Expr::CompoundAssign(
                    _,
                    AssignTarget::Member { .. } | AssignTarget::Index(..),
                    _,
                ) => std::ops::ControlFlow::Break(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Finder.visit_stmts(stmts).is_break()
}

fn stmts_mention_ident(stmts: &[Stmt], target: &str) -> bool {
    let mut found = false;
    for s in stmts {
        visit_ident_reads_stmt(s, |id| {
            if id == target {
                found = true;
            }
        });
        if found {
            return true;
        }
    }
    let res = visit_local_writes_stmts(stmts, |name, _, _| {
        if name == target {
            found = true;
        }
    });
    found || res.has_raw
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MultiObjFlowState {
    assigned: bool,
    copy_active: bool,
    copy_dirty: bool,
}

impl MultiObjFlowState {
    fn join(self, other: Self) -> Self {
        Self {
            assigned: self.assigned && other.assigned,
            copy_active: self.copy_active || other.copy_active,
            copy_dirty: self.copy_dirty || other.copy_dirty,
        }
    }
}

struct MultiObjChecker<'a> {
    var: &'a str,
    sole: &'a str,
    copy_sources: &'a HashSet<String>,
    ok: bool,
    breaks: Vec<(Option<String>, Option<MultiObjFlowState>)>,
}

impl MultiObjChecker<'_> {
    fn check_expr(&mut self, expr: &Expr, state: &mut MultiObjFlowState) {
        if !self.ok {
            return;
        }
        if static_ident_prop_expr(expr) == Some((self.var, self.sole)) {
            if !state.assigned || state.copy_dirty {
                self.ok = false;
            }
            return;
        }
        match expr {
            Expr::Arrow(..) => {}
            Expr::Call(..) | Expr::New(..) | Expr::Raw(..) => {
                match expr {
                    Expr::Call(callee, args) | Expr::New(callee, args) => {
                        self.check_expr(callee, state);
                        for arg in args {
                            self.check_expr(arg.expr(), state);
                        }
                    }
                    _ => {}
                }
                if state.copy_active {
                    state.copy_dirty = true;
                }
            }
            Expr::Assign(lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, .. } => self.check_expr(object, state),
                    AssignTarget::Index(o, k) => {
                        self.check_expr(o, state);
                        self.check_expr(k, state);
                    }
                }
                self.check_expr(rhs, state);
                if !matches!(lhs, AssignTarget::Ident(_)) && state.copy_active {
                    state.copy_dirty = true;
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, .. } => self.check_expr(object, state),
                    AssignTarget::Index(o, k) => {
                        self.check_expr(o, state);
                        self.check_expr(k, state);
                    }
                }
                self.check_expr(rhs, state);
                if !matches!(lhs, AssignTarget::Ident(_)) && state.copy_active {
                    state.copy_dirty = true;
                }
            }
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.check_expr(obj, state),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.check_expr(a, state);
                self.check_expr(b, state);
            }
            Expr::Cond(c, t, e) => {
                self.check_expr(c, state);
                let mut ts = *state;
                let mut es = *state;
                self.check_expr(t, &mut ts);
                self.check_expr(e, &mut es);
                *state = ts.join(es);
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.check_expr(v, state);
                }
            }
            Expr::Array(items) => {
                for it in items {
                    self.check_expr(it.expr(), state);
                }
            }
            Expr::Seq(items) => {
                for it in items {
                    self.check_expr(it, state);
                }
            }
            Expr::Ident(id) if id == self.var => {
                self.ok = false;
            }
            _ => {}
        }
    }

    fn record_break(&mut self, label: Option<&str>, st: MultiObjFlowState) {
        for (slot_lbl, slot_state) in self.breaks.iter_mut().rev() {
            if slot_lbl.as_deref() == label {
                *slot_state = Some(match *slot_state {
                    None => st,
                    Some(prev) => prev.join(st),
                });
                return;
            }
        }
        self.ok = false;
    }

    fn walk_assign(
        &mut self,
        name: &str,
        rhs: &Expr,
        state: &mut MultiObjFlowState,
        assigned_others: &mut HashSet<String>,
    ) {
        if name == self.var {
            match rhs {
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.check_expr(v, state);
                    }
                    *state = MultiObjFlowState {
                        assigned: true,
                        copy_active: false,
                        copy_dirty: false,
                    };
                }
                Expr::Ident(other) if self.copy_sources.contains(other) => {
                    if !assigned_others.contains(other) {
                        self.ok = false;
                    }
                    *state = MultiObjFlowState {
                        assigned: true,
                        copy_active: true,
                        copy_dirty: false,
                    };
                }
                _ => {
                    self.ok = false;
                }
            }
        } else {
            self.check_expr(rhs, state);
            if self.copy_sources.contains(name) {
                assigned_others.insert(name.to_owned());
            }
        }
    }

    fn walk_stmts(
        &mut self,
        stmts: &[Stmt],
        mut state: MultiObjFlowState,
        assigned_others: &mut HashSet<String>,
    ) -> Option<MultiObjFlowState> {
        for stmt in stmts {
            if !self.ok {
                return None;
            }
            match stmt {
                Stmt::FunctionDecl { .. }
                | Stmt::Let(_, None)
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    self.walk_assign(name, rhs, &mut state, assigned_others);
                }
                Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                    self.walk_assign(name, rhs, &mut state, assigned_others);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        if let Some(rhs) = init {
                            self.walk_assign(name, rhs, &mut state, assigned_others);
                        }
                    }
                }
                Stmt::ExprStmt(e) => {
                    self.check_expr(e, &mut state);
                }
                Stmt::Return(opt) => {
                    if let Some(e) = opt {
                        self.check_expr(e, &mut state);
                    }
                    return None;
                }
                Stmt::Throw(e) => {
                    self.check_expr(e, &mut state);
                    return None;
                }
                Stmt::Break(lbl) => {
                    self.record_break(lbl.as_deref(), state);
                    return None;
                }
                Stmt::Continue(_) => {
                    return None;
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.check_expr(cond, &mut state);
                    let mut then_others = assigned_others.clone();
                    let then_out = self.walk_stmts(then_b, state, &mut then_others);
                    let mut else_others = assigned_others.clone();
                    let else_out = match else_b {
                        Some(es) => self.walk_stmts(es, state, &mut else_others),
                        None => Some(state),
                    };
                    match (then_out, else_out) {
                        (Some(t), Some(e)) => {
                            state = t.join(e);
                            assigned_others
                                .retain(|k| then_others.contains(k) && else_others.contains(k));
                        }
                        (Some(t), None) => {
                            state = t;
                            *assigned_others = then_others;
                        }
                        (None, Some(e)) => {
                            state = e;
                            *assigned_others = else_others;
                        }
                        (None, None) => return None,
                    }
                }
                Stmt::Block(inner) => {
                    state = self.walk_stmts(inner, state, assigned_others)?;
                }
                Stmt::Labeled(lbl, inner) => {
                    let is_loop = matches!(inner.as_ref(), Stmt::While(..) | Stmt::LoopForever(..));
                    if is_loop
                        && !stmts_mention_ident(std::slice::from_ref(inner.as_ref()), self.var)
                    {
                        if state.copy_active {
                            state.copy_dirty = true;
                        }
                        continue;
                    }
                    self.breaks.push((Some(lbl.clone()), None));
                    let fall = self.walk_stmts(
                        std::slice::from_ref(inner.as_ref()),
                        state,
                        assigned_others,
                    );
                    let (_, broke) = self.breaks.pop().expect("balanced");
                    state = match (fall, broke) {
                        (Some(a), Some(b)) => a.join(b),
                        (Some(a), None) => a,
                        (None, Some(b)) => b,
                        (None, None) => return None,
                    };
                }
                Stmt::Switch(disc, cases) => {
                    self.check_expr(disc, &mut state);
                    self.breaks.push((None, None));
                    let mut has_default = false;
                    let mut cur_fall: Option<MultiObjFlowState> = None;
                    for case in cases {
                        let (is_def, body_s) = match case {
                            SwitchCase::Default { body } => (true, body.as_slice()),
                            SwitchCase::Cases { body, .. } => (false, body.as_slice()),
                        };
                        if is_def {
                            has_default = true;
                        }
                        let entry = match cur_fall {
                            Some(prev) => prev.join(state),
                            None => state,
                        };
                        let mut case_others = assigned_others.clone();
                        cur_fall = self.walk_stmts(body_s, entry, &mut case_others);
                    }
                    let (_, broke) = self.breaks.pop().expect("balanced");
                    let mut exit = match (cur_fall, broke) {
                        (Some(a), Some(b)) => Some(a.join(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    if !has_default {
                        exit = Some(match exit {
                            Some(ex) => ex.join(state),
                            None => state,
                        });
                    }
                    state = exit?;
                }
                Stmt::While(cond, inner) => {
                    if !stmts_mention_ident(std::slice::from_ref(stmt), self.var) {
                        if state.copy_active
                            && (expr_has_call_or_heap_write(cond)
                                || stmts_have_call_or_heap_write(inner))
                        {
                            state.copy_dirty = true;
                        }
                        continue;
                    }
                    self.check_expr(cond, &mut state);
                    self.breaks.push((None, None));
                    let mut loop_others = assigned_others.clone();
                    let after1 = self.walk_stmts(inner, state, &mut loop_others);
                    if let Some(back) = after1 {
                        let joined = state.join(back);
                        let mut check_cond_state = joined;
                        self.check_expr(cond, &mut check_cond_state);
                        let mut loop_others2 = assigned_others.clone();
                        let _ = self.walk_stmts(inner, check_cond_state, &mut loop_others2);
                        state = check_cond_state;
                    }
                    let (_, broke) = self.breaks.pop().expect("balanced");
                    if let Some(b) = broke {
                        state = state.join(b);
                    }
                }
                Stmt::LoopForever(inner) => {
                    if !stmts_mention_ident(std::slice::from_ref(stmt), self.var) {
                        if state.copy_active && stmts_have_call_or_heap_write(inner) {
                            state.copy_dirty = true;
                        }
                        continue;
                    }
                    self.breaks.push((None, None));
                    let mut loop_others = assigned_others.clone();
                    let after1 = self.walk_stmts(inner, state, &mut loop_others);
                    if let Some(back) = after1 {
                        let joined = state.join(back);
                        let mut loop_others2 = assigned_others.clone();
                        let _ = self.walk_stmts(inner, joined, &mut loop_others2);
                    }
                    let (_, broke) = self.breaks.pop().expect("balanced");
                    state = broke?;
                }
                Stmt::TryCatch { .. } | Stmt::Import { .. } => {
                    if stmts_mention_ident(std::slice::from_ref(stmt), self.var) {
                        self.ok = false;
                        return None;
                    }
                    if state.copy_active {
                        state.copy_dirty = true;
                    }
                }
            }
        }
        Some(state)
    }
}

/// Verifies via structured forward dataflow that every read `var.sole` is definitely assigned and
/// never observes a `var = other` copy across an intervening call or heap write, and that every
/// `other` copied into `var` is definitely assigned before the copy.
fn verify_multi_write_obj_var(
    body: &[Stmt],
    var: &str,
    sole: &str,
    copy_sources: &HashSet<String>,
) -> bool {
    let mut checker = MultiObjChecker {
        var,
        sole,
        copy_sources,
        ok: true,
        breaks: Vec::new(),
    };
    let mut assigned_others = HashSet::new();
    let _ = checker.walk_stmts(body, MultiObjFlowState::default(), &mut assigned_others);
    checker.ok
}

fn is_simple_prop_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_' || first == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

fn unwrap_multi_obj_rhs(rhs: &mut Expr, sole: &str) -> bool {
    match rhs {
        Expr::Object(entries) => {
            let Some(pos) = entries.iter().position(|(k, _)| k == sole) else {
                return false;
            };
            let (_, val) = entries.swap_remove(pos);
            *rhs = val;
            true
        }
        Expr::Ident(other) => {
            let other_id = other.clone();
            *rhs = if is_simple_prop_ident(sole) {
                jsast::member(jsast::id(other_id), sole)
            } else {
                jsast::index(jsast::id(other_id), jsast::string(sole))
            };
            true
        }
        _ => false,
    }
}

struct MultiObjUnwrapper<'a> {
    approved: &'a BTreeMap<String, String>,
    changed: bool,
}

impl VisitMut for MultiObjUnwrapper<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => return,
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                if let Some(sole) = self.approved.get(name.as_str()) {
                    if unwrap_multi_obj_rhs(rhs, sole) {
                        self.changed = true;
                    }
                }
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if let Some(sole) = self.approved.get(name.as_str()) {
                    if unwrap_multi_obj_rhs(rhs, sole) {
                        self.changed = true;
                    }
                }
            }
            _ => {}
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Some((obj, prop)) = static_ident_prop_expr(expr) {
            if self.approved.get(obj).is_some_and(|sole| sole == prop) {
                *expr = Expr::Ident(obj.to_owned());
                self.changed = true;
                return;
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

/// Extends single-field object unwrap to multi-write locals across `if/else` / labeled-block joins
/// (e.g. `String` wrapper `{ s: expr }` assigned on multiple branches and read solely as `v.s`).
fn unwrap_multi_write_single_field_obj_lits(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
    shared_rw: Option<&LocalRwSummary>,
    shared_scan: Option<ObjWriteScan>,
) -> bool {
    let owned_rw;
    let rw = match shared_rw {
        Some(rw) => rw,
        None => {
            owned_rw = scan_local_rw_usage(body, Some(local_names));
            if owned_rw.has_raw {
                return false;
            }
            &owned_rw
        }
    };
    let write_scan =
        shared_scan.unwrap_or_else(|| scan_obj_write_candidates(body, local_names, rw, true));
    let total_decls = write_scan.total_decls;
    let safe_no_tdz = write_scan.safe_no_tdz;
    let single_write_obj_props = write_scan.single_write_obj_props;
    let mut disqualified = write_scan.multi_disqualified;

    let mut common_props: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut has_lit_write: HashSet<String> = HashSet::new();
    let mut stmt_write_count: HashMap<String, usize> = HashMap::new();
    let mut copy_sources_by_var: HashMap<String, HashSet<String>> = HashMap::new();

    visit_local_blocks(body, |stmts| {
        for stmt in stmts {
            let assign_pair = match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                    Some((n.as_str(), rhs.as_ref()))
                }
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => Some((n.as_str(), rhs)),
                _ => None,
            };
            let Some((name, rhs)) = assign_pair else {
                continue;
            };
            if !local_names.contains(name)
                || disqualified.contains(name)
                || total_decls.get(name).copied() != Some(1)
            {
                continue;
            }
            let Some(u) = rw.usage.get(name) else {
                continue;
            };
            if u.writes < 2 || u.reads == 0 || u.in_closure || u.shadowed {
                continue;
            }
            *stmt_write_count.entry(name.to_owned()).or_default() += 1;
            let write_props: Option<BTreeSet<String>> = match rhs {
                Expr::Object(entries) if is_valid_plain_obj_lit(entries) => {
                    has_lit_write.insert(name.to_owned());
                    Some(entries.iter().map(|(k, _)| k.as_str().to_owned()).collect())
                }
                Expr::Ident(other) if other != name => {
                    single_write_obj_props.get(other).cloned().inspect(|_| {
                        copy_sources_by_var
                            .entry(name.to_owned())
                            .or_default()
                            .insert(other.clone());
                    })
                }
                _ => None,
            };
            match write_props {
                None => {
                    disqualified.insert(name.to_owned());
                }
                Some(props) => {
                    common_props
                        .entry(name.to_owned())
                        .and_modify(|cur| cur.retain(|k| props.contains(k)))
                        .or_insert(props);
                }
            }
        }
    });

    let mut cands: BTreeMap<String, ObjLitProps> = common_props
        .into_iter()
        .filter(|(name, props)| {
            !disqualified.contains(name)
                && !props.is_empty()
                && has_lit_write.contains(name)
                && stmt_write_count.get(name).copied() == rw.usage.get(name).map(|u| u.writes)
        })
        .map(|(name, own_props)| {
            (
                name,
                ObjLitProps {
                    own_props,
                    num_init_props: BTreeSet::new(),
                },
            )
        })
        .collect();
    if cands.is_empty() {
        return false;
    }

    let audit = audit_obj_fields(body, &mut cands, &safe_no_tdz);
    if audit.single_read_fields.is_empty() {
        return false;
    }

    let mut pure_ok: BTreeSet<String> = audit.single_read_fields.keys().cloned().collect();
    visit_local_blocks(body, |stmts| {
        for stmt in stmts {
            let assign_pair = match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs)) => {
                    Some((n.as_str(), rhs.as_ref()))
                }
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => Some((n.as_str(), rhs)),
                _ => None,
            };
            let Some((name, Expr::Object(entries))) = assign_pair else {
                continue;
            };
            let Some(sole) = audit.single_read_fields.get(name) else {
                continue;
            };
            if !pure_ok.contains(name) {
                continue;
            }
            for (k, v) in entries {
                if k.as_str() != sole.as_str()
                    && !is_pure_non_throwing_overwrite_rhs(v, name, &safe_no_tdz, &cands)
                {
                    pure_ok.remove(name);
                    break;
                }
            }
        }
    });

    let mut approved: BTreeMap<String, String> = BTreeMap::new();
    let empty_copies = HashSet::new();
    for name in pure_ok {
        let sole = &audit.single_read_fields[&name];
        let copies = copy_sources_by_var.get(&name).unwrap_or(&empty_copies);
        if verify_multi_write_obj_var(body, &name, sole, copies) {
            approved.insert(name, sole.clone());
        }
    }
    if approved.is_empty() {
        return false;
    }

    let mut unwrapper = MultiObjUnwrapper {
        approved: &approved,
        changed: false,
    };
    for stmt in body.iter_mut() {
        unwrapper.visit_stmt_mut(stmt);
    }
    unwrapper.changed
}

// =============================================================================================
// Dead write-only local cell arrays (`H = []; H[0] = n;`)
// =============================================================================================

fn is_pure_array_lit(items: &[ArgOrElem]) -> bool {
    items
        .iter()
        .all(|it| it.as_value().is_some_and(|e| !expr_has_side_effect(e)))
}

/// Collects single-write, single-decl local variables initialized to a pure array literal.
fn collect_cell_array_candidates(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> HashSet<String> {
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut raw_cands: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
        }
        if !local_names.contains(name) {
            return;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if let Expr::Array(items) = rhs {
            if is_pure_array_lit(items) {
                raw_cands.insert(name.to_owned());
            }
        }
    });
    raw_cands.retain(|n| total_decls.get(n).copied() == Some(1));
    raw_cands
}

/// Filters `raw_cands` to those whose sole `H = [...]` definition dominates every read of `H`,
/// using a single `O(S)` backward suffix read count pass per block.
fn filter_dominating_array_defs(
    body: &[Stmt],
    raw_cands: &HashSet<String>,
    rw: &LocalRwSummary,
    allow_const_and_seq: bool,
    require_pure: bool,
) -> BTreeSet<String> {
    enum ArrDefSite {
        Whole {
            stmt_idx: usize,
            cand_id: usize,
        },
        Lets {
            stmt_idx: usize,
            decls: Vec<(usize, usize)>,
        },
        Seq {
            stmt_idx: usize,
            arms: Vec<(usize, usize)>,
        },
    }
    impl ArrDefSite {
        fn stmt_idx(&self) -> usize {
            match self {
                Self::Whole { stmt_idx, .. }
                | Self::Lets { stmt_idx, .. }
                | Self::Seq { stmt_idx, .. } => *stmt_idx,
            }
        }
    }

    let mut cands: BTreeSet<String> = BTreeSet::new();
    visit_local_blocks(body, |stmts| {
        let mut cand_id: HashMap<&str, usize> = HashMap::new();
        let mut cand_names: Vec<&str> = Vec::new();
        let mut cand_totals: Vec<usize> = Vec::new();
        let mut def_sites: Vec<ArrDefSite> = Vec::new();

        let mut intern = |name: &str| -> usize {
            let key = raw_cands
                .get(name)
                .map(String::as_str)
                .expect("name verified in raw_cands");
            *cand_id.entry(key).or_insert_with(|| {
                let next = cand_names.len();
                cand_names.push(key);
                cand_totals.push(rw.usage.get(key).map_or(0, |u| u.reads));
                next
            })
        };
        let items_ok = |items: &[ArgOrElem]| !require_pure || is_pure_array_lit(items);

        for (i, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Let(name, Some(Expr::Array(items)))
                    if raw_cands.contains(name.as_str()) && items_ok(items) =>
                {
                    let id = intern(name.as_str());
                    def_sites.push(ArrDefSite::Whole {
                        stmt_idx: i,
                        cand_id: id,
                    });
                }
                Stmt::Const(name, Expr::Array(items))
                    if allow_const_and_seq
                        && raw_cands.contains(name.as_str())
                        && items_ok(items) =>
                {
                    let id = intern(name.as_str());
                    def_sites.push(ArrDefSite::Whole {
                        stmt_idx: i,
                        cand_id: id,
                    });
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Expr::Array(items) = rhs.as_ref() {
                        if raw_cands.contains(name.as_str()) && items_ok(items) {
                            let id = intern(name.as_str());
                            def_sites.push(ArrDefSite::Whole {
                                stmt_idx: i,
                                cand_id: id,
                            });
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    let mut matched: Vec<(usize, usize)> = Vec::new();
                    for (idx, (name, init)) in decls.iter().enumerate() {
                        if let Some(Expr::Array(items)) = init {
                            if raw_cands.contains(name.as_str()) && items_ok(items) {
                                let id = intern(name.as_str());
                                matched.push((idx, id));
                            }
                        }
                    }
                    if !matched.is_empty() {
                        def_sites.push(ArrDefSite::Lets {
                            stmt_idx: i,
                            decls: matched,
                        });
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) if allow_const_and_seq => {
                    let mut matched: Vec<(usize, usize)> = Vec::new();
                    for (arm_idx, arm) in arms.iter().enumerate() {
                        let Expr::Assign(AssignTarget::Ident(name), rhs) = arm else {
                            continue;
                        };
                        let Expr::Array(items) = rhs.as_ref() else {
                            continue;
                        };
                        if raw_cands.contains(name.as_str()) && items_ok(items) {
                            let id = intern(name.as_str());
                            matched.push((arm_idx, id));
                        }
                    }
                    if !matched.is_empty() {
                        def_sites.push(ArrDefSite::Seq {
                            stmt_idx: i,
                            arms: matched,
                        });
                    }
                }
                _ => {}
            }
        }
        if def_sites.is_empty() {
            return;
        }

        let mut suffix_reads = vec![0usize; cand_names.len()];
        let mut def_cursor = def_sites.len();
        for j in (0..stmts.len()).rev() {
            if def_cursor > 0 && def_sites[def_cursor - 1].stmt_idx() == j {
                def_cursor -= 1;
                match &def_sites[def_cursor] {
                    ArrDefSite::Whole { cand_id: id, .. } => {
                        let id = *id;
                        let after = suffix_reads[id];
                        visit_ident_reads_stmt(&stmts[j], |id_name| {
                            if let Some(&cid) = cand_id.get(id_name) {
                                suffix_reads[cid] += 1;
                            }
                        });
                        if suffix_reads[id] == after && after == cand_totals[id] {
                            cands.insert(cand_names[id].to_owned());
                        }
                    }
                    ArrDefSite::Lets {
                        decls: decl_defs, ..
                    } => {
                        let Stmt::Lets(decls) = &stmts[j] else {
                            unreachable!("ArrDefSite::Lets only recorded for Stmt::Lets")
                        };
                        let after_stmt: Vec<usize> =
                            decl_defs.iter().map(|&(_, id)| suffix_reads[id]).collect();
                        let mut reads_up_to = vec![0usize; decl_defs.len()];
                        let mut def_pos = 0usize;
                        for (idx, (_, init)) in decls.iter().enumerate() {
                            if let Some(e) = init {
                                visit_ident_reads_expr(e, |id_name| {
                                    if let Some(&cid) = cand_id.get(id_name) {
                                        suffix_reads[cid] += 1;
                                    }
                                });
                            }
                            while def_pos < decl_defs.len() && decl_defs[def_pos].0 == idx {
                                let id = decl_defs[def_pos].1;
                                reads_up_to[def_pos] = suffix_reads[id] - after_stmt[def_pos];
                                def_pos += 1;
                            }
                        }
                        for (&(_, id), up_to) in decl_defs.iter().zip(reads_up_to) {
                            if up_to == 0 && suffix_reads[id] == cand_totals[id] {
                                cands.insert(cand_names[id].to_owned());
                            }
                        }
                    }
                    ArrDefSite::Seq { arms: arm_defs, .. } => {
                        let Stmt::ExprStmt(Expr::Seq(arms)) = &stmts[j] else {
                            unreachable!("ArrDefSite::Seq only recorded for Expr::Seq")
                        };
                        let after_stmt: Vec<usize> =
                            arm_defs.iter().map(|&(_, id)| suffix_reads[id]).collect();
                        let mut reads_up_to = vec![0usize; arm_defs.len()];
                        let mut def_pos = 0usize;
                        for (arm_idx, arm) in arms.iter().enumerate() {
                            visit_ident_reads_expr(arm, |id_name| {
                                if let Some(&cid) = cand_id.get(id_name) {
                                    suffix_reads[cid] += 1;
                                }
                            });
                            while def_pos < arm_defs.len() && arm_defs[def_pos].0 == arm_idx {
                                let id = arm_defs[def_pos].1;
                                reads_up_to[def_pos] = suffix_reads[id] - after_stmt[def_pos];
                                def_pos += 1;
                            }
                        }
                        for (&(_, id), up_to) in arm_defs.iter().zip(reads_up_to) {
                            if up_to == 0 && suffix_reads[id] == cand_totals[id] {
                                cands.insert(cand_names[id].to_owned());
                            }
                        }
                    }
                }
            } else {
                visit_ident_reads_stmt(&stmts[j], |id_name| {
                    if let Some(&cid) = cand_id.get(id_name) {
                        suffix_reads[cid] += 1;
                    }
                });
            }
        }
    });
    cands
}

/// Filters `raw_cands` to those whose sole `H = [...]` definition dominates every read of `H`.
fn filter_dominating_cell_arrays(
    body: &[Stmt],
    raw_cands: &HashSet<String>,
    rw: &LocalRwSummary,
) -> BTreeSet<String> {
    filter_dominating_array_defs(body, raw_cands, rw, true, true)
}

/// Audits every reference to `cands`, disqualifying any local used outside standalone
/// `H[u32_lit] = rhs` stores.
fn audit_write_only_cell_arrays(body: &[Stmt], cands: &mut BTreeSet<String>) {
    struct CellAudit<'a> {
        cands: &'a mut BTreeSet<String>,
    }
    impl CellAudit<'_> {
        fn check_standalone_store(&mut self, expr: &Expr) -> bool {
            let Expr::Assign(AssignTarget::Index(arr, idx), rhs) = expr else {
                return false;
            };
            let Expr::Ident(name) = arr.as_ref() else {
                return false;
            };
            if !self.cands.contains(name) {
                return false;
            }
            if exact_u32(idx).is_none() {
                self.cands.remove(name);
                self.visit_expr(idx);
                self.visit_expr(rhs);
                return true;
            }
            // Visit RHS so any mention/escape of `name` inside `rhs` disqualifies it.
            self.visit_expr(rhs);
            true
        }
    }
    impl Visit for CellAudit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for arm in arms {
                        if !self.check_standalone_store(arm) {
                            self.visit_expr(arm);
                        }
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if !self.check_standalone_store(expr) {
                        self.visit_expr(expr);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.cands.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.cands.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut audit = CellAudit { cands };
    audit.visit_stmts(body);
}

fn rewrite_dead_cell_arm(arm: &mut Expr, cands: &BTreeSet<String>) -> Option<bool> {
    match arm {
        Expr::Assign(AssignTarget::Ident(name), _) if cands.contains(name) => Some(true),
        Expr::Assign(AssignTarget::Index(arr, _), rhs) if matches!(arr.as_ref(), Expr::Ident(name) if cands.contains(name)) => {
            if expr_has_side_effect(rhs) {
                let taken = std::mem::replace(rhs.as_mut(), Expr::Undefined);
                *arm = taken;
                Some(false)
            } else {
                Some(true)
            }
        }
        _ => None,
    }
}

/// Drops `H = [...]` definitions and strips `H[k] = rhs` stores (preserving side-effecting `rhs`).
fn strip_dead_cell_arrays(body: &mut Vec<Stmt>, cands: &BTreeSet<String>) -> bool {
    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        let mut write_idx = 0usize;
        for read_idx in 0..stmts.len() {
            let mut drop_stmt = false;
            match &mut stmts[read_idx] {
                Stmt::Let(name, init) if cands.contains(name) && init.is_some() => {
                    *init = None;
                    changed = true;
                }
                Stmt::Const(name, _) if cands.contains(name) => {
                    drop_stmt = true;
                    changed = true;
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls.iter_mut() {
                        if cands.contains(name) && init.is_some() {
                            *init = None;
                            changed = true;
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    let mut arm_write = 0usize;
                    let orig_len = arms.len();
                    for arm_read in 0..orig_len {
                        let mut drop_arm = false;
                        if let Some(should_drop) = rewrite_dead_cell_arm(&mut arms[arm_read], cands)
                        {
                            changed = true;
                            drop_arm = should_drop;
                        }
                        if !drop_arm {
                            if arm_write != arm_read {
                                arms.swap(arm_write, arm_read);
                            }
                            arm_write += 1;
                        }
                    }
                    arms.truncate(arm_write);
                    if arms.is_empty() {
                        drop_stmt = true;
                    } else if arms.len() == 1 && orig_len != 1 {
                        let sole = arms.pop().expect("single arm");
                        stmts[read_idx] = Stmt::ExprStmt(sole);
                    }
                }
                Stmt::ExprStmt(expr) => {
                    if let Some(should_drop) = rewrite_dead_cell_arm(expr, cands) {
                        changed = true;
                        drop_stmt = should_drop;
                    }
                }
                _ => {}
            }
            if !drop_stmt {
                if write_idx != read_idx {
                    stmts.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        stmts.truncate(write_idx);
    });
    changed
}

/// Removes non-escaping, write-only local cell arrays initialized by a single dominating pure
/// array literal (`H = []` / `let H = []`) whose only other occurrences are standalone constant
/// index stores `H[0] = rhs` (preserving `rhs` whenever it may have side effects).
pub(super) fn remove_dead_write_only_cell_arrays(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let raw_cands = collect_cell_array_candidates(body, local_names, &rw);
    if raw_cands.is_empty() {
        return false;
    }
    let mut cands = filter_dominating_cell_arrays(body, &raw_cands, &rw);
    if cands.is_empty() {
        return false;
    }
    audit_write_only_cell_arrays(body, &mut cands);
    if cands.is_empty() {
        return false;
    }
    strip_dead_cell_arrays(body, &cands)
}

// =============================================================================================
// Non-escaping single-slot local cell array unboxing (`k = []; k[0] = v; ... k[0]`)
// =============================================================================================

struct SingleSlotCellAudit<'a> {
    cands: &'a mut BTreeSet<String>,
    used_slot_zero: HashSet<String>,
}

impl Visit for SingleSlotCellAudit<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Let(name, Some(rhs)) if self.cands.contains(name) => {
                if let Expr::Array(items) = rhs {
                    for it in items {
                        self.visit_expr(it.expr());
                    }
                } else {
                    self.cands.remove(name);
                    self.visit_expr(rhs);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(rhs) = init {
                        if self.cands.contains(name) {
                            if let Expr::Array(items) = rhs {
                                for it in items {
                                    self.visit_expr(it.expr());
                                }
                            } else {
                                self.cands.remove(name);
                                self.visit_expr(rhs);
                            }
                        } else {
                            self.visit_expr(rhs);
                        }
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                if self.cands.contains(name) =>
            {
                if let Expr::Array(items) = rhs.as_ref() {
                    for it in items {
                        self.visit_expr(it.expr());
                    }
                } else {
                    self.cands.remove(name);
                    self.visit_expr(rhs);
                }
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {}
            // Calling `k[0](args)` binds `this = k`, whereas `k(args)` binds `this = undefined`.
            Expr::Call(callee, args) => {
                if let Expr::Index(arr, _) = callee.as_ref() {
                    if let Expr::Ident(id) = arr.as_ref() {
                        self.cands.remove(id);
                    }
                }
                self.visit_expr(callee);
                for arg in args {
                    self.visit_expr(arg.expr());
                }
            }
            Expr::Assign(AssignTarget::Index(arr, idx), rhs)
            | Expr::CompoundAssign(_, AssignTarget::Index(arr, idx), rhs) => {
                if let Expr::Ident(id) = arr.as_ref() {
                    if self.cands.contains(id) && exact_u32(idx) == Some(0) {
                        self.used_slot_zero.insert(id.clone());
                        self.visit_expr(rhs);
                        return;
                    }
                }
                self.visit_expr(arr);
                self.visit_expr(idx);
                self.visit_expr(rhs);
            }
            Expr::Index(arr, idx) => {
                if let Expr::Ident(id) = arr.as_ref() {
                    if self.cands.contains(id) && exact_u32(idx) == Some(0) {
                        self.used_slot_zero.insert(id.clone());
                        return;
                    }
                }
                self.visit_expr(arr);
                self.visit_expr(idx);
            }
            Expr::Ident(id) => {
                self.cands.remove(id);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

struct SingleSlotCellUnboxer<'a> {
    cands: &'a BTreeSet<String>,
    changed: bool,
}

impl SingleSlotCellUnboxer<'_> {
    fn unwrap_array_init(rhs: &mut Expr) -> bool {
        let Expr::Array(items) = rhs else {
            return false;
        };
        let replacement = match items.len() {
            0 => Expr::Undefined,
            1 => match items.pop() {
                Some(ArgOrElem::Value(e)) => e,
                _ => return false,
            },
            _ => return false,
        };
        *rhs = replacement;
        true
    }
}

impl VisitMut for SingleSlotCellUnboxer<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => return,
            Stmt::Let(name, Some(rhs)) if self.cands.contains(name) => {
                if Self::unwrap_array_init(rhs) {
                    self.changed = true;
                }
                self.visit_expr_mut(rhs);
                return;
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(rhs) = init {
                        if self.cands.contains(name) && Self::unwrap_array_init(rhs) {
                            self.changed = true;
                        }
                        self.visit_expr_mut(rhs);
                    }
                }
                return;
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                if self.cands.contains(name) =>
            {
                if Self::unwrap_array_init(rhs) {
                    self.changed = true;
                }
                self.visit_expr_mut(rhs);
                return;
            }
            _ => {}
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Arrow(..) => return,
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Index(arr, idx) = lhs {
                    if let Expr::Ident(id) = arr.as_ref() {
                        if self.cands.contains(id) && exact_u32(idx) == Some(0) {
                            let ident = id.clone();
                            *lhs = AssignTarget::Ident(ident);
                            self.changed = true;
                            self.visit_expr_mut(rhs);
                            return;
                        }
                    }
                }
            }
            Expr::Index(arr, idx) => {
                if let Expr::Ident(id) = arr.as_ref() {
                    if self.cands.contains(id) && exact_u32(idx) == Some(0) {
                        let ident = id.clone();
                        *expr = Expr::Ident(ident);
                        self.changed = true;
                        return;
                    }
                }
            }
            _ => {}
        }
        jsast::walk_expr_mut(self, expr);
    }
}

/// Unboxes non-escaping single-slot local cell arrays (`k = []` or `k = [v0]`) whose single
/// dominating initialization is never `const` and whose only other occurrences are slot-0 reads
/// (`k[0]`) and writes (`k[0] = rhs` / `k[0] op= rhs`, never `k[0](...)` calls), rewriting them
/// to plain scalar locals (`k = void 0` / `k = v0`, `k = rhs`, `k`).
pub(super) fn unbox_single_slot_cell_arrays(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut raw_cands: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
        }
        if !local_names.contains(name) {
            return;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) => e,
            _ => return,
        };
        if let Expr::Array(items) = rhs {
            let valid_len =
                items.is_empty() || (items.len() == 1 && matches!(items[0], ArgOrElem::Value(_)));
            if valid_len {
                raw_cands.insert(name.to_owned());
            }
        }
    });
    raw_cands.retain(|n| total_decls.get(n).copied() == Some(1));
    if raw_cands.is_empty() {
        return false;
    }

    // Require the sole `k = []` / `k = [v0]` statement to dominate all reads of `k`.
    let mut cands = filter_dominating_array_defs(body, &raw_cands, &rw, false, false);
    if cands.is_empty() {
        return false;
    }

    let mut audit = SingleSlotCellAudit {
        cands: &mut cands,
        used_slot_zero: HashSet::new(),
    };
    audit.visit_stmts(body);
    let used_slot_zero = audit.used_slot_zero;
    cands.retain(|n| used_slot_zero.contains(n));
    if cands.is_empty() {
        return false;
    }

    let mut unboxer = SingleSlotCellUnboxer {
        cands: &cands,
        changed: false,
    };
    for stmt in body.iter_mut() {
        unboxer.visit_stmt_mut(stmt);
    }
    unboxer.changed
}

// =============================================================================================
// Redundant unaliased `{ buf: v.buf, len: v.len }` NativeVec wrapper elision
// =============================================================================================

fn is_native_vec_obj_lit(entries: &[(jsast::PropKey, Expr)]) -> bool {
    entries.len() == 2 && entries[0].0 == "buf" && entries[1].0 == "len"
}

fn match_native_vec_rewrap(expr: &Expr) -> Option<&str> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if !is_native_vec_obj_lit(entries) {
        return None;
    }
    let Expr::Member(b_obj, b_prop) = &entries[0].1 else {
        return None;
    };
    let Expr::Member(l_obj, l_prop) = &entries[1].1 else {
        return None;
    };
    if b_prop != "buf" || l_prop != "len" {
        return None;
    }
    match (b_obj.as_ref(), l_obj.as_ref()) {
        (Expr::Ident(a), Expr::Ident(b)) if a == b => Some(a.as_str()),
        _ => None,
    }
}

fn match_self_rewrap_stmt(stmt: &Stmt) -> Option<&str> {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) = stmt else {
        return None;
    };
    (match_native_vec_rewrap(rhs) == Some(name.as_str())).then_some(name.as_str())
}

fn extract_native_vec_def_name(stmt: &Stmt) -> Option<&str> {
    match stmt {
        Stmt::Let(name, Some(Expr::Object(entries))) | Stmt::Const(name, Expr::Object(entries))
            if is_native_vec_obj_lit(entries) =>
        {
            Some(name.as_str())
        }
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
            if let Expr::Object(entries) = rhs.as_ref() {
                if is_native_vec_obj_lit(entries) {
                    return Some(name.as_str());
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Default)]
struct NativeVecStmtState {
    touched: bool,
    escaped: bool,
    invalid_rewrap: bool,
    rewraps: usize,
    total_reads: usize,
}

/// Single-pass per-statement scan computing both escape status (outside nested closures) and
/// non-loop `{ buf: v.buf, len: v.len }` rewrap counts for all currently active NativeVec
/// candidates simultaneously.
struct NativeVecStmtScan<'a> {
    cand_map: &'a HashMap<&'a str, usize>,
    active: &'a [bool],
    states: &'a mut [NativeVecStmtState],
    touched_ids: &'a mut Vec<usize>,
    in_closure: bool,
    in_loop: bool,
}

impl NativeVecStmtScan<'_> {
    #[inline]
    fn active_id(&self, name: &str) -> Option<usize> {
        self.cand_map
            .get(name)
            .copied()
            .filter(|&id| self.active[id])
    }

    #[inline]
    fn state_mut(&mut self, id: usize) -> &mut NativeVecStmtState {
        let st = &mut self.states[id];
        if !st.touched {
            st.touched = true;
            self.touched_ids.push(id);
        }
        st
    }
}

impl Visit for NativeVecStmtScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {
                let prev = self.in_closure;
                self.in_closure = true;
                jsast::walk_stmt(self, stmt);
                self.in_closure = prev;
            }
            Stmt::While(..) | Stmt::LoopForever(..) => {
                let prev = self.in_loop;
                self.in_loop = true;
                jsast::walk_stmt(self, stmt);
                self.in_loop = prev;
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Arrow(..) => {
                let prev = self.in_closure;
                self.in_closure = true;
                jsast::walk_expr(self, expr);
                self.in_closure = prev;
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                if let Expr::Member(obj, _) = callee.as_ref() {
                    if let Expr::Ident(id_name) = obj.as_ref() {
                        if let Some(id) = self.active_id(id_name) {
                            let in_cl = self.in_closure;
                            let st = self.state_mut(id);
                            st.total_reads += 1;
                            if !in_cl {
                                st.escaped = true;
                            }
                            for a in args {
                                self.visit_expr(a.expr());
                            }
                            return;
                        }
                    }
                }
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a.expr());
                }
            }
            Expr::Member(obj, prop) => {
                if let Expr::Ident(id_name) = obj.as_ref() {
                    if let Some(id) = self.active_id(id_name) {
                        let in_cl = self.in_closure;
                        let st = self.state_mut(id);
                        st.total_reads += 1;
                        if !in_cl && prop != "buf" && prop != "len" {
                            st.escaped = true;
                        }
                        return;
                    }
                }
                self.visit_expr(obj);
            }
            Expr::Assign(lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(id_name) => {
                        if let Some(id) = self.active_id(id_name) {
                            self.state_mut(id).invalid_rewrap = true;
                        }
                    }
                    AssignTarget::Member { object: obj, prop } => {
                        if let Expr::Ident(id_name) = obj.as_ref() {
                            if let Some(id) = self.active_id(id_name) {
                                let in_cl = self.in_closure;
                                let st = self.state_mut(id);
                                st.invalid_rewrap = true;
                                if !in_cl && prop != "buf" && prop != "len" {
                                    st.escaped = true;
                                }
                            } else {
                                self.visit_assign_target(lhs);
                            }
                        } else {
                            self.visit_assign_target(lhs);
                        }
                    }
                    AssignTarget::Index(obj, idx) => {
                        if let Expr::Ident(id_name) = obj.as_ref() {
                            if let Some(id) = self.active_id(id_name) {
                                let in_cl = self.in_closure;
                                let st = self.state_mut(id);
                                st.invalid_rewrap = true;
                                if !in_cl {
                                    st.escaped = true;
                                }
                                self.visit_expr(idx);
                            } else {
                                self.visit_assign_target(lhs);
                            }
                        } else {
                            self.visit_assign_target(lhs);
                        }
                    }
                }
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(id_name) => {
                        if let Some(id) = self.active_id(id_name) {
                            let in_cl = self.in_closure;
                            let st = self.state_mut(id);
                            st.invalid_rewrap = true;
                            if !in_cl {
                                st.escaped = true;
                            }
                        }
                    }
                    AssignTarget::Member { object: obj, prop } => {
                        if let Expr::Ident(id_name) = obj.as_ref() {
                            if let Some(id) = self.active_id(id_name) {
                                let in_cl = self.in_closure;
                                let st = self.state_mut(id);
                                st.invalid_rewrap = true;
                                if !in_cl && prop != "buf" && prop != "len" {
                                    st.escaped = true;
                                }
                            } else {
                                self.visit_assign_target(lhs);
                            }
                        } else {
                            self.visit_assign_target(lhs);
                        }
                    }
                    AssignTarget::Index(obj, idx) => {
                        if let Expr::Ident(id_name) = obj.as_ref() {
                            if let Some(id) = self.active_id(id_name) {
                                let in_cl = self.in_closure;
                                let st = self.state_mut(id);
                                st.invalid_rewrap = true;
                                if !in_cl {
                                    st.escaped = true;
                                }
                                self.visit_expr(idx);
                            } else {
                                self.visit_assign_target(lhs);
                            }
                        } else {
                            self.visit_assign_target(lhs);
                        }
                    }
                }
                self.visit_expr(rhs);
            }
            Expr::Object(_) => {
                if let Some(id_name) = match_native_vec_rewrap(expr) {
                    if let Some(id) = self.active_id(id_name) {
                        let blocked = self.in_loop || self.in_closure;
                        let st = self.state_mut(id);
                        if blocked {
                            st.invalid_rewrap = true;
                        } else {
                            st.rewraps += 1;
                            st.total_reads += 2;
                        }
                        return;
                    }
                }
                jsast::walk_expr(self, expr);
            }
            Expr::Ident(id_name) => {
                if let Some(id) = self.active_id(id_name) {
                    let in_cl = self.in_closure;
                    let st = self.state_mut(id);
                    st.total_reads += 1;
                    if !in_cl {
                        st.escaped = true;
                    }
                }
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

fn replace_native_vec_rewraps_in_stmt(
    stmt: &mut Stmt,
    targets: &HashMap<&str, usize>,
    replaced: &mut Vec<usize>,
) {
    struct Replacer<'a> {
        targets: &'a HashMap<&'a str, usize>,
        replaced: &'a mut Vec<usize>,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(
                stmt,
                Stmt::FunctionDecl { .. } | Stmt::While(..) | Stmt::LoopForever(..)
            ) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some(name) = match_native_vec_rewrap(expr) {
                if let Some(&id) = self.targets.get(name) {
                    *expr = Expr::Ident(name.to_owned());
                    self.replaced.push(id);
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Replacer { targets, replaced }.visit_stmt_mut(stmt);
}

/// Eliminates redundant `{ buf: v.buf, len: v.len }` NativeVec wrapper allocations when `v` is a
/// fresh, uniquely-owned local `{ buf, len }` object that has not yet escaped:
/// 1. Deletes self-rewrap `v = { buf: v.buf, len: v.len };` before any escape of `v`.
/// 2. Replaces a terminal move-rewrap `{ buf: v.buf, len: v.len }` (e.g. `terms: { buf: g.buf,
///    len: g.len }`) with `v` when `v` has no remaining uses afterwards and the rewrap is not
///    inside a loop or closure.
pub(super) fn elide_redundant_native_vec_rewraps(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut fresh_defs: HashMap<String, usize> = HashMap::new();
    let mut invalid_writes: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
        }
        if !local_names.contains(name) {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {}
            LocalWrite::Assign(rhs) if match_native_vec_rewrap(rhs) == Some(name) => {}
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                if let Expr::Object(entries) = rhs {
                    if is_native_vec_obj_lit(entries) && !expr_reads_ident(rhs, name) {
                        *fresh_defs.entry(name.to_owned()).or_default() += 1;
                        return;
                    }
                }
                invalid_writes.insert(name.to_owned());
            }
            _ => {
                invalid_writes.insert(name.to_owned());
            }
        }
    });

    let mut cands: HashSet<String> = fresh_defs
        .into_iter()
        .filter_map(|(name, defs)| {
            let u = rw.usage.get(&name)?;
            (defs == 1
                && !invalid_writes.contains(&name)
                && total_decls.get(&name).copied() == Some(1)
                && !u.in_closure
                && !u.shadowed
                && u.reads >= 2)
                .then_some(name)
        })
        .collect();
    if cands.is_empty() {
        return false;
    }

    // Disqualify any candidate that receives a non-`buf`/`len` property write or dynamic index
    // write anywhere in the function (which would mean `{ buf: v.buf, len: v.len }` drops keys).
    struct PropWriteAudit<'a> {
        cands: &'a mut HashSet<String>,
    }
    impl Visit for PropWriteAudit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                match lhs {
                    AssignTarget::Member { object: obj, prop }
                        if prop != "buf" && prop != "len" =>
                    {
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.cands.remove(id);
                        }
                    }
                    AssignTarget::Index(obj, _) => {
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.cands.remove(id);
                        }
                    }
                    _ => {}
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut prop_audit = PropWriteAudit { cands: &mut cands };
    prop_audit.visit_stmts(body);
    if cands.is_empty() {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        let mut cand_id: HashMap<String, usize> = HashMap::new();
        let mut cand_names: Vec<String> = Vec::new();
        let mut def_at_stmt: Vec<(usize, usize)> = Vec::new();
        for (def_idx, stmt) in stmts.iter().enumerate() {
            let Some(cand_name) = extract_native_vec_def_name(stmt) else {
                continue;
            };
            if !cands.contains(cand_name) || cand_id.contains_key(cand_name) {
                continue;
            }
            let id = cand_names.len();
            cand_names.push(cand_name.to_owned());
            cand_id.insert(cand_name.to_owned(), id);
            def_at_stmt.push((def_idx, id));
        }
        if def_at_stmt.is_empty() {
            return;
        }

        // Pass 1 (O(S) backward suffix scan): compute exact trailing read/write counts after
        // each definition and each candidate's final use/write statement index.
        let m = cand_names.len();
        let mut suffix_reads = vec![0usize; m];
        let mut suffix_writes = vec![0usize; m];
        let mut last_use_or_write = vec![usize::MAX; m];
        let mut reads_after_def = vec![0usize; m];
        let mut writes_after_def = vec![0usize; m];
        let mut def_cursor = def_at_stmt.len();
        for j in (0..stmts.len()).rev() {
            if def_cursor > 0 && def_at_stmt[def_cursor - 1].0 == j {
                def_cursor -= 1;
                let id = def_at_stmt[def_cursor].1;
                reads_after_def[id] = suffix_reads[id];
                writes_after_def[id] = suffix_writes[id];
            }
            visit_ident_reads_stmt(&stmts[j], |id_name| {
                if let Some(&id) = cand_id.get(id_name) {
                    suffix_reads[id] += 1;
                    if last_use_or_write[id] == usize::MAX {
                        last_use_or_write[id] = j;
                    }
                }
            });
            visit_local_writes_stmts(std::slice::from_ref(&stmts[j]), |w_name, kind, ctx| {
                if ctx.scope.is_direct() && !matches!(kind, LocalWrite::LetUninit) {
                    if let Some(&id) = cand_id.get(w_name) {
                        suffix_writes[id] += 1;
                        if last_use_or_write[id] == usize::MAX {
                            last_use_or_write[id] = j;
                        }
                    }
                }
            });
        }

        let mut eligible = vec![false; m];
        let mut eligible_map: HashMap<&str, usize> = HashMap::new();
        for id in 0..m {
            if rw.usage.get(&cand_names[id]).is_some_and(|u| {
                reads_after_def[id] == u.reads && writes_after_def[id] + 1 == u.writes
            }) {
                eligible[id] = true;
                eligible_map.insert(cand_names[id].as_str(), id);
            }
        }
        if eligible_map.is_empty() {
            return;
        }

        // Pass 2 (O(S) single forward scan over all active candidates): drop pre-escape self-
        // rewraps and replace terminal non-loop move-rewraps with zero trailing uses/writes.
        let mut active = vec![false; m];
        let mut active_count = 0usize;
        let mut states = vec![NativeVecStmtState::default(); m];
        let mut touched_ids: Vec<usize> = Vec::new();
        let mut drop_indices: BTreeSet<usize> = BTreeSet::new();
        let mut fwd_def_cursor = 0usize;

        for (k, stmt) in stmts.iter_mut().enumerate() {
            if active_count > 0 {
                if let Some(self_name) = match_self_rewrap_stmt(stmt) {
                    if let Some(&id) = eligible_map.get(self_name) {
                        if active[id] {
                            drop_indices.insert(k);
                            changed = true;
                            continue;
                        }
                    }
                }

                touched_ids.clear();
                {
                    let mut scan = NativeVecStmtScan {
                        cand_map: &eligible_map,
                        active: &active,
                        states: &mut states,
                        touched_ids: &mut touched_ids,
                        in_closure: false,
                        in_loop: false,
                    };
                    scan.visit_stmt(stmt);
                }

                if !touched_ids.is_empty() {
                    let mut replace_targets: HashMap<&str, usize> = HashMap::new();
                    for &id in &touched_ids {
                        let st = states[id];
                        if last_use_or_write[id] == k
                            && !st.invalid_rewrap
                            && st.rewraps == 1
                            && st.total_reads == 2
                        {
                            replace_targets.insert(cand_names[id].as_str(), id);
                        }
                    }
                    if !replace_targets.is_empty() {
                        let mut replaced_ids: Vec<usize> =
                            Vec::with_capacity(replace_targets.len());
                        replace_native_vec_rewraps_in_stmt(
                            stmt,
                            &replace_targets,
                            &mut replaced_ids,
                        );
                        for id in replaced_ids {
                            if active[id] {
                                active[id] = false;
                                active_count -= 1;
                                changed = true;
                            }
                        }
                    }
                    for &id in &touched_ids {
                        if active[id] && (states[id].escaped || last_use_or_write[id] <= k) {
                            active[id] = false;
                            active_count -= 1;
                        }
                        states[id] = NativeVecStmtState::default();
                    }
                }
            }

            if fwd_def_cursor < def_at_stmt.len() && def_at_stmt[fwd_def_cursor].0 == k {
                let id = def_at_stmt[fwd_def_cursor].1;
                fwd_def_cursor += 1;
                if eligible[id] {
                    active[id] = true;
                    active_count += 1;
                }
            }
        }

        if !drop_indices.is_empty() {
            let mut idx = 0usize;
            stmts.retain(|_| {
                let keep = !drop_indices.contains(&idx);
                idx += 1;
                keep
            });
        }
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn locals_of(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn obj_lit_seq_and_large_block_backward_suffix_exactness() {
        // 1. `Seq` ordering: `a = { x: 1, y: 2 }, b = { z: a.x, w: 0 }; a.y = 3; b.w = 4; return b.z;`
        //    Both `a` (read in trailing arm `b = ...`) and `b` (read in trailing stmt) dominate all reads.
        let mut stmts = vec![
            jsast::lets(vec![("a".to_owned(), None), ("b".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Seq(vec![
                jsast::assign(
                    AssignTarget::ident("a"),
                    jsast::object_of(vec![("x", jsast::num(1)), ("y", jsast::num(2))]),
                ),
                jsast::assign(
                    AssignTarget::ident("b"),
                    jsast::object_of(vec![
                        ("z", jsast::member(jsast::id("a"), "x")),
                        ("w", jsast::num(0)),
                    ]),
                ),
            ])),
            jsast::assign_stmt(AssignTarget::member(jsast::id("a"), "y"), jsast::num(3)),
            jsast::assign_stmt(AssignTarget::member(jsast::id("b"), "w"), jsast::num(4)),
            Stmt::Return(Some(jsast::member(jsast::id("b"), "z"))),
        ];
        let locals = locals_of(&["a", "b"]);
        assert!(remove_dead_write_only_obj_fields(&mut stmts, &locals));
        let printed = jsast::stmt_to_string(&jsast::function("f", vec![], stmts));
        assert!(
            !printed.contains("a.y = 3") && !printed.contains("b.w = 4"),
            "both dead writes must be removed:\n{printed}"
        );

        // 2. Negative `Seq` ordering: `a = { x: b.z }, b = { z: 1, w: 2 }; b.w = 3; return a.x;`
        //    `b` is read BEFORE its def in the same `Seq`, so `b.w = 3` MUST NOT be removed.
        let mut neg = vec![
            jsast::lets(vec![("a".to_owned(), None), ("b".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Seq(vec![
                jsast::assign(
                    AssignTarget::ident("a"),
                    jsast::object_of(vec![("x", jsast::member(jsast::id("b"), "z"))]),
                ),
                jsast::assign(
                    AssignTarget::ident("b"),
                    jsast::object_of(vec![("z", jsast::num(1)), ("w", jsast::num(2))]),
                ),
            ])),
            jsast::assign_stmt(AssignTarget::member(jsast::id("b"), "w"), jsast::num(3)),
            Stmt::Return(Some(jsast::member(jsast::id("a"), "x"))),
        ];
        assert!(
            !remove_dead_write_only_obj_fields(&mut neg, &locals),
            "read of `b` before its Seq arm def must fail closed"
        );

        // 3. Large 200-object block exercises linear O(S) backward suffix scan.
        let mut big = Vec::new();
        let mut big_locals = HashSet::new();
        for i in 0..200 {
            let name = format!("o{i}");
            big_locals.insert(name.clone());
            big.push(Stmt::Let(
                name.clone(),
                Some(jsast::object_of(vec![
                    ("keep", jsast::num(i as f64)),
                    ("dead", jsast::num(0)),
                ])),
            ));
            big.push(jsast::assign_stmt(
                AssignTarget::member(jsast::id(&name), "dead"),
                jsast::num(1),
            ));
        }
        big.push(Stmt::Return(Some(jsast::member(jsast::id("o0"), "keep"))));
        assert!(remove_dead_write_only_obj_fields(&mut big, &big_locals));
        assert!(unwrap_single_field_read_obj_lits(&mut big, &big_locals));
        let printed_big = jsast::stmt_to_string(&jsast::function("big", vec![], big));
        assert!(!printed_big.contains(".dead = 1") && !printed_big.contains("o0.keep"));
    }

    #[test]
    fn cell_arrays_and_single_slot_unbox_lets_ordering_and_const_distinction() {
        // 1. `let a = [], b = a[0];` -> `a` dominates all reads, so single-slot unbox succeeds.
        let mut ok_lets = vec![
            Stmt::Lets(vec![
                ("a".to_owned(), Some(Expr::Array(vec![]))),
                (
                    "b".to_owned(),
                    Some(jsast::index(jsast::id("a"), jsast::num(0))),
                ),
            ]),
            Stmt::Return(Some(jsast::id("b"))),
        ];
        let locals = locals_of(&["a", "b"]);
        assert!(unbox_single_slot_cell_arrays(&mut ok_lets, &locals));
        let printed_ok = jsast::stmt_to_string(&jsast::function("f", vec![], ok_lets));
        assert!(
            !printed_ok.contains("a[0]") && printed_ok.contains("b = a"),
            "dominating Lets cell array must unbox:\n{printed_ok}"
        );

        // 2. Negative `let b = a[0], a = [];` -> read BEFORE def in `Lets` must fail closed.
        let mut bad_lets = vec![
            Stmt::Lets(vec![
                (
                    "b".to_owned(),
                    Some(jsast::index(jsast::id("a"), jsast::num(0))),
                ),
                ("a".to_owned(), Some(Expr::Array(vec![]))),
            ]),
            Stmt::Return(Some(jsast::id("b"))),
        ];
        assert!(!unbox_single_slot_cell_arrays(&mut bad_lets, &locals));

        // 3. `const c = []; c[0] = 1;`: dead write-only cell array removes it, while single-slot
        //    unbox rejects `const` bindings.
        let mut const_cell = vec![
            Stmt::Const("c".to_owned(), Expr::Array(vec![])),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("c"), jsast::num(0)),
                jsast::num(1),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("c"), jsast::num(0)))),
        ];
        let locals_c = locals_of(&["c"]);
        assert!(
            !unbox_single_slot_cell_arrays(&mut const_cell, &locals_c),
            "const single-slot cell array must not unbox to reassigned const"
        );

        let mut const_write_only = vec![
            Stmt::Const("c".to_owned(), Expr::Array(vec![])),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("c"), jsast::num(0)),
                jsast::num(42),
            ),
        ];
        assert!(remove_dead_write_only_cell_arrays(
            &mut const_write_only,
            &locals_c
        ));
        assert!(const_write_only.is_empty());
    }

    #[test]
    fn native_vec_rewraps_multi_candidate_self_terminal_and_escape_edge_cases() {
        let rewrap = |v: &str| {
            jsast::object_of(vec![
                ("buf", jsast::member(jsast::id(v), "buf")),
                ("len", jsast::member(jsast::id(v), "len")),
            ])
        };

        // Interleaved `a`, `b`, `c`:
        // - `a`: self-rewrap dropped + terminal move-rewrap replaced with `a`.
        // - `b`: escapes to `sink(b)` before self-rewrap -> self-rewrap MUST remain.
        // - `c`: rewrap inside `while` loop -> MUST NOT replace.
        let mut stmts = vec![
            jsast::lets(vec![
                ("a".to_owned(), None),
                ("b".to_owned(), None),
                ("c".to_owned(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("a"),
                jsast::object_of(vec![("buf", jsast::id("p1")), ("len", jsast::num(1))]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("b"),
                jsast::object_of(vec![("buf", jsast::id("p2")), ("len", jsast::num(2))]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::object_of(vec![("buf", jsast::id("p3")), ("len", jsast::num(3))]),
            ),
            jsast::assign_stmt(AssignTarget::ident("a"), rewrap("a")),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("b")])),
            jsast::assign_stmt(AssignTarget::ident("b"), rewrap("b")),
            Stmt::While(
                jsast::id("cond"),
                vec![Stmt::ExprStmt(jsast::call(
                    jsast::id("sink"),
                    vec![rewrap("c")],
                ))],
            ),
            Stmt::Return(Some(jsast::object_of(vec![
                ("a_out", rewrap("a")),
                ("b_out", jsast::id("b")),
            ]))),
        ];
        let locals = locals_of(&["a", "b", "c"]);
        assert!(elide_redundant_native_vec_rewraps(&mut stmts, &locals));
        let printed = jsast::stmt_to_string(&jsast::function(
            "f",
            vec![
                "p1".to_owned(),
                "p2".to_owned(),
                "p3".to_owned(),
                "cond".to_owned(),
            ],
            stmts,
        ));
        assert!(
            !printed.contains("a = { buf: a.buf"),
            "pre-escape self-rewrap of `a` must be dropped:\n{printed}"
        );
        assert!(
            printed.contains("a_out: a"),
            "terminal move-rewrap of `a` must replace with `a`:\n{printed}"
        );
        assert!(
            printed.contains("b = { buf: b.buf, len: b.len }"),
            "post-escape self-rewrap of `b` must be preserved:\n{printed}"
        );
        assert!(
            printed.contains("{ buf: c.buf, len: c.len }"),
            "loop-nested rewrap of `c` must be preserved:\n{printed}"
        );
    }

    #[test]
    fn unwrap_single_field_read_shares_rw_into_multi_write_fallthrough() {
        let mut stmts = vec![
            Stmt::Let("s".to_owned(), None),
            jsast::if_else(
                jsast::id("cond"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("s"),
                    jsast::object_of(vec![("s", jsast::string("a")), ("cap", jsast::num(1))]),
                )],
                vec![jsast::assign_stmt(
                    AssignTarget::ident("s"),
                    jsast::object_of(vec![("s", jsast::string("b")), ("cap", jsast::num(1))]),
                )],
            ),
            Stmt::Return(Some(jsast::member(jsast::id("s"), "s"))),
        ];
        let locals = locals_of(&["s"]);
        assert!(unwrap_single_field_read_obj_lits(&mut stmts, &locals));
        let printed = jsast::stmt_to_string(&jsast::function("f", vec!["cond".to_owned()], stmts));
        assert!(
            printed.contains("s = \"a\"") && printed.contains("return s;"),
            "multi-write unwrap must succeed via shared rw/scan:\n{printed}"
        );
    }
}
