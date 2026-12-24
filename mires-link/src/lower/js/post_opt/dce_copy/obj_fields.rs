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

fn collect_non_escaping_obj_lit_candidates(
    body: &[Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> (BTreeMap<String, ObjLitProps>, HashSet<String>) {
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut init_decl_names: HashSet<String> = HashSet::new();
    let mut raw_cands: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
            }
            LocalWrite::LetInit(_) | LocalWrite::ConstInit(_) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
                init_decl_names.insert(name.to_owned());
            }
            _ => {}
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
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries) {
                raw_cands.insert(name.to_owned());
            }
        }
    });
    // Require explicit local declaration (`total_decls == 1`) so function parameters are excluded.
    raw_cands.retain(|n| total_decls.get(n).copied() == Some(1));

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

    if raw_cands.is_empty() {
        return (BTreeMap::new(), safe_no_tdz);
    }

    let mut dominated: BTreeMap<String, ObjLitProps> = BTreeMap::new();
    visit_local_blocks(body, |stmts| {
        for (i, stmt) in stmts.iter().enumerate() {
            if let Stmt::ExprStmt(Expr::Seq(arms)) = stmt {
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
                    let mut reads_before_or_in_def = 0usize;
                    for prefix in &arms[..=arm_idx] {
                        visit_ident_reads_expr(prefix, |id| {
                            if id == name {
                                reads_before_or_in_def += 1;
                            }
                        });
                    }
                    if reads_before_or_in_def != 0 {
                        continue;
                    }
                    let mut reads_after = 0usize;
                    for trailing_arm in &arms[arm_idx + 1..] {
                        visit_ident_reads_expr(trailing_arm, |id| {
                            if id == name {
                                reads_after += 1;
                            }
                        });
                    }
                    for trailing in &stmts[i + 1..] {
                        visit_ident_reads_stmt(trailing, |id| {
                            if id == name {
                                reads_after += 1;
                            }
                        });
                    }
                    let total_reads = rw.usage.get(name.as_str()).map_or(0, |u| u.reads);
                    if reads_after == total_reads {
                        let mut own_props = BTreeSet::new();
                        let mut num_init_props = BTreeSet::new();
                        for (k, v) in entries {
                            own_props.insert(k.as_str().to_owned());
                            if is_finite_num_lit(v) {
                                num_init_props.insert(k.as_str().to_owned());
                            }
                        }
                        dominated.insert(
                            name.clone(),
                            ObjLitProps {
                                own_props,
                                num_init_props,
                            },
                        );
                    }
                }
                continue;
            }
            for (name, entries) in extract_obj_lit_defs(stmt, |n| raw_cands.contains(n)) {
                let mut reads_in_def = 0usize;
                visit_ident_reads_stmt(stmt, |id| {
                    if id == name {
                        reads_in_def += 1;
                    }
                });
                if reads_in_def != 0 {
                    continue;
                }
                let mut reads_after = 0usize;
                for trailing in &stmts[i + 1..] {
                    visit_ident_reads_stmt(trailing, |id| {
                        if id == name {
                            reads_after += 1;
                        }
                    });
                }
                let total_reads = rw.usage.get(name).map_or(0, |u| u.reads);
                if reads_after == total_reads {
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
                }
            }
        }
    });
    (dominated, safe_no_tdz)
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
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let (mut cands, safe_no_tdz) = collect_non_escaping_obj_lit_candidates(body, local_names, &rw);
    if cands.is_empty() {
        return false;
    }
    let audit = audit_obj_fields(body, &mut cands, &safe_no_tdz);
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
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let mut changed = unwrap_single_write_obj_lits_with_rw(body, local_names, &rw);
    changed |= unwrap_multi_write_single_field_obj_lits(body, local_names);
    changed
}

fn unwrap_single_write_obj_lits_with_rw(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
    rw: &LocalRwSummary,
) -> bool {
    let (mut cands, safe_no_tdz) = collect_non_escaping_obj_lit_candidates(body, local_names, rw);
    if cands.is_empty() {
        return false;
    }
    let audit = audit_obj_fields(body, &mut cands, &safe_no_tdz);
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
                    } else if !is_pure_non_throwing_overwrite_rhs(v, name, &safe_no_tdz, &cands) {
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
) -> bool {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut init_decl_names: HashSet<String> = HashSet::new();
    let mut single_write_obj_props: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut disqualified: HashSet<String> = HashSet::new();

    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        match kind {
            LocalWrite::LetUninit => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
            }
            LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                *total_decls.entry(name.to_owned()).or_default() += 1;
                init_decl_names.insert(name.to_owned());
                if local_names.contains(name)
                    && rw
                        .usage
                        .get(name)
                        .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed)
                {
                    if let Expr::Object(entries) = rhs {
                        if is_valid_plain_obj_lit(entries) {
                            let props: BTreeSet<String> =
                                entries.iter().map(|(k, _)| k.as_str().to_owned()).collect();
                            single_write_obj_props.insert(name.to_owned(), props);
                        }
                    }
                }
            }
            LocalWrite::Assign(rhs) => {
                if local_names.contains(name)
                    && rw
                        .usage
                        .get(name)
                        .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed)
                {
                    if let Expr::Object(entries) = rhs {
                        if is_valid_plain_obj_lit(entries) {
                            let props: BTreeSet<String> =
                                entries.iter().map(|(k, _)| k.as_str().to_owned()).collect();
                            single_write_obj_props.insert(name.to_owned(), props);
                        }
                    }
                }
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                disqualified.insert(name.to_owned());
            }
        }
    });
    single_write_obj_props.retain(|n, _| total_decls.get(n).copied() == Some(1));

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

/// Filters `raw_cands` to those whose sole `H = [...]` definition dominates every read of `H`.
fn filter_dominating_cell_arrays(
    body: &[Stmt],
    raw_cands: &HashSet<String>,
    rw: &LocalRwSummary,
) -> BTreeSet<String> {
    let mut cands: BTreeSet<String> = BTreeSet::new();
    visit_local_blocks(body, |stmts| {
        for (i, stmt) in stmts.iter().enumerate() {
            let check_def = |name: &str, items: &[ArgOrElem], reads_after_in_stmt: usize| -> bool {
                if !raw_cands.contains(name) || !is_pure_array_lit(items) {
                    return false;
                }
                let mut reads_in_def = 0usize;
                for it in items {
                    visit_ident_reads_expr(it.expr(), |id| {
                        if id == name {
                            reads_in_def += 1;
                        }
                    });
                }
                if reads_in_def != 0 {
                    return false;
                }
                let mut reads_after = reads_after_in_stmt;
                for trailing in &stmts[i + 1..] {
                    visit_ident_reads_stmt(trailing, |id| {
                        if id == name {
                            reads_after += 1;
                        }
                    });
                }
                let total_reads = rw.usage.get(name).map_or(0, |u| u.reads);
                reads_after == total_reads
            };
            match stmt {
                Stmt::Let(name, Some(Expr::Array(items)))
                | Stmt::Const(name, Expr::Array(items)) => {
                    if check_def(name, items, 0) {
                        cands.insert(name.clone());
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Expr::Array(items) = rhs.as_ref() {
                        if check_def(name, items, 0) {
                            cands.insert(name.clone());
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (idx, (name, init)) in decls.iter().enumerate() {
                        if let Some(Expr::Array(items)) = init {
                            let mut reads_before = 0usize;
                            for (_, prev_init) in &decls[..idx] {
                                if let Some(e) = prev_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_before += 1;
                                        }
                                    });
                                }
                            }
                            if reads_before != 0 {
                                continue;
                            }
                            let mut reads_after_decl = 0usize;
                            for (_, next_init) in &decls[idx + 1..] {
                                if let Some(e) = next_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_after_decl += 1;
                                        }
                                    });
                                }
                            }
                            if check_def(name, items, reads_after_decl) {
                                cands.insert(name.clone());
                            }
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Seq(arms)) => {
                    for (arm_idx, arm) in arms.iter().enumerate() {
                        let Expr::Assign(AssignTarget::Ident(name), rhs) = arm else {
                            continue;
                        };
                        let Expr::Array(items) = rhs.as_ref() else {
                            continue;
                        };
                        let mut reads_before = 0usize;
                        for prefix in &arms[..=arm_idx] {
                            visit_ident_reads_expr(prefix, |id| {
                                if id == name {
                                    reads_before += 1;
                                }
                            });
                        }
                        if reads_before != 0 {
                            continue;
                        }
                        let mut reads_after_arm = 0usize;
                        for trailing_arm in &arms[arm_idx + 1..] {
                            visit_ident_reads_expr(trailing_arm, |id| {
                                if id == name {
                                    reads_after_arm += 1;
                                }
                            });
                        }
                        if check_def(name, items, reads_after_arm) {
                            cands.insert(name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    });
    cands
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
    let rw = scan_local_rw_usage(body, None);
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
    let rw = scan_local_rw_usage(body, None);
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
    let mut cands: BTreeSet<String> = BTreeSet::new();
    visit_local_blocks(body, |stmts| {
        for (i, stmt) in stmts.iter().enumerate() {
            let check_def = |name: &str, items: &[ArgOrElem], reads_after_in_stmt: usize| -> bool {
                if !raw_cands.contains(name) {
                    return false;
                }
                let mut reads_in_def = 0usize;
                for it in items {
                    visit_ident_reads_expr(it.expr(), |id| {
                        if id == name {
                            reads_in_def += 1;
                        }
                    });
                }
                if reads_in_def != 0 {
                    return false;
                }
                let mut reads_after = reads_after_in_stmt;
                for trailing in &stmts[i + 1..] {
                    visit_ident_reads_stmt(trailing, |id| {
                        if id == name {
                            reads_after += 1;
                        }
                    });
                }
                reads_after == rw.usage.get(name).map_or(0, |u| u.reads)
            };
            match stmt {
                Stmt::Let(name, Some(Expr::Array(items))) => {
                    if check_def(name, items, 0) {
                        cands.insert(name.clone());
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) => {
                    if let Expr::Array(items) = rhs.as_ref() {
                        if check_def(name, items, 0) {
                            cands.insert(name.clone());
                        }
                    }
                }
                Stmt::Lets(decls) => {
                    for (idx, (name, init)) in decls.iter().enumerate() {
                        if let Some(Expr::Array(items)) = init {
                            let mut reads_before = 0usize;
                            for (_, prev_init) in &decls[..idx] {
                                if let Some(e) = prev_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_before += 1;
                                        }
                                    });
                                }
                            }
                            if reads_before != 0 {
                                continue;
                            }
                            let mut reads_after_decl = 0usize;
                            for (_, next_init) in &decls[idx + 1..] {
                                if let Some(e) = next_init {
                                    visit_ident_reads_expr(e, |id| {
                                        if id == name {
                                            reads_after_decl += 1;
                                        }
                                    });
                                }
                            }
                            if check_def(name, items, reads_after_decl) {
                                cands.insert(name.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    });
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

/// Returns `true` iff `stmt` uses `target` in any way that could alias/escape the `{ buf, len }`
/// wrapper object itself (i.e. anything other than reading/writing `.buf` or `.len` properties).
fn stmt_escapes_native_vec_ident(stmt: &Stmt, target: &str) -> bool {
    struct EscapeScan<'a> {
        target: &'a str,
        escaped: bool,
    }
    impl Visit for EscapeScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.escaped || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.escaped || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) {
                            self.escaped = true;
                            return;
                        }
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                    if prop != "buf" && prop != "len" {
                        self.escaped = true;
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object: obj, prop } if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                            if prop != "buf" && prop != "len" {
                                self.escaped = true;
                                return;
                            }
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(id) if id == self.target => {
                            self.escaped = true;
                            return;
                        }
                        AssignTarget::Ident(_) => {}
                        AssignTarget::Member { object: obj, prop } if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) => {
                            if prop != "buf" && prop != "len" {
                                self.escaped = true;
                                return;
                            }
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) if id == self.target => {
                    self.escaped = true;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = EscapeScan {
        target,
        escaped: false,
    };
    scan.visit_stmt(stmt);
    scan.escaped
}

/// Counts `{ buf: target.buf, len: target.len }` literals in `stmt` outside loops/closures,
/// reporting `None` if any occurrence appears inside a loop or closure (where replacing with
/// `target` could alias across iterations/invocations) or if `stmt` writes to `target` or its
/// properties.
fn count_non_loop_rewraps_in_stmt(stmt: &Stmt, target: &str) -> Option<(usize, usize)> {
    struct Scan<'a> {
        target: &'a str,
        in_loop_or_closure: bool,
        rewraps: usize,
        total_reads: usize,
        invalid: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.invalid {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { .. } => {
                    self.in_loop_or_closure = true;
                    jsast::walk_stmt(self, stmt);
                    self.in_loop_or_closure = false;
                }
                Stmt::While(..) | Stmt::LoopForever(..) => {
                    let prev = self.in_loop_or_closure;
                    self.in_loop_or_closure = true;
                    jsast::walk_stmt(self, stmt);
                    self.in_loop_or_closure = prev;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.invalid {
                return;
            }
            match expr {
                Expr::Arrow(..) => {
                    let prev = self.in_loop_or_closure;
                    self.in_loop_or_closure = true;
                    jsast::walk_expr(self, expr);
                    self.in_loop_or_closure = prev;
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs {
                        AssignTarget::Ident(id) if id == self.target => {
                            self.invalid = true;
                            return;
                        }
                        AssignTarget::Member { object: obj, .. } if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) =>
                        {
                            self.invalid = true;
                            return;
                        }
                        AssignTarget::Index(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == self.target) =>
                        {
                            self.invalid = true;
                            return;
                        }
                        _ => self.visit_assign_target(lhs),
                    }
                    self.visit_expr(rhs);
                }
                Expr::Object(_) if match_native_vec_rewrap(expr) == Some(self.target) => {
                    if self.in_loop_or_closure {
                        self.invalid = true;
                        return;
                    }
                    self.rewraps += 1;
                    self.total_reads += 2;
                }
                Expr::Ident(id) if id == self.target => {
                    self.total_reads += 1;
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scan = Scan {
        target,
        in_loop_or_closure: false,
        rewraps: 0,
        total_reads: 0,
        invalid: false,
    };
    scan.visit_stmt(stmt);
    (!scan.invalid).then_some((scan.rewraps, scan.total_reads))
}

fn replace_native_vec_rewrap_in_stmt(stmt: &mut Stmt, target: &str) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        replaced: bool,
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
            if match_native_vec_rewrap(expr) == Some(self.target) {
                *expr = Expr::Ident(self.target.to_owned());
                self.replaced = true;
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut repl = Replacer {
        target,
        replaced: false,
    };
    repl.visit_stmt_mut(stmt);
    repl.replaced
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
    let rw = scan_local_rw_usage(body, None);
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
        let mut drop_indices: BTreeSet<usize> = BTreeSet::new();
        for def_idx in 0..stmts.len() {
            if drop_indices.contains(&def_idx) {
                continue;
            }
            let Some(cand_name) = extract_native_vec_def_name(&stmts[def_idx]).map(str::to_owned)
            else {
                continue;
            };
            if !cands.contains(&cand_name) {
                continue;
            }
            let Some(u) = rw.usage.get(&cand_name) else {
                continue;
            };
            // Verify every read and every remaining write of `cand_name` lies strictly inside
            // `stmts[def_idx + 1..]` (proving dominance and zero uses outside this block tail).
            let mut reads_after = 0usize;
            for trailing in &stmts[def_idx + 1..] {
                visit_ident_reads_stmt(trailing, |id| {
                    if id == cand_name {
                        reads_after += 1;
                    }
                });
            }
            if reads_after != u.reads {
                continue;
            }
            let mut writes_after = 0usize;
            visit_local_writes_stmts(&stmts[def_idx + 1..], |w_name, kind, ctx| {
                if ctx.scope.is_direct()
                    && w_name == cand_name
                    && !matches!(kind, LocalWrite::LetUninit)
                {
                    writes_after += 1;
                }
            });
            if writes_after + 1 != u.writes {
                continue;
            }

            let mut escaped = false;
            for k in (def_idx + 1)..stmts.len() {
                if drop_indices.contains(&k) {
                    continue;
                }
                if !escaped {
                    if match_self_rewrap_stmt(&stmts[k]) == Some(cand_name.as_str()) {
                        drop_indices.insert(k);
                        changed = true;
                        continue;
                    }
                    if let Some((1, 2)) = count_non_loop_rewraps_in_stmt(&stmts[k], &cand_name) {
                        let mut uses_after_k = 0usize;
                        for after in &stmts[k + 1..] {
                            visit_ident_reads_stmt(after, |id| {
                                if id == cand_name {
                                    uses_after_k += 1;
                                }
                            });
                        }
                        if uses_after_k == 0 {
                            let mut writes_after_k = 0usize;
                            visit_local_writes_stmts(&stmts[k + 1..], |w_name, kind, ctx| {
                                if ctx.scope.is_direct()
                                    && w_name == cand_name
                                    && !matches!(kind, LocalWrite::LetUninit)
                                {
                                    writes_after_k += 1;
                                }
                            });
                            if writes_after_k == 0
                                && replace_native_vec_rewrap_in_stmt(&mut stmts[k], &cand_name)
                            {
                                escaped = true;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                if stmt_escapes_native_vec_ident(&stmts[k], &cand_name) {
                    escaped = true;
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
