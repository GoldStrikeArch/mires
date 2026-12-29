//! Lean post-lowering JavaScript AST cleanup passes invoked from [`super::function`].
//!
//! Organizes post-lowering JS AST cleanup into two small modules:
//! - [`slot_fold`]: zero-offset simplification (`fold_zero_offset_arith`), offset-slot deref
//!   folding (`fold_offset_slot_derefs`), and deref-only `__rt.sfp` elimination
//!   (`fold_sfp_deref_only`).
//! - [`misc`]: dead local write elimination, ephemeral `__rt.box` collapse, and single-slot array
//!   unboxing.

mod misc;
mod slot_fold;

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    walk_assign_target, walk_expr, walk_stmt, AssignTarget, BinOp, Expr, Stmt, Visit,
};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::ast_util;

/// Zero-allocation bitflag summary of AST constructs relevant to `fn_opt` passes.
///
/// Skipping a pass when its required flags are clear is guaranteed output-identical to running it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FnOptPresence(u16);

impl FnOptPresence {
    const RT_BOX: u16 = 1 << 0;
    const RT_SFP: u16 = 1 << 3;
    const ZERO_ADD: u16 = 1 << 5;
    const SLOT_OBJ: u16 = 1 << 6;
    const SLOT_PROP_READ: u16 = 1 << 7;
    const EXPR_STMT: u16 = 1 << 8;
    const DEAD_WRITE_CANDIDATE: u16 = 1 << 9;
    const LEADING_UNINIT_LOCAL: u16 = 1 << 10;
    const LEADING_SINGLE_SLOT_ARRAY_INIT: u16 = 1 << 11;

    #[inline]
    fn set(&mut self, bit: u16) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

fn expr_is_dead_write_candidate(expr: &Expr) -> bool {
    match expr {
        Expr::Assign(AssignTarget::Ident(_), _) => true,
        Expr::Seq(items) => items.len() <= 1 || items.iter().any(expr_is_dead_write_candidate),
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Arrow(..)
        | Expr::Unary(..)
        | Expr::Binary(..)
        | Expr::Cond(..)
        | Expr::Array(_)
        | Expr::Object(_)
        | Expr::New(..) => true,
        Expr::Call(callee, _) => matches!(callee.as_ref(), Expr::Member(_, m) if m == "fill"),
        Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Member(..)
        | Expr::Index(..)
        | Expr::Raw(_) => false,
    }
}

/// Downward-propagated lexical/removal scope for [`FusedPresenceDeadScan`].
///
/// Inside a nested `function` or arrow closure, neither outer-function presence flags nor
/// dead-write counting/removal apply, making `InClosure` with `count_writes`/`can_remove`
/// unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScanScope {
    Outer {
        count_writes: bool,
        can_remove: bool,
    },
    InClosure,
}

impl ScanScope {
    #[inline]
    const fn in_closure(self) -> bool {
        matches!(self, Self::InClosure)
    }

    #[inline]
    const fn count_writes(self) -> bool {
        matches!(
            self,
            Self::Outer {
                count_writes: true,
                ..
            }
        )
    }

    #[inline]
    const fn can_remove(self) -> bool {
        matches!(
            self,
            Self::Outer {
                can_remove: true,
                ..
            }
        )
    }

    #[inline]
    const fn with_sub_block(self, count_writes: bool, can_remove: bool) -> Self {
        match self {
            Self::InClosure => Self::InClosure,
            Self::Outer { .. } => Self::Outer {
                count_writes,
                can_remove,
            },
        }
    }
}

struct FusedPresenceDeadScan<'a> {
    flags: FnOptPresence,
    scope: ScanScope,
    /// When `Some`, also collects dead-write `(mentions, simple_writes)` counts in the same walk.
    counts: Option<HashMap<&'a str, (u32, u32)>>,
    has_droppable: bool,
}

impl FusedPresenceDeadScan<'_> {
    fn visit_sub_block(&mut self, stmts: &[Stmt], scope: ScanScope) {
        let prev = self.scope;
        self.scope = scope;
        self.visit_stmts(stmts);
        self.scope = prev;
    }

    fn visit_expr_stmt_dead(&mut self, expr: &Expr) {
        match expr {
            Expr::Assign(AssignTarget::Ident(n), rhs) => {
                if let Some(counts) = self.counts.as_mut() {
                    if let Some(c) = counts.get_mut(n.as_str()) {
                        c.0 += 1;
                        if self.scope.count_writes() {
                            c.1 += 1;
                        }
                    }
                }
                self.visit_expr(rhs);
            }
            Expr::Seq(items) => {
                if self.scope.can_remove() && !self.has_droppable && items.len() <= 1 {
                    self.has_droppable = true;
                }
                for item in items {
                    self.visit_expr_stmt_dead(item);
                }
            }
            other => {
                if self.scope.can_remove() && !self.has_droppable {
                    if let Some(counts) = self.counts.as_ref() {
                        if misc::is_droppable_for_dce(other, counts) {
                            self.has_droppable = true;
                        }
                    }
                }
                self.visit_expr(other);
            }
        }
    }
}

impl Visit for FusedPresenceDeadScan<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(e) => {
                if !self.scope.in_closure() {
                    self.flags.set(FnOptPresence::EXPR_STMT);
                    if let Expr::Assign(AssignTarget::Ident(_), rhs) = e {
                        if slot_fold::is_potential_slot_def_rhs(rhs) {
                            self.flags.set(FnOptPresence::SLOT_OBJ);
                        }
                    }
                    if !self.flags.has(FnOptPresence::DEAD_WRITE_CANDIDATE)
                        && expr_is_dead_write_candidate(e)
                    {
                        self.flags.set(FnOptPresence::DEAD_WRITE_CANDIDATE);
                    }
                }
                if self.counts.is_some() {
                    self.visit_expr_stmt_dead(e);
                } else {
                    self.visit_expr(e);
                }
            }
            Stmt::If(test, a, b) => {
                self.visit_expr(test);
                let scope = self.scope;
                self.visit_sub_block(a, scope);
                if let Some(b) = b {
                    self.visit_sub_block(b, scope);
                }
            }
            Stmt::Switch(disc, cs) => {
                self.visit_expr(disc);
                let scope = self.scope;
                for c in cs {
                    for t in c.tests() {
                        self.visit_expr(t);
                    }
                    self.visit_sub_block(c.body(), scope);
                }
            }
            Stmt::Labeled(_, inner) => {
                let cr = self.scope.can_remove()
                    && matches!(
                        inner.as_ref(),
                        Stmt::Block(_) | Stmt::LoopForever(_) | Stmt::While(..)
                    );
                let prev = self.scope;
                self.scope = prev.with_sub_block(prev.count_writes(), cr);
                self.visit_stmt(inner);
                self.scope = prev;
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                let scope = self.scope;
                self.visit_sub_block(b, scope);
            }
            Stmt::While(test, b) => {
                self.visit_expr(test);
                let scope = self.scope;
                self.visit_sub_block(b, scope);
            }
            Stmt::TryCatch { body, handler, .. } => {
                let next = self.scope.with_sub_block(false, self.scope.can_remove());
                self.visit_sub_block(body, next);
                self.visit_sub_block(handler, next);
            }
            Stmt::FunctionDecl { body, .. } => {
                self.visit_sub_block(body, ScanScope::InClosure);
            }
            _ => {
                if !self.scope.in_closure() {
                    if let Stmt::Let(_, Some(rhs)) = stmt {
                        if slot_fold::is_potential_slot_def_rhs(rhs) {
                            self.flags.set(FnOptPresence::SLOT_OBJ);
                        }
                    }
                }
                let prev = self.scope;
                self.scope = prev.with_sub_block(false, false);
                walk_stmt(self, stmt);
                self.scope = prev;
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(name) => {
                if let Some(counts) = self.counts.as_mut() {
                    if let Some(c) = counts.get_mut(name.as_str()) {
                        c.0 += 1;
                    }
                }
            }
            Expr::Call(callee, _) => {
                if let Some(helper) = ast_util::rt_shim_member(callee) {
                    match helper {
                        ShimHelper::Box => self.flags.set(FnOptPresence::RT_BOX),
                        ShimHelper::Sfp => self.flags.set(FnOptPresence::RT_SFP),
                        _ => {}
                    }
                }
                walk_expr(self, expr);
            }
            Expr::Binary(BinOp::Add, l, r) => {
                if ast_util::is_pos_zero(l) || ast_util::is_pos_zero(r) {
                    self.flags.set(FnOptPresence::ZERO_ADD);
                }
                walk_expr(self, expr);
            }
            Expr::Member(obj, prop) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if prop == ptr::BUF || prop == ptr::OFF {
                        self.flags.set(FnOptPresence::SLOT_PROP_READ);
                    }
                    if let Some(counts) = self.counts.as_mut() {
                        if let Some(c) = counts.get_mut(name.as_str()) {
                            c.0 += 1;
                        }
                    }
                    return;
                }
                self.visit_expr(obj);
            }
            Expr::Arrow(_, _) => {
                let prev = self.scope;
                self.scope = ScanScope::InClosure;
                walk_expr(self, expr);
                self.scope = prev;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if let AssignTarget::Ident(name) = target {
            if let Some(counts) = self.counts.as_mut() {
                if let Some(c) = counts.get_mut(name.as_str()) {
                    c.0 += 1;
                }
            }
        } else {
            walk_assign_target(self, target);
        }
    }
}

fn scan_leading_decl_flags(body: &[Stmt]) -> FnOptPresence {
    let mut flags = FnOptPresence::default();
    for stmt in body {
        match stmt {
            Stmt::Let(_, None) => flags.set(FnOptPresence::LEADING_UNINIT_LOCAL),
            Stmt::Let(_, Some(init)) => {
                if misc::is_single_slot_array_init(init) {
                    flags.set(FnOptPresence::LEADING_SINGLE_SLOT_ARRAY_INIT);
                }
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    match init {
                        None => flags.set(FnOptPresence::LEADING_UNINIT_LOCAL),
                        Some(expr) if misc::is_single_slot_array_init(expr) => {
                            flags.set(FnOptPresence::LEADING_SINGLE_SLOT_ARRAY_INIT);
                        }
                        Some(_) => {}
                    }
                }
            }
            Stmt::Const(_, _) | Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                if matches!(
                    rhs.as_ref(),
                    Expr::Array(items)
                        if matches!(
                            items.as_slice(),
                            [elem]
                                if !matches!(elem, mires_jsast::jsast::ArgOrElem::Spread(_))
                                    && matches!(elem.expr(), Expr::Ident(id) if id == name)
                        )
                ) =>
            {
                flags.set(FnOptPresence::LEADING_SINGLE_SLOT_ARRAY_INIT);
            }
            _ => break,
        }
    }
    flags
}

#[cfg(test)]
fn scan_fn_opt_presence(body: &[Stmt]) -> FnOptPresence {
    let mut scanner = FusedPresenceDeadScan {
        flags: scan_leading_decl_flags(body),
        scope: ScanScope::Outer {
            count_writes: false,
            can_remove: false,
        },
        counts: None,
        has_droppable: false,
    };
    scanner.visit_stmts(body);
    scanner.flags
}

/// Configuration flags controlling which local post-lowering AST passes run in
/// [`super::function::lower_final_verified`] and [`super::function::lower_probe_verified`].
pub(super) struct LocalOptConfig {
    pub ast_dce: bool,
}

/// Runs the pre-`finish` local post-lowering passes on a lowered function body.
pub(super) fn run_local_passes(
    body: &mut Vec<Stmt>,
    declarations: &mut [(String, Option<Expr>)],
    local_names: &mut HashSet<String>,
    cfg: LocalOptConfig,
) {
    let _scope = crate::profile::scope("fn_opt.local_total");
    if !cfg.ast_dce {
        return;
    }
    let init_counts = cfg.ast_dce.then(|| {
        let mut counts: HashMap<&str, (u32, u32)> = HashMap::with_capacity(local_names.len());
        for name in local_names.iter() {
            counts.insert(name.as_str(), (0, 0));
        }
        counts
    });
    let mut scanner = FusedPresenceDeadScan {
        flags: scan_leading_decl_flags(body),
        scope: ScanScope::Outer {
            count_writes: true,
            can_remove: true,
        },
        counts: init_counts,
        has_droppable: false,
    };
    scanner.visit_stmts(body);
    let presence = scanner.flags;
    if cfg.ast_dce {
        let has_uninit = declarations.iter().any(|(_, init)| init.is_none());
        let need_box = presence.has(FnOptPresence::RT_BOX);
        let need_zero_add = presence.has(FnOptPresence::ZERO_ADD);
        let need_slot_derefs = has_uninit
            && (presence.has(FnOptPresence::SLOT_OBJ) || need_box)
            && presence.has(FnOptPresence::SLOT_PROP_READ);
        let need_sfp = has_uninit && presence.has(FnOptPresence::RT_SFP);
        let ran_pre_dead = need_box || need_zero_add || need_slot_derefs || need_sfp;
        if need_box || need_slot_derefs || need_sfp {
            let uninit_locals: HashSet<String> = declarations
                .iter()
                .filter(|(_, init)| init.is_none())
                .map(|(name, _)| name.clone())
                .collect();
            if need_box {
                crate::profile::time("fn_opt.ephemeral_box", || {
                    misc::collapse_ephemeral_rt_box_deref(body, &uninit_locals, local_names);
                });
            }
            if need_zero_add {
                crate::profile::time("fn_opt.zero_offset", || {
                    slot_fold::fold_zero_offset_arith(body);
                });
            }
            if need_slot_derefs {
                crate::profile::time("fn_opt.slot_derefs", || {
                    slot_fold::fold_offset_slot_derefs(body, &uninit_locals);
                });
            }
            if need_sfp {
                crate::profile::time("fn_opt.sfp_deref", || {
                    slot_fold::fold_sfp_deref_only(body, &uninit_locals);
                });
            }
        } else if need_zero_add {
            crate::profile::time("fn_opt.zero_offset", || {
                slot_fold::fold_zero_offset_arith(body);
            });
        }
        let need_dead_writes = presence.has(FnOptPresence::DEAD_WRITE_CANDIDATE)
            || (need_slot_derefs && presence.has(FnOptPresence::EXPR_STMT));
        if need_dead_writes {
            if !ran_pre_dead {
                // Reuse the exact dead-write scan already computed in `scanner` (zero second walk
                // when nothing is unread or droppable).
                let counts = scanner.counts.expect("ast_dce enabled");
                let unread: HashSet<&str> = counts
                    .iter()
                    .filter(|&(_, &(mentions, writes))| writes > 0 && mentions == writes)
                    .map(|(&n, _)| n)
                    .collect();
                if !unread.is_empty() || scanner.has_droppable {
                    crate::profile::time("fn_opt.dead_writes", || {
                        if misc::remove_unread_writes(body, &unread, &*local_names) {
                            misc::eliminate_dead_local_writes(body, local_names);
                        }
                    });
                }
            } else {
                crate::profile::time("fn_opt.dead_writes", || {
                    misc::eliminate_dead_local_writes(body, local_names);
                });
            }
        }
        if declarations
            .iter()
            .any(|(_, init)| init.as_ref().is_some_and(misc::is_single_slot_array_init))
        {
            crate::profile::time("fn_opt.unbox_slot_arr", || {
                misc::unbox_single_slot_array_locals(body, declarations);
            });
        }
    }
}

fn collect_uninit_top_locals(body: &[Stmt]) -> HashSet<String> {
    let mut uninit = HashSet::new();
    for stmt in body {
        match stmt {
            Stmt::Let(n, None) => {
                uninit.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if init.is_none() {
                        uninit.insert(n.clone());
                    }
                }
            }
            Stmt::Let(_, Some(_)) | Stmt::Const(_, _) => {}
            _ => break,
        }
    }
    uninit
}

fn collect_all_top_locals(params: &[String], body: &[Stmt]) -> HashSet<String> {
    let mut locals: HashSet<String> = params.iter().cloned().collect();
    for stmt in body {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                locals.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    locals.insert(n.clone());
                }
            }
            _ => break,
        }
    }
    locals
}

/// Runs post-SROA slot/offset/dead-write/single-slot cleanup passes inside
/// [`super::function::finish`].
pub(super) fn run_post_sroa_passes(params: &[String], body: &mut Vec<Stmt>) {
    let _scope = crate::profile::scope("fn_opt.post_sroa_total");
    let (presence, prescan_dead) = {
        let mut counts: HashMap<&str, (u32, u32)> = HashMap::with_capacity(params.len() + 8);
        misc::collect_borrowed_top_locals(params, body, &mut counts);
        let mut scanner = FusedPresenceDeadScan {
            flags: scan_leading_decl_flags(body),
            scope: ScanScope::Outer {
                count_writes: true,
                can_remove: true,
            },
            counts: Some(counts),
            has_droppable: false,
        };
        scanner.visit_stmts(body);
        let flags = scanner.flags;
        let has_uninit = flags.has(FnOptPresence::LEADING_UNINIT_LOCAL);
        let will_mutate_before_dead = flags.has(FnOptPresence::ZERO_ADD)
            || flags.has(FnOptPresence::RT_BOX)
            || (has_uninit
                && flags.has(FnOptPresence::SLOT_OBJ)
                && flags.has(FnOptPresence::SLOT_PROP_READ))
            || (has_uninit && flags.has(FnOptPresence::RT_SFP));
        let prescan_dead =
            if !will_mutate_before_dead && flags.has(FnOptPresence::DEAD_WRITE_CANDIDATE) {
                let counts = scanner.counts.expect("post_sroa counts");
                let mut unread: HashSet<String> = HashSet::new();
                for (&n, &(mentions, writes)) in &counts {
                    if writes > 0 && mentions == writes {
                        unread.insert(n.to_owned());
                    }
                }
                if unread.is_empty() && !scanner.has_droppable {
                    None
                } else {
                    let mut shadowed_ctors: HashSet<String> = HashSet::new();
                    for &n in counts.keys() {
                        if misc::is_droppable_ctor_name(n) {
                            shadowed_ctors.insert(n.to_owned());
                        }
                    }
                    Some((unread, shadowed_ctors))
                }
            } else {
                None
            };
        (flags, prescan_dead)
    };
    let has_uninit = presence.has(FnOptPresence::LEADING_UNINIT_LOCAL);
    let need_box = presence.has(FnOptPresence::RT_BOX);
    let need_zero_add = presence.has(FnOptPresence::ZERO_ADD);
    let need_slot_derefs = has_uninit
        && (presence.has(FnOptPresence::SLOT_OBJ) || need_box)
        && presence.has(FnOptPresence::SLOT_PROP_READ);
    let need_sfp = has_uninit && presence.has(FnOptPresence::RT_SFP);
    let need_dead_writes = presence.has(FnOptPresence::DEAD_WRITE_CANDIDATE)
        || ((need_slot_derefs || need_box) && presence.has(FnOptPresence::EXPR_STMT));
    if need_box || need_slot_derefs || need_sfp {
        let uninit_locals = collect_uninit_top_locals(body);
        if need_box {
            let all_locals = collect_all_top_locals(params, body);
            crate::profile::time("fn_opt.ephemeral_box", || {
                misc::collapse_ephemeral_rt_box_deref(body, &uninit_locals, &all_locals);
            });
        }
        if need_zero_add {
            crate::profile::time("fn_opt.zero_offset", || {
                slot_fold::fold_zero_offset_arith(body);
            });
        }
        if need_slot_derefs {
            crate::profile::time("fn_opt.slot_derefs", || {
                slot_fold::fold_offset_slot_derefs(body, &uninit_locals);
            });
        }
        if need_sfp {
            crate::profile::time("fn_opt.sfp_deref", || {
                slot_fold::fold_sfp_deref_only(body, &uninit_locals);
            });
        }
    } else if need_zero_add {
        crate::profile::time("fn_opt.zero_offset", || {
            slot_fold::fold_zero_offset_arith(body);
        });
    }
    if need_dead_writes {
        if need_zero_add || need_box || need_slot_derefs || need_sfp {
            crate::profile::time("fn_opt.dead_writes", || {
                misc::eliminate_dead_local_writes_in_body(params, body);
            });
        } else if let Some((unread, shadowed_ctors)) = prescan_dead {
            crate::profile::time("fn_opt.dead_writes", || {
                if misc::remove_unread_writes(body, &unread, &shadowed_ctors) {
                    misc::eliminate_dead_local_writes_in_body(params, body);
                }
            });
        }
    }
    if presence.has(FnOptPresence::LEADING_SINGLE_SLOT_ARRAY_INIT) {
        crate::profile::time("fn_opt.unbox_slot_arr", || {
            misc::unbox_single_slot_array_locals_in_body(body, params);
        });
    }
}

/// Runs final post-speed cleanup inside [`super::function::finish`] only when `post_opt`
/// actually mutated the function body.
pub(super) fn run_post_speed_cleanup_if_changed(
    params: &[String],
    body: &mut Vec<Stmt>,
    post_opt_changed: bool,
) {
    if post_opt_changed {
        run_post_sroa_passes(params, body);
    }
}

#[cfg(test)]
mod tests {
    use mires_jsast::jsast;

    use super::*;

    #[test]
    fn presence_scan_tracks_exact_triggers_and_preserves_pipeline_output() {
        // Pure scalar body with void call: zero `fn_opt` flags set except `EXPR_STMT`.
        let plain = vec![
            Stmt::ExprStmt(jsast::call(jsast::id("side_effect"), vec![jsast::id("x")])),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::id("x"),
                jsast::num(1.0),
            ))),
        ];
        let p_plain = scan_fn_opt_presence(&plain);
        assert!(p_plain.has(FnOptPresence::EXPR_STMT));
        assert!(!p_plain.has(FnOptPresence::DEAD_WRITE_CANDIDATE));
        assert!(!p_plain.has(FnOptPresence::RT_BOX));
        assert!(!p_plain.has(FnOptPresence::SLOT_OBJ));
        assert!(!p_plain.has(FnOptPresence::RT_SFP));
        assert!(!p_plain.has(FnOptPresence::ZERO_ADD));

        // Combined post-SROA body exercising zero-offset, slot-deref, sfp, dead write, and unbox.
        let mut body = vec![
            jsast::lets(vec![
                ("b".to_owned(), None),
                ("q".to_owned(), None),
                ("slot".to_owned(), None),
                ("s".to_owned(), None),
                ("dead".to_owned(), None),
                ("cell".to_owned(), Some(jsast::array(Vec::new()))),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("b"),
                jsast::array(vec![
                    jsast::num(1.0),
                    jsast::num(2.0),
                    jsast::num(3.0),
                    jsast::num(4.0),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                ptr::slot(jsast::id("b"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("slot"),
                ptr::slot(
                    jsast::id("buf"),
                    jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("i")),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                ast_util::call_rt(ShimHelper::Sfp, vec![jsast::id("q"), jsast::num(4.0)]),
            ),
            jsast::assign_stmt(AssignTarget::ident("dead"), jsast::num(99.0)),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("cell"), jsast::num(0.0)),
                jsast::binary(
                    BinOp::Add,
                    ptr::slot_element(jsast::id("slot")),
                    ptr::slot_element(jsast::id("s")),
                ),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("cell"), jsast::num(0.0)))),
        ];
        let p = scan_fn_opt_presence(&body);
        assert!(p.has(FnOptPresence::LEADING_UNINIT_LOCAL));
        assert!(p.has(FnOptPresence::LEADING_SINGLE_SLOT_ARRAY_INIT));
        assert!(p.has(FnOptPresence::ZERO_ADD));
        assert!(p.has(FnOptPresence::SLOT_OBJ));
        assert!(p.has(FnOptPresence::SLOT_PROP_READ));
        assert!(p.has(FnOptPresence::RT_SFP));
        assert!(p.has(FnOptPresence::DEAD_WRITE_CANDIDATE));

        run_post_sroa_passes(
            &["buf".to_owned(), "i".to_owned(), "p".to_owned()],
            &mut body,
        );
        let js = jsast::stmt_to_string(&Stmt::Block(body));
        assert!(
            js.contains("buf[i]")
                && !js.contains("slot =")
                && !js.contains("__rt.sfp")
                && !js.contains("dead =")
                && !js.contains("cell[0]"),
            "expected all gated post-SROA passes to run:\n{js}"
        );

        let mut untouched = vec![
            jsast::lets(vec![("dead".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("dead"), jsast::num(1.0)),
            Stmt::Return(Some(jsast::num(0.0))),
        ];
        let before = untouched.clone();
        run_post_speed_cleanup_if_changed(&[], &mut untouched, false);
        assert_eq!(untouched, before);
        run_post_speed_cleanup_if_changed(&[], &mut untouched, true);
        assert!(!jsast::stmt_to_string(&Stmt::Block(untouched)).contains("dead ="));

        // Post-SROA pass collapses both inline `(tmp = __rt.box(x), tmp.$b[tmp.$o])` and
        // param-overwritten `d = { $p: (d = __rt.box(d), d.$b[d.$o]), $m: v }`.
        let mut post_box = vec![
            jsast::lets(vec![("t".to_owned(), None), ("out".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("out"),
                jsast::object_of(vec![
                    (
                        "$p",
                        Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::ident("t"),
                                Box::new(ast_util::call_rt(ShimHelper::Box, vec![jsast::id("d")])),
                            ),
                            ptr::slot_element(jsast::id("t")),
                        ]),
                    ),
                    ("$m", jsast::id("v")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        run_post_sroa_passes(&["d".to_owned(), "v".to_owned()], &mut post_box);
        let post_box_js = jsast::stmt_to_string(&Stmt::Block(post_box));
        assert!(
            !post_box_js.contains("__rt.box") && post_box_js.contains("$p: d"),
            "post-SROA must collapse ephemeral __rt.box deref:\n{post_box_js}"
        );

        let mut post_param_box = vec![
            jsast::assign_stmt(AssignTarget::ident("d"), jsast::array(vec![jsast::id("d")])),
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    (
                        "$p",
                        Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::ident("d"),
                                Box::new(ast_util::call_rt(ShimHelper::Box, vec![jsast::id("d")])),
                            ),
                            ptr::slot_element(jsast::id("d")),
                        ]),
                    ),
                    ("$m", jsast::id("v")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ];
        run_post_sroa_passes(&["d".to_owned(), "v".to_owned()], &mut post_param_box);
        let post_param_js = jsast::stmt_to_string(&Stmt::Block(post_param_box));
        assert!(
            !post_param_js.contains("__rt.box") && post_param_js.contains("$p: d"),
            "post-SROA must collapse param-overwritten ephemeral __rt.box even with zero uninit lets:\n{post_param_js}"
        );
    }
}
