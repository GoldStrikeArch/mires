//! Loop-invariant field-property and slice-property candidate analysis and hoisting.

use std::collections::{BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    is_panic_callee, is_pure_math_callee, rt_shim_call, rt_shim_member, stmts_definitely_diverge,
    WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    extract_iter0_then_body_mut, is_pure_char_callee, loop_guaranteed_iter0_body,
    prop_name_written, DYNAMIC_PROP_WRITE_WILDCARD,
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

/// Exception-handling nesting context during [`FusedLoopScan`].
///
/// Replaces the `(in_try_any: bool, in_try_body: bool)` pair so the illegal
/// `(in_try_any: false, in_try_body: true)` state is unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum TryScope {
    /// Outside any `try { .. } catch { .. }`.
    #[default]
    Outside,
    /// Inside a `catch` handler not enclosed by any outer `try` body.
    CatchOnly,
    /// Inside a `try` body (including nested `catch` handlers inside an outer `try` body).
    TryBody,
}

impl TryScope {
    #[inline]
    const fn in_try_any(self) -> bool {
        !matches!(self, Self::Outside)
    }

    #[inline]
    const fn in_try_body(self) -> bool {
        matches!(self, Self::TryBody)
    }

    #[inline]
    const fn enter_try_body(self) -> Self {
        Self::TryBody
    }

    #[inline]
    const fn enter_catch_handler(self) -> Self {
        match self {
            Self::TryBody => Self::TryBody,
            Self::Outside | Self::CatchOnly => Self::CatchOnly,
        }
    }
}

/// Compact bitset of downward-inherited AST-walk activity flags for [`ScanScope`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScanFlags(u8);

impl ScanFlags {
    const WRITES: u8 = 1 << 0;
    const PROP_READS: u8 = 1 << 1;
    const UNWINDOW: u8 = 1 << 2;
    const MUT_NONDIV: u8 = 1 << 3;
    const IN_THROW: u8 = 1 << 4;
    const IN_RAW_ARRAY_TERNARY: u8 = 1 << 5;

    const FULL_LOOP: Self =
        Self(Self::WRITES | Self::PROP_READS | Self::UNWINDOW | Self::MUT_NONDIV);

    #[inline]
    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    const fn with(self, bit: u8) -> Self {
        Self(self.0 | bit)
    }

    #[inline]
    const fn without(self, bit: u8) -> Self {
        Self(self.0 & !bit)
    }
}

/// Immutable, `Copy` downward-propagated lexical/control-flow scope passed by value through
/// [`FusedLoopScan`] recursion, eliminating manual save/restore bookkeeping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScanScope {
    flags: ScanFlags,
    try_scope: TryScope,
}

impl ScanScope {
    const FULL_LOOP: Self = Self {
        flags: ScanFlags::FULL_LOOP,
        try_scope: TryScope::Outside,
    };

    const fn refresh_after_field_hoist(need_reads: bool) -> Self {
        let mut flags = ScanFlags(ScanFlags::MUT_NONDIV | ScanFlags::IN_THROW);
        if need_reads {
            flags = flags.with(ScanFlags::PROP_READS);
        }
        Self {
            flags,
            try_scope: TryScope::Outside,
        }
    }

    #[inline]
    const fn writes_active(self) -> bool {
        self.flags.contains(ScanFlags::WRITES)
    }

    #[inline]
    const fn prop_reads_active(self) -> bool {
        self.flags.contains(ScanFlags::PROP_READS)
    }

    #[inline]
    const fn unwindow_active(self) -> bool {
        self.flags.contains(ScanFlags::UNWINDOW)
    }

    #[inline]
    const fn mut_nondiv_active(self) -> bool {
        self.flags.contains(ScanFlags::MUT_NONDIV)
    }

    #[inline]
    const fn in_throw(self) -> bool {
        self.flags.contains(ScanFlags::IN_THROW)
    }

    #[inline]
    const fn in_raw_array_ternary(self) -> bool {
        self.flags.contains(ScanFlags::IN_RAW_ARRAY_TERNARY)
    }

    #[inline]
    const fn in_try_body(self) -> bool {
        self.try_scope.in_try_body()
    }

    #[inline]
    const fn without_mut_nondiv(mut self) -> Self {
        self.flags = self.flags.without(ScanFlags::MUT_NONDIV);
        self
    }

    #[inline]
    const fn without_prop_reads(mut self) -> Self {
        self.flags = self.flags.without(ScanFlags::PROP_READS);
        self
    }

    #[inline]
    const fn enter_diverging_branch(mut self) -> Self {
        if !self.try_scope.in_try_any() {
            self.flags = self.flags.without(ScanFlags::WRITES);
        }
        self.flags = self.flags.without(ScanFlags::PROP_READS);
        if !self.try_scope.in_try_body() {
            self.flags = self.flags.without(ScanFlags::MUT_NONDIV);
        }
        self
    }

    #[inline]
    const fn enter_throw(mut self) -> Self {
        self.flags = self.flags.with(ScanFlags::IN_THROW);
        self
    }

    #[inline]
    const fn enter_try_body(mut self) -> Self {
        self.try_scope = self.try_scope.enter_try_body();
        self
    }

    #[inline]
    const fn enter_catch_handler(mut self) -> Self {
        self.try_scope = self.try_scope.enter_catch_handler();
        self
    }

    #[inline]
    const fn enter_hoisted_window(mut self) -> Self {
        self.flags = self
            .flags
            .without(ScanFlags::PROP_READS)
            .without(ScanFlags::UNWINDOW);
        self
    }

    #[inline]
    const fn enter_raw_array_ternary(mut self) -> Self {
        self.flags = self.flags.with(ScanFlags::IN_RAW_ARRAY_TERNARY);
        self
    }
}

/// Monotone summary of mutating calls seen in a loop.
///
/// Replaces the `(has_mutating_call: bool, has_mutating_call_all: bool)` pair so the illegal
/// `(has_mutating_call: true, has_mutating_call_all: false)` state is unrepresentable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum MutatingCallSeen {
    /// No mutating call seen anywhere in the loop.
    #[default]
    None,
    /// Seen only on definitely-diverging paths outside `try` bodies.
    DivergingOnly,
    /// Seen on a non-diverging path (or inside a `try` body).
    NonDiverging,
}

impl MutatingCallSeen {
    #[inline]
    fn note(&mut self, mut_nondiv_active: bool) {
        if mut_nondiv_active {
            *self = Self::NonDiverging;
        } else if *self == Self::None {
            *self = Self::DivergingOnly;
        }
    }

    #[inline]
    const fn has_any(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    const fn has_nondiv(self) -> bool {
        matches!(self, Self::NonDiverging)
    }

    #[inline]
    const fn needs_check(self, mut_nondiv_active: bool) -> bool {
        match self {
            Self::None => true,
            Self::DivergingOnly => mut_nondiv_active,
            Self::NonDiverging => false,
        }
    }
}

/// Single-pass borrowed-key loop scanner fusing all candidate, write, read, unwindow, call,
/// nested-loop, and alias-presence analyses that previously required 10+ full-loop AST walks.
struct FusedLoopScan<'a> {
    local_names: &'a HashSet<String>,
    readonly_callees: Option<&'a BTreeSet<JsName>>,
    // Collected borrowed results (converted to owned `String` at most once per unique key).
    assigned_in_loop: HashSet<&'a str>,
    assigned_in_loop_closure: HashSet<String>,
    props_written_in_loop: HashSet<(&'a str, &'a str)>,
    any_prop_name_written: HashSet<&'a str>,
    field_prop_reads: HashMap<(&'a str, &'a str), usize>,
    slice_prop_reads: HashMap<(&'a str, &'a str), usize>,
    unwindow_field_reads: HashSet<(&'a str, &'a str)>,
    unwindow_target_idents: HashSet<&'a str>,
    unwindow_assigned_fields: Vec<(&'a str, &'a str, &'a str)>,
    ident_copy_srcs: Vec<&'a str>,
    mutating_call: MutatingCallSeen,
    has_non_panic: bool,
    has_nested_loop: bool,
    has_window_op: bool,
}

impl<'a> FusedLoopScan<'a> {
    fn new(
        local_names: &'a HashSet<String>,
        readonly_callees: Option<&'a BTreeSet<JsName>>,
    ) -> Self {
        Self {
            local_names,
            readonly_callees,
            assigned_in_loop: HashSet::new(),
            assigned_in_loop_closure: HashSet::new(),
            props_written_in_loop: HashSet::new(),
            any_prop_name_written: HashSet::new(),
            field_prop_reads: HashMap::new(),
            slice_prop_reads: HashMap::new(),
            unwindow_field_reads: HashSet::new(),
            unwindow_target_idents: HashSet::new(),
            unwindow_assigned_fields: Vec::new(),
            ident_copy_srcs: Vec::new(),
            mutating_call: MutatingCallSeen::None,
            has_non_panic: false,
            has_nested_loop: false,
            has_window_op: false,
        }
    }

    fn flush_unwindow_phase(&mut self) {
        if !self.unwindow_target_idents.is_empty() {
            for &(dst, obj, prop) in &self.unwindow_assigned_fields {
                if self.unwindow_target_idents.contains(dst) {
                    self.unwindow_field_reads.insert((obj, prop));
                }
            }
        }
        self.unwindow_target_idents.clear();
        self.unwindow_assigned_fields.clear();
    }

    #[inline]
    fn record_assign_meta(&mut self, dst: &'a str, rhs: &'a Expr, scope: ScanScope) {
        if scope.unwindow_active() {
            if let Some((Expr::Ident(obj), prop)) = static_prop_access(rhs) {
                if is_hoistable_field_prop(prop) {
                    self.unwindow_assigned_fields
                        .push((dst, obj.as_str(), prop));
                }
            }
        }
        if let Expr::Ident(src) = rhs {
            if src.as_str() != dst {
                self.ident_copy_srcs.push(src.as_str());
            }
        }
    }

    #[inline]
    fn note_mutating_call(&mut self, scope: ScanScope) {
        self.mutating_call.note(scope.mut_nondiv_active());
    }

    fn scan_stmts(&mut self, stmts: &'a [Stmt], scope: ScanScope) {
        for (i, stmt) in stmts.iter().enumerate() {
            let skip_mut_stmt = !scope.in_try_body()
                && matches!(stmt, Stmt::ExprStmt(_))
                && matches!(stmts.get(i + 1), Some(Stmt::Throw(_)));
            let stmt_scope = if skip_mut_stmt {
                scope.without_mut_nondiv()
            } else {
                scope
            };
            self.scan_stmt(stmt, stmt_scope);
        }
    }

    fn scan_if_branch(&mut self, branch: &'a [Stmt], scope: ScanScope) {
        let div = (scope.writes_active() || scope.prop_reads_active() || scope.mut_nondiv_active())
            && stmts_definitely_diverge(branch);
        let branch_scope = if div {
            scope.enter_diverging_branch()
        } else {
            scope
        };
        self.scan_stmts(branch, branch_scope);
    }

    fn scan_stmt(&mut self, stmt: &'a Stmt, scope: ScanScope) {
        match stmt {
            Stmt::FunctionDecl { .. } => {
                if scope.writes_active() {
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut self.assigned_in_loop_closure,
                        WriteScanMode::ALL,
                    );
                }
            }
            Stmt::Let(dst, init) => {
                if scope.writes_active() {
                    self.assigned_in_loop.insert(dst.as_str());
                }
                if let Some(rhs) = init {
                    self.record_assign_meta(dst.as_str(), rhs, scope);
                    self.scan_expr(rhs, scope);
                }
            }
            Stmt::Const(dst, rhs) => {
                if scope.writes_active() {
                    self.assigned_in_loop.insert(dst.as_str());
                }
                self.record_assign_meta(dst.as_str(), rhs, scope);
                self.scan_expr(rhs, scope);
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if scope.writes_active() {
                        self.assigned_in_loop.insert(dst.as_str());
                    }
                    if let Some(rhs) = init {
                        self.record_assign_meta(dst.as_str(), rhs, scope);
                        self.scan_expr(rhs, scope);
                    }
                }
            }
            Stmt::ExprStmt(e) => self.scan_expr(e, scope),
            Stmt::Return(opt) => {
                if let Some(e) = opt {
                    self.scan_expr(e, scope);
                }
            }
            Stmt::Throw(e) => {
                let throw_scope = if scope.in_try_body() {
                    scope
                } else {
                    scope.enter_throw()
                };
                self.scan_expr(e, throw_scope);
            }
            Stmt::If(c, a, b) => {
                self.scan_expr(c, scope);
                self.scan_if_branch(a, scope);
                if let Some(eb) = b {
                    self.scan_if_branch(eb, scope);
                }
            }
            Stmt::Switch(disc, cases) => {
                self.scan_expr(disc, scope);
                let test_scope = scope.without_prop_reads();
                for case in cases {
                    for t in case.tests() {
                        self.scan_expr(t, test_scope);
                    }
                    self.scan_stmts(case.body(), scope);
                }
            }
            Stmt::LoopForever(b) => {
                self.has_nested_loop = true;
                self.scan_stmts(b, scope);
            }
            Stmt::While(c, b) => {
                self.has_nested_loop = true;
                self.scan_expr(c, scope);
                self.scan_stmts(b, scope);
            }
            Stmt::Block(b) => self.scan_stmts(b, scope),
            Stmt::Labeled(_, inner) => self.scan_stmt(inner, scope),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if scope.writes_active() {
                    self.assigned_in_loop.insert(binding.as_str());
                }
                self.scan_stmts(body, scope.enter_try_body());
                self.scan_stmts(handler, scope.enter_catch_handler());
            }
            Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }

    fn scan_assign_target(&mut self, target: &'a AssignTarget, scope: ScanScope) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => self.scan_expr(obj, scope),
            AssignTarget::Index(obj, key) => {
                self.scan_expr(obj, scope);
                self.scan_expr(key, scope);
            }
        }
    }

    fn scan_call_expr(&mut self, callee: &'a Expr, args: &'a [ArgOrElem], scope: ScanScope) {
        let shim = rt_shim_member(callee);
        match shim {
            Some(ShimHelper::Unwindow) => {
                self.has_window_op = true;
                if scope.unwindow_active() {
                    if let Some(ArgOrElem::Value(arg0)) = args.first() {
                        if let Some((Expr::Ident(obj), prop)) = static_prop_access(arg0) {
                            if is_hoistable_field_prop(prop) {
                                self.unwindow_field_reads.insert((obj.as_str(), prop));
                            }
                        } else if let Expr::Ident(id) = arg0 {
                            self.unwindow_target_idents.insert(id.as_str());
                        }
                    }
                }
            }
            Some(ShimHelper::ArrayRef) => {
                self.has_window_op = true;
            }
            _ => {}
        }
        let is_panic = is_panic_callee(callee);
        let has_spread = args.iter().any(|a| a.as_value().is_none());
        if !scope.in_throw() {
            if is_panic {
                if scope.in_try_body() || has_spread {
                    self.has_non_panic = true;
                    if !scope.in_raw_array_ternary() {
                        self.note_mutating_call(scope);
                    }
                }
            } else {
                let pure_math_or_char = is_pure_math_callee(callee) || is_pure_char_callee(callee);
                if !self.has_non_panic && (!pure_math_or_char || has_spread) {
                    self.has_non_panic = true;
                }
                if !scope.in_raw_array_ternary()
                    && self.mutating_call.needs_check(scope.mut_nondiv_active())
                {
                    let is_readonly_rt =
                        matches!(shim, Some(ShimHelper::Unwindow | ShimHelper::ArrayRef));
                    let is_pure_array_check = matches!(
                        callee,
                        Expr::Member(obj, prop)
                            if (prop == "isView"
                                && matches!(obj.as_ref(), Expr::Ident(b) if b == "ArrayBuffer")
                                && !self.local_names.contains("ArrayBuffer"))
                                || (prop == "isArray"
                                    && matches!(obj.as_ref(), Expr::Ident(b) if b == "Array")
                                    && !self.local_names.contains("Array"))
                    );
                    let is_readonly_user = matches!(
                        callee,
                        Expr::Ident(name)
                            if !self.local_names.contains(name)
                                && self
                                    .readonly_callees
                                    .is_some_and(|ro| ro.contains(name.as_str()))
                    );
                    if has_spread
                        || (!pure_math_or_char
                            && !is_readonly_rt
                            && !is_pure_array_check
                            && !is_readonly_user)
                    {
                        self.note_mutating_call(scope);
                    }
                }
            }
        }
        self.scan_expr(callee, scope);
        for a in args {
            self.scan_expr(a.expr(), scope);
        }
    }

    fn scan_expr(&mut self, expr: &'a Expr, scope: ScanScope) {
        match expr {
            Expr::Arrow(..) => {
                if scope.writes_active() {
                    collect_written_idents_expr(expr, &mut self.assigned_in_loop_closure);
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_) => {}
            Expr::Raw(_) => {
                if !scope.in_throw() {
                    self.has_non_panic = true;
                    if !scope.in_raw_array_ternary() {
                        self.note_mutating_call(scope);
                    }
                }
            }
            Expr::Member(obj, prop) => {
                if scope.prop_reads_active() {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if is_hoistable_field_prop(prop) {
                            *self
                                .field_prop_reads
                                .entry((id.as_str(), prop.as_str()))
                                .or_default() += 1;
                        } else if is_slice_prop(prop) {
                            *self
                                .slice_prop_reads
                                .entry((id.as_str(), prop.as_str()))
                                .or_default() += 1;
                        }
                    }
                }
                self.scan_expr(obj, scope);
            }
            Expr::Index(obj, key) => {
                if let Expr::Str(prop) = key.as_ref() {
                    if scope.prop_reads_active() {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if is_hoistable_field_prop(prop) {
                                *self
                                    .field_prop_reads
                                    .entry((id.as_str(), prop.as_str()))
                                    .or_default() += 1;
                            } else if is_slice_prop(prop) {
                                *self
                                    .slice_prop_reads
                                    .entry((id.as_str(), prop.as_str()))
                                    .or_default() += 1;
                            }
                        }
                    }
                    self.scan_expr(obj, scope);
                } else {
                    self.scan_expr(obj, scope);
                    self.scan_expr(key, scope);
                }
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                let is_plain_assign = matches!(expr, Expr::Assign(..));
                match lhs {
                    AssignTarget::Ident(dst) => {
                        if scope.writes_active() {
                            self.assigned_in_loop.insert(dst.as_str());
                        }
                        if is_plain_assign {
                            self.record_assign_meta(dst.as_str(), rhs, scope);
                        }
                    }
                    AssignTarget::Member { object: obj, prop } => {
                        self.any_prop_name_written.insert(prop.as_str());
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.props_written_in_loop
                                .insert((id.as_str(), prop.as_str()));
                        }
                        self.scan_expr(obj, scope);
                    }
                    AssignTarget::Index(obj, key) => {
                        if let Expr::Str(prop) = key.as_ref() {
                            self.any_prop_name_written.insert(prop.as_str());
                            if let Expr::Ident(id) = obj.as_ref() {
                                self.props_written_in_loop
                                    .insert((id.as_str(), prop.as_str()));
                            }
                        } else {
                            self.any_prop_name_written
                                .insert(DYNAMIC_PROP_WRITE_WILDCARD);
                        }
                        self.scan_assign_target(lhs, scope);
                    }
                }
                self.scan_expr(rhs, scope);
            }
            Expr::Cond(c, t, e) => {
                let is_hoisted_window = matches!(
                    (c.as_ref(), t.as_ref()),
                    (Expr::Ident(hw), Expr::Ident(hb))
                        if hw.starts_with("$hw_") && hb.starts_with("$hb_")
                );
                let raw_arr_p = if matches!(rt_shim_call(e), Some((ShimHelper::ArrayRef, _))) {
                    self.has_window_op = true;
                    match_raw_array_to_ref_ident(expr, self.local_names)
                } else {
                    None
                };
                if let Some(p) = raw_arr_p {
                    if scope.unwindow_active() && !is_hoisted_window {
                        self.unwindow_target_idents.insert(p);
                    }
                }
                let mut child_scope = scope;
                if is_hoisted_window {
                    child_scope = child_scope.enter_hoisted_window();
                }
                if raw_arr_p.is_some() {
                    child_scope = child_scope.enter_raw_array_ternary();
                }
                self.scan_expr(c, child_scope);
                self.scan_expr(t, child_scope);
                self.scan_expr(e, child_scope);
            }
            Expr::Call(callee, args) => self.scan_call_expr(callee, args, scope),
            Expr::New(callee, args) => {
                if !scope.in_throw() {
                    self.has_non_panic = true;
                    if !scope.in_raw_array_ternary() {
                        self.note_mutating_call(scope);
                    }
                }
                self.scan_expr(callee, scope);
                for a in args {
                    self.scan_expr(a.expr(), scope);
                }
            }
            Expr::Unary(_, inner) => self.scan_expr(inner, scope),
            Expr::Binary(_, l, r) => {
                self.scan_expr(l, scope);
                self.scan_expr(r, scope);
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.scan_expr(e.expr(), scope);
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.scan_expr(v, scope);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.scan_expr(item, scope);
                }
            }
        }
    }
}

/// Compact summary bitset for a scanned loop in [`ScannedLoop`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ScannedLoopFlags(u8);

impl ScannedLoopFlags {
    const NESTED_LOOP: u8 = 1 << 0;
    const WINDOW_OP: u8 = 1 << 1;
    const MUTATING_CALL_ALL: u8 = 1 << 2;
    const INV_IDENT_COPY: u8 = 1 << 3;

    #[inline]
    fn set_if(&mut self, bit: u8, cond: bool) {
        if cond {
            self.0 |= bit;
        }
    }

    #[inline]
    const fn has_nested_loop(self) -> bool {
        (self.0 & Self::NESTED_LOOP) != 0
    }

    #[inline]
    const fn has_window_op(self) -> bool {
        (self.0 & Self::WINDOW_OP) != 0
    }

    #[inline]
    const fn has_mutating_call_all(self) -> bool {
        (self.0 & Self::MUTATING_CALL_ALL) != 0
    }

    #[inline]
    const fn has_inv_ident_copy(self) -> bool {
        (self.0 & Self::INV_IDENT_COPY) != 0
    }
}

struct ScannedLoop {
    analysis: LoopHoistAnalysis,
    slice_prop_reads: HashMap<(String, String), usize>,
    flags: ScannedLoopFlags,
}

fn scan_loop(
    stmts: &[Stmt],
    loop_idx: usize,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
    state: &LicmState,
) -> ScannedLoop {
    let lp = stmts[loop_idx].as_loop().expect("loop");
    let mut scan = FusedLoopScan::new(local_names, readonly_callees);
    if let Some(c) = lp.cond {
        scan.scan_expr(c, ScanScope::FULL_LOOP);
        scan.flush_unwindow_phase();
    }
    scan.scan_stmts(lp.body, ScanScope::FULL_LOOP);
    scan.flush_unwindow_phase();

    let mut assigned_in_loop = scan.assigned_in_loop_closure;
    assigned_in_loop.reserve(scan.assigned_in_loop.len());
    for id in scan.assigned_in_loop {
        assigned_in_loop.insert(id.to_owned());
    }
    let any_prop_name_written: HashSet<String> = scan
        .any_prop_name_written
        .into_iter()
        .map(str::to_owned)
        .collect();
    let has_inv_ident_copy = scan
        .ident_copy_srcs
        .iter()
        .any(|src| !assigned_in_loop.contains(*src));
    let has_mutating_call = scan.mutating_call.has_nondiv();
    let mut flags = ScannedLoopFlags::default();
    flags.set_if(ScannedLoopFlags::NESTED_LOOP, scan.has_nested_loop);
    flags.set_if(ScannedLoopFlags::WINDOW_OP, scan.has_window_op);
    flags.set_if(
        ScannedLoopFlags::MUTATING_CALL_ALL,
        scan.mutating_call.has_any(),
    );
    flags.set_if(ScannedLoopFlags::INV_IDENT_COPY, has_inv_ident_copy);

    // When the loop has a mutating call and no slice-property reads, neither field hoisting,
    // slice hoisting, nor window hoisting can fire: skip allocating the remaining maps and
    // computing `loop_non_null`.
    if has_mutating_call && scan.slice_prop_reads.is_empty() {
        return ScannedLoop {
            analysis: LoopHoistAnalysis {
                assigned_in_loop,
                props_written_in_loop: HashSet::new(),
                any_prop_name_written,
                field_prop_reads: HashMap::new(),
                unwindow_field_reads: HashSet::new(),
                has_non_panic: scan.has_non_panic,
                has_mutating_call: true,
                loop_non_null: HashSet::new(),
            },
            slice_prop_reads: HashMap::new(),
            flags,
        };
    }

    let props_written_in_loop: HashSet<(String, String)> = scan
        .props_written_in_loop
        .into_iter()
        .map(|(o, p)| (o.to_owned(), p.to_owned()))
        .collect();
    let field_prop_reads: HashMap<(String, String), usize> = if has_mutating_call {
        HashMap::new()
    } else {
        scan.field_prop_reads
            .into_iter()
            .map(|((o, p), n)| ((o.to_owned(), p.to_owned()), n))
            .collect()
    };
    let slice_prop_reads: HashMap<(String, String), usize> = scan
        .slice_prop_reads
        .into_iter()
        .map(|((o, p), n)| ((o.to_owned(), p.to_owned()), n))
        .collect();
    let unwindow_field_reads: HashSet<(String, String)> = if has_mutating_call {
        HashSet::new()
    } else {
        scan.unwindow_field_reads
            .into_iter()
            .map(|(o, p)| (o.to_owned(), p.to_owned()))
            .collect()
    };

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

    ScannedLoop {
        analysis: LoopHoistAnalysis {
            assigned_in_loop,
            props_written_in_loop,
            any_prop_name_written,
            field_prop_reads,
            unwindow_field_reads,
            has_non_panic: scan.has_non_panic,
            has_mutating_call,
            loop_non_null,
        },
        slice_prop_reads,
        flags,
    }
}

/// Refreshes `field_prop_reads`, `unwindow_field_reads`, `props_written_in_loop`, and
/// `any_prop_name_written` after Round 1 hoisted fields (rare path: only runs when Round 1 hoisted
/// at least one container field).
fn refresh_after_field_hoist(
    loop_stmt: &Stmt,
    analysis: &mut LoopHoistAnalysis,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
    need_reads: bool,
) {
    let Some(lp) = loop_stmt.as_loop() else {
        return;
    };
    if let Some(c) = lp.cond {
        collect_prop_writes_expr(c, &mut analysis.props_written_in_loop);
    }
    collect_prop_writes_stmts(lp.body, &mut analysis.props_written_in_loop);
    let mut scan = FusedLoopScan::new(local_names, readonly_callees);
    let scope = ScanScope::refresh_after_field_hoist(need_reads);
    if let Some(c) = lp.cond {
        scan.scan_expr(c, scope);
    }
    scan.scan_stmts(lp.body, scope);
    for p in scan.any_prop_name_written {
        analysis.any_prop_name_written.insert(p.to_owned());
    }
    if need_reads {
        analysis.unwindow_field_reads.clear();
        if let Some(c) = lp.cond {
            collect_unwindow_field_reads_expr(c, local_names, &mut analysis.unwindow_field_reads);
        }
        collect_unwindow_field_reads_stmts(
            lp.body,
            local_names,
            &mut analysis.unwindow_field_reads,
        );
        for ((o, p), n) in scan.field_prop_reads {
            analysis
                .field_prop_reads
                .insert((o.to_owned(), p.to_owned()), n);
        }
    }
}

/// Round 1 (mutation-free loops only): hoist repeated invariant container fields (`a.field`,
/// `a.b.field`) and propagate straight-line loop-local aliases (`G = $hp_0; G.buf` ->
/// `$hp_0.buf`, `ai = $hp_1; __rt.unwindow(ai)` -> `__rt.unwindow($hp_1)`) so Round 2 / Round 3
/// can hoist the underlying `.buf`/`.off`/`.len` and window-slot lanes out of the loop too.
///
/// Returns `(mutated_loop, ran_alias_prop)`.
fn hoist_loop_field_props(
    loop_stmt: &mut Stmt,
    scanned: &mut ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) -> (bool, bool) {
    if scanned.analysis.has_mutating_call {
        return (false, false);
    }
    let has_nested_loop = scanned.flags.has_nested_loop();
    let may_alias_prop_without_hoist = scanned.flags.has_inv_ident_copy()
        && (!scanned.slice_prop_reads.is_empty() || scanned.flags.has_window_op());
    let mut mutated_loop = false;
    let mut ran_alias_prop = false;
    for round in 0..2 {
        let mut field_cands: Vec<(String, String)> = scanned
            .analysis
            .field_prop_reads
            .drain()
            .filter_map(|((obj, prop), count)| {
                if matches!(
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
                ) || scanned.analysis.assigned_in_loop.contains(&obj)
                    || prop_name_written(&scanned.analysis.any_prop_name_written, &prop)
                    || !scanned.analysis.loop_non_null.contains(&obj)
                {
                    return None;
                }
                if count < 2 && !has_nested_loop {
                    let allow_single = (!state.non_null_props.is_empty()
                        || !scanned.analysis.unwindow_field_reads.is_empty())
                        && {
                            let key = (obj.clone(), prop.clone());
                            state.non_null_props.contains(&key)
                                || scanned.analysis.unwindow_field_reads.contains(&key)
                        };
                    if !allow_single {
                        return None;
                    }
                }
                Some((obj, prop))
            })
            .collect();
        field_cands.sort();
        let hoisted_any = !field_cands.is_empty();
        if hoisted_any {
            mutated_loop = true;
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
                if !state.non_null_props.is_empty()
                    && state.non_null_props.contains(&(obj.clone(), prop.clone()))
                {
                    scanned.analysis.loop_non_null.insert(tmp.clone());
                }
                f_subst.insert((obj, prop), tmp);
            }
            replace_hoisted_props_stmt(loop_stmt, &f_subst);
        }
        if hoisted_any || may_alias_prop_without_hoist {
            if let Some(lp) = loop_stmt.as_loop_mut() {
                let mut aliases = HashMap::new();
                propagate_loop_slice_aliases_stmts(
                    lp.body,
                    &scanned.analysis.assigned_in_loop,
                    cx.local_names,
                    &mut aliases,
                );
                mutated_loop = true;
                ran_alias_prop = true;
                cx.changed = true;
            }
        }
        // Refresh per-(ident, prop) writes (and next-round reads if round == 0) after Round 1
        // rewrites (e.g. `a.entries.len = f` -> `$hp_0.len = f`).
        if hoisted_any {
            refresh_after_field_hoist(
                loop_stmt,
                &mut scanned.analysis,
                cx.local_names,
                cx.readonly_callees,
                round == 0,
            );
        } else {
            break;
        }
    }
    (mutated_loop, ran_alias_prop)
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
    let has_prop_writes = !analysis.props_written_in_loop.is_empty();
    for ((obj, prop), _count) in prop_reads {
        if !is_slice_prop(&prop) || analysis.assigned_in_loop.contains(&obj) {
            continue;
        }
        if (analysis
            .any_prop_name_written
            .contains(DYNAMIC_PROP_WRITE_WILDCARD)
            || (analysis.any_prop_name_written.contains(&prop) && cx.escaped_locals.contains(&obj)))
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
        let is_uncond = analysis.loop_non_null.contains(&obj);
        if !is_uncond && !iter0_bases.is_some_and(|bases| bases.contains(&obj)) {
            continue;
        }
        if has_prop_writes
            && analysis
                .props_written_in_loop
                .contains(&(obj.clone(), prop.clone()))
        {
            continue;
        }
        if is_uncond {
            uncond_cands.push((obj, prop));
        } else {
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
/// inside call-free hot loops), returning any newly hoisted read-only `(buf, off)` local pairs.
fn hoist_loop_slice_props(
    loop_stmt: &mut Stmt,
    analysis: &LoopHoistAnalysis,
    prescanned_reads: Option<HashMap<(String, String), usize>>,
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) -> Vec<(String, String)> {
    let prop_reads = match prescanned_reads {
        Some(reads) => reads,
        None => {
            let lp = loop_stmt.as_loop().expect("loop");
            let mut collector = SlicePropReadCollector {
                out: HashMap::new(),
            };
            if let Some(c) = lp.cond {
                collector.visit_expr(c);
            }
            collector.visit_stmts(lp.body);
            collector
                .out
                .into_iter()
                .map(|((o, p), n)| ((o.to_owned(), p.to_owned()), n))
                .collect()
        }
    };
    if prop_reads.is_empty() {
        return Vec::new();
    }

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

    let mut hoisted_ro_pairs: Vec<(String, String)> = Vec::new();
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
        for obj in cx.readonly_slice_descriptors {
            let buf_tmp = subst
                .get(&(obj.clone(), mires_jsast::ptr::BUF.to_owned()))
                .or_else(|| subst.get(&(obj.clone(), "buf".to_owned())));
            let off_tmp = subst
                .get(&(obj.clone(), mires_jsast::ptr::OFF.to_owned()))
                .or_else(|| subst.get(&(obj.clone(), "off".to_owned())));
            if let (Some(hb), Some(ho)) = (buf_tmp, off_tmp) {
                hoisted_ro_pairs.push((hb.clone(), ho.clone()));
            }
        }
        hoisted_ro_pairs.sort();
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
    hoisted_ro_pairs
}

/// For proven read-only loop-invariant `(buf, off)` slice pairs with `>= 2` offset-added index
/// reads `buf[off + idx]` (or `buf[idx + off]` / `buf[off]`) inside `loop_stmt`, hoists a
/// zero-offset base view `hz = off === 0 ? buf : ArrayBuffer.isView(buf) ? buf.subarray(off) :
/// buf.slice(off)` before the loop and rewrites those reads to `hz[idx]`.
fn hoist_zero_offset_slice_bases(
    loop_stmt: &mut Stmt,
    assigned_in_loop: &HashSet<String>,
    pairs: &[(String, String)],
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if pairs.is_empty() || cx.local_names.contains("ArrayBuffer") {
        return;
    }

    struct ZeroOffScan<'a> {
        buf: &'a str,
        off: &'a str,
        reads: usize,
        has_write: bool,
    }
    impl Visit for ZeroOffScan<'_> {
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Index(obj, key) = target {
                if matches!(obj.as_ref(), Expr::Ident(id) if id == self.buf) {
                    self.has_write = true;
                }
                self.visit_expr(obj);
                self.visit_expr(key);
                return;
            }
            jsast::walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Index(obj, key) = expr {
                if matches!(obj.as_ref(), Expr::Ident(id) if id == self.buf) {
                    let matches_off = match key.as_ref() {
                        Expr::Ident(id) => id == self.off,
                        Expr::Binary(BinOp::Add, l, r) => {
                            matches!(l.as_ref(), Expr::Ident(id) if id == self.off)
                                || matches!(r.as_ref(), Expr::Ident(id) if id == self.off)
                        }
                        _ => false,
                    };
                    if matches_off {
                        self.reads += 1;
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }

    struct ZeroOffRewrite<'a> {
        buf: &'a str,
        off: &'a str,
        hz: &'a str,
    }
    impl VisitMut for ZeroOffRewrite<'_> {
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            jsast::walk_expr_mut(self, expr);
            let Expr::Index(obj, key) = expr else {
                return;
            };
            if !matches!(obj.as_ref(), Expr::Ident(id) if id == self.buf) {
                return;
            }
            let new_key = match key.as_mut() {
                Expr::Ident(id) if id == self.off => Some(jsast::num(0)),
                Expr::Binary(BinOp::Add, l, r) => {
                    if matches!(l.as_ref(), Expr::Ident(id) if id == self.off) {
                        Some(std::mem::replace(r.as_mut(), Expr::Undefined))
                    } else if matches!(r.as_ref(), Expr::Ident(id) if id == self.off) {
                        Some(std::mem::replace(l.as_mut(), Expr::Undefined))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(nk) = new_key {
                *obj.as_mut() = Expr::Ident(self.hz.to_owned());
                *key.as_mut() = nk;
            }
        }
    }

    for (buf, off) in pairs {
        if assigned_in_loop.contains(buf) || assigned_in_loop.contains(off) {
            continue;
        }
        let mut scan = ZeroOffScan {
            buf,
            off,
            reads: 0,
            has_write: false,
        };
        scan.visit_stmt(loop_stmt);
        if scan.has_write || scan.reads < 2 {
            continue;
        }
        let hz = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hz_");
        let buf_e = Expr::Ident(buf.clone());
        let off_e = Expr::Ident(off.clone());
        let init_rhs = jsast::cond(
            jsast::binary(BinOp::StrictEq, off_e.clone(), jsast::num(0)),
            buf_e.clone(),
            jsast::cond(
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf_e.clone()]),
                jsast::method_call(buf_e.clone(), "subarray", vec![off_e.clone()]),
                jsast::method_call(buf_e, "slice", vec![off_e]),
            ),
        );
        pre_hoisted_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(&hz),
            init_rhs,
        ));
        ZeroOffRewrite { buf, off, hz: &hz }.visit_stmt_mut(loop_stmt);
        cx.changed = true;
    }
}

pub(super) fn hoist_loop_props(
    stmts: &mut Vec<Stmt>,
    i: usize,
    cx: &mut HoistPropsCx<'_>,
    state: &mut LicmState,
) -> usize {
    let mut pre_hoisted_stmts: Vec<Stmt> = Vec::new();
    let mut initial_scan = scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state);

    // Hoist zero-offset read-only flat slice bases ONCE outside the outermost invariant loop
    // before recursing into nested loops (so `N[O + idx]` inside inner loops also uses `$hz_0[idx]`).
    if !cx.readonly_flat_pairs.is_empty() {
        let flat_pairs = cx.readonly_flat_pairs.to_vec();
        hoist_zero_offset_slice_bases(
            &mut stmts[i],
            &initial_scan.analysis.assigned_in_loop,
            &flat_pairs,
            cx,
            &mut pre_hoisted_stmts,
        );
    }

    let mut scanned = if initial_scan.flags.has_nested_loop() {
        let mut extra_inner_non_null: HashSet<String> = HashSet::new();
        let mut pre_mutated = false;

        // For mutation-free nested loops, hoist outer-loop-invariant field chains and window-slot
        // unpackings (`__rt.unwindow` / `raw_array_to_ref`) BEFORE recursing so they are hoisted
        // ONCE out of the outermost invariant loop instead of inside an outer loop.
        if !initial_scan.analysis.has_mutating_call {
            let prev_nn = initial_scan.analysis.loop_non_null.clone();
            let (field_mut, _) = hoist_loop_field_props(
                &mut stmts[i],
                &mut initial_scan,
                cx,
                state,
                &mut pre_hoisted_stmts,
            );
            pre_mutated |= field_mut;
            for nn in &initial_scan.analysis.loop_non_null {
                if !prev_nn.contains(nn) {
                    extra_inner_non_null.insert(nn.clone());
                }
            }
            if initial_scan.flags.has_window_op() {
                let before_len = pre_hoisted_stmts.len();
                hoist_loop_window_ops(
                    &mut stmts[i],
                    &initial_scan.analysis,
                    cx,
                    &mut pre_hoisted_stmts,
                );
                if pre_hoisted_stmts.len() != before_len {
                    pre_mutated = true;
                }
            }
        }

        // Hoist outer-loop-invariant slice descriptors (`a.$b`/`a.$o`/`a.$l`) and read-only
        // zero-offset bases BEFORE recursing into nested loops so inner loops never re-hoist
        // `ArrayBuffer.isView(L) ? L.subarray(X) : L.slice(X)` per outer iteration.
        if !initial_scan.slice_prop_reads.is_empty() || pre_mutated {
            let before_len = pre_hoisted_stmts.len();
            let prescanned_outer_slices =
                (!pre_mutated).then(|| std::mem::take(&mut initial_scan.slice_prop_reads));
            let outer_ro_pairs = hoist_loop_slice_props(
                &mut stmts[i],
                &initial_scan.analysis,
                prescanned_outer_slices,
                cx,
                &mut pre_hoisted_stmts,
            );
            if !outer_ro_pairs.is_empty() {
                hoist_zero_offset_slice_bases(
                    &mut stmts[i],
                    &initial_scan.analysis.assigned_in_loop,
                    &outer_ro_pairs,
                    cx,
                    &mut pre_hoisted_stmts,
                );
            }
            if pre_hoisted_stmts.len() != before_len {
                pre_mutated = true;
            }
        }

        // Recurse into nested loops to hoist inner-only invariants.
        let (written, prop_w, has_call) = if !pre_mutated {
            (
                initial_scan.analysis.assigned_in_loop,
                initial_scan.analysis.any_prop_name_written,
                initial_scan.analysis.has_mutating_call,
            )
        } else {
            let refreshed = scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state);
            (
                refreshed.analysis.assigned_in_loop,
                refreshed.analysis.any_prop_name_written,
                refreshed.analysis.has_mutating_call,
            )
        };
        if let Some(lp) = stmts[i].as_loop_mut() {
            let mut inner_st = state.clone();
            inner_st.non_null.extend(extra_inner_non_null);
            inner_st.invalidate_effects(written, prop_w, has_call);
            hoist_props_in_block(lp.body, cx, &mut inner_st);
        }

        scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state)
    } else {
        // Leaf loop fast path: if the loop has a mutating call and no slice-property reads, no
        // hoisting pass can fire.
        if initial_scan.analysis.has_mutating_call && initial_scan.slice_prop_reads.is_empty() {
            state.invalidate_effects(
                initial_scan.analysis.assigned_in_loop,
                initial_scan.analysis.any_prop_name_written,
                initial_scan.flags.has_mutating_call_all(),
            );
            if !pre_hoisted_stmts.is_empty() {
                let inserted = pre_hoisted_stmts.len();
                stmts.splice(i..i, pre_hoisted_stmts);
                return inserted;
            }
            return 0;
        }
        initial_scan
    };

    let (field_mutated, ran_alias_prop) = hoist_loop_field_props(
        &mut stmts[i],
        &mut scanned,
        cx,
        state,
        &mut pre_hoisted_stmts,
    );
    let prescanned_slices = (!field_mutated).then(|| std::mem::take(&mut scanned.slice_prop_reads));
    let hoisted_ro_pairs = hoist_loop_slice_props(
        &mut stmts[i],
        &scanned.analysis,
        prescanned_slices,
        cx,
        &mut pre_hoisted_stmts,
    );
    if !hoisted_ro_pairs.is_empty() {
        hoist_zero_offset_slice_bases(
            &mut stmts[i],
            &scanned.analysis.assigned_in_loop,
            &hoisted_ro_pairs,
            cx,
            &mut pre_hoisted_stmts,
        );
    }
    let mut ran_window_hoist = false;
    if !scanned.analysis.has_mutating_call && scanned.flags.has_window_op() {
        let before_len = pre_hoisted_stmts.len();
        hoist_loop_window_ops(&mut stmts[i], &scanned.analysis, cx, &mut pre_hoisted_stmts);
        ran_window_hoist = pre_hoisted_stmts.len() != before_len;
    }

    let spliced = pre_hoisted_stmts.len();
    if spliced > 0 {
        cx.changed = true;
        stmts.splice(i..i, pre_hoisted_stmts);
    }

    let post_has_mutating_call = if ran_alias_prop || ran_window_hoist {
        stmts[i + spliced].as_loop().is_some_and(|lp| {
            lp.cond
                .is_some_and(|c| expr_has_mutating_call(c, cx.local_names, cx.readonly_callees))
                || stmts_have_mutating_call(lp.body, cx.local_names, cx.readonly_callees, false)
        })
    } else {
        scanned.flags.has_mutating_call_all()
    };
    state.invalidate_effects(
        scanned.analysis.assigned_in_loop,
        scanned.analysis.any_prop_name_written,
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
        return !state.non_null_props.is_empty()
            && state.non_null_props.contains(&(b.clone(), prop.to_owned()));
    }
    match expr {
        Expr::Object(_) | Expr::Array(_) | Expr::New(..) => true,
        Expr::Ident(src) => state.non_null.contains(src),
        Expr::Cond(_, t, e) => {
            is_guaranteed_non_null_rhs_in(t, state) && is_guaranteed_non_null_rhs_in(e, state)
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => n
                .strip_prefix("$rt_")
                .is_some_and(is_non_null_rt_method_name),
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

struct SlicePropReadCollector<'a> {
    out: HashMap<(&'a str, &'a str), usize>,
}

impl<'a> SlicePropReadCollector<'a> {
    fn visit_stmts(&mut self, stmts: &'a [Stmt]) {
        for stmt in stmts {
            self.visit_stmt(stmt);
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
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
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => self.visit_expr(e),
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => self.visit_expr(e),
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) => self.visit_stmts(b),
            Stmt::While(c, b) => {
                self.visit_expr(c);
                self.visit_stmts(b);
            }
            Stmt::Labeled(_, inner) => self.visit_stmt(inner),
            Stmt::TryCatch { body, handler, .. } => {
                self.visit_stmts(body);
                self.visit_stmts(handler);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }

    fn visit_assign_target(&mut self, target: &'a AssignTarget) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => self.visit_expr(obj),
            AssignTarget::Index(obj, key) => {
                self.visit_expr(obj);
                self.visit_expr(key);
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Some((obj, prop)) = static_prop_access(expr) {
            if is_slice_prop(prop) {
                if let Expr::Ident(id) = obj {
                    *self.out.entry((id.as_str(), prop)).or_default() += 1;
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
            Expr::Member(obj, _) | Expr::Unary(_, obj) => self.visit_expr(obj),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.visit_expr(a);
                self.visit_expr(b);
            }
            Expr::Cond(c, t, e) => {
                self.visit_expr(c);
                self.visit_expr(t);
                self.visit_expr(e);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(a.expr());
                }
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.visit_expr(e.expr());
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.visit_expr(v);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.visit_expr(item);
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_)
            | Expr::Raw(_) => {}
        }
    }
}
#[cfg(test)]
mod fused_scan_tests {
    use super::*;
    use crate::lower::js::loop_opt::util::{
        collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts,
        expr_has_non_panic_call, stmts_have_non_panic_call,
    };

    struct RefFieldPropCollector<'a> {
        out: &'a mut HashMap<(String, String), usize>,
    }

    impl Visit for RefFieldPropCollector<'_> {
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
                if is_hoistable_field_prop(prop) {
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
            RefFieldPropCollector {
                out: &mut ref_field_reads,
            }
            .visit_expr(c);
            collect_unwindow_field_reads_expr(c, &local_names, &mut ref_unwindow_reads);
        }
        collect_written_idents_stmts_with(lp.body, &mut ref_assigned, WriteScanMode::NON_DIVERGING);
        collect_prop_writes_stmts(lp.body, &mut ref_prop_writes);
        collect_any_prop_name_writes_stmts(lp.body, &mut ref_any_prop_writes);
        RefFieldPropCollector {
            out: &mut ref_field_reads,
        }
        .visit_stmts(lp.body);
        collect_unwindow_field_reads_stmts(lp.body, &local_names, &mut ref_unwindow_reads);
        let ref_non_panic =
            lp.cond.is_some_and(expr_has_non_panic_call) || stmts_have_non_panic_call(lp.body);
        let ref_mutating = lp
            .cond
            .is_some_and(|c| expr_has_mutating_call(c, &local_names, Some(&readonly_callees)))
            || stmts_have_mutating_call(lp.body, &local_names, Some(&readonly_callees), true);

        let fused = scan_loop(
            &stmts,
            0,
            &local_names,
            Some(&readonly_callees),
            &LicmState::default(),
        )
        .analysis;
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

    #[test]
    fn non_null_rejects_callee_name_substrings_and_scan_guards_dynamic_writes_and_try_panic() {
        let state = LicmState::default();
        for name in ["foo_deref$", "bar_as_slice$", "baz_index$"] {
            assert!(
                !is_guaranteed_non_null_rhs_in(&jsast::call(jsast::id(name), vec![]), &state),
                "callee name substring heuristic must not classify {name} as non-null"
            );
        }
        assert!(is_guaranteed_non_null_rhs_in(
            &jsast::call(
                jsast::member(jsast::id("__rt"), "sfp"),
                vec![jsast::id("p"), jsast::num(4.0)],
            ),
            &state,
        ));

        let local_names: HashSet<String> = ["a", "i", "k", "other", "e"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. Dynamic `other[k] = 1` writes wildcard `"*"` and blocks named property hoisting.
        let dyn_loop = jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id("i"),
                jsast::member(jsast::id("a"), "count"),
            ),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("other"), jsast::id("k")),
                    jsast::num(1.0),
                ),
                jsast::expr_stmt(jsast::member(jsast::id("a"), "count")),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        );
        let dyn_stmts = vec![dyn_loop];
        let dyn_scan = scan_loop(&dyn_stmts, 0, &local_names, None, &state);
        let mut ref_any_writes = HashSet::new();
        collect_any_prop_name_writes_stmts(
            dyn_stmts[0].as_loop().unwrap().body,
            &mut ref_any_writes,
        );
        assert!(ref_any_writes.contains(DYNAMIC_PROP_WRITE_WILDCARD));
        assert_eq!(dyn_scan.analysis.any_prop_name_written, ref_any_writes);
        assert!(
            prop_name_written(&dyn_scan.analysis.any_prop_name_written, "count"),
            "wildcard dynamic write must match any named property"
        );

        // 2. Panic callee inside `try` is catchable -> counts as both non-panic and mutating call.
        let try_panic_loop = jsast::while_(
            jsast::id("i"),
            vec![Stmt::TryCatch {
                body: vec![jsast::expr_stmt(jsast::call(
                    jsast::id("core$panicking$panic"),
                    vec![jsast::id("a")],
                ))],
                binding: "e".to_owned(),
                handler: vec![],
            }],
        );
        let try_stmts = vec![try_panic_loop];
        let try_body = try_stmts[0].as_loop().unwrap().body;
        let try_scan = scan_loop(&try_stmts, 0, &local_names, None, &state);
        assert!(stmts_have_non_panic_call(try_body));
        assert!(stmts_have_mutating_call(try_body, &local_names, None, true));
        assert!(try_scan.analysis.has_non_panic);
        assert!(try_scan.analysis.has_mutating_call);

        // 3. Panic callee outside `try` with mutating arg call still visits args.
        let arg_mut_loop = jsast::while_(
            jsast::id("i"),
            vec![jsast::expr_stmt(jsast::call(
                jsast::id("core$panicking$panic"),
                vec![jsast::call(jsast::id("mut_arg"), vec![])],
            ))],
        );
        let arg_stmts = vec![arg_mut_loop];
        let arg_body = arg_stmts[0].as_loop().unwrap().body;
        let arg_scan = scan_loop(&arg_stmts, 0, &local_names, None, &state);
        assert!(stmts_have_non_panic_call(arg_body));
        assert!(stmts_have_mutating_call(arg_body, &local_names, None, true));
        assert!(arg_scan.analysis.has_non_panic);
        assert!(arg_scan.analysis.has_mutating_call);
    }

    #[test]
    fn scan_scope_try_nesting_and_mutating_call_lattice() {
        let base = ScanScope::FULL_LOOP;
        assert!(base.writes_active() && base.prop_reads_active() && base.unwindow_active());
        assert!(base.mut_nondiv_active() && !base.in_throw() && !base.in_try_body());

        // Outside try: catch handler enters CatchOnly (in_try_any, !in_try_body).
        let catch_only = base.enter_catch_handler();
        assert_eq!(catch_only.try_scope, TryScope::CatchOnly);
        assert!(catch_only.try_scope.in_try_any() && !catch_only.in_try_body());

        // Inside try body: nested catch handler preserves TryBody.
        let in_try = base.enter_try_body();
        assert_eq!(in_try.try_scope, TryScope::TryBody);
        assert_eq!(in_try.enter_catch_handler().try_scope, TryScope::TryBody);

        // Diverging branch suppression respects TryScope lattice:
        // - Outside: clears writes, prop_reads, mut_nondiv
        let div_out = base.enter_diverging_branch();
        assert!(
            !div_out.writes_active()
                && !div_out.prop_reads_active()
                && !div_out.mut_nondiv_active()
        );
        // - CatchOnly: keeps writes, clears prop_reads and mut_nondiv
        let div_catch = catch_only.enter_diverging_branch();
        assert!(
            div_catch.writes_active()
                && !div_catch.prop_reads_active()
                && !div_catch.mut_nondiv_active()
        );
        // - TryBody: keeps writes and mut_nondiv, clears prop_reads
        let div_try = in_try.enter_diverging_branch();
        assert!(
            div_try.writes_active() && !div_try.prop_reads_active() && div_try.mut_nondiv_active()
        );

        // MutatingCallSeen monotone lattice.
        let mut seen = MutatingCallSeen::None;
        assert!(!seen.has_any() && !seen.has_nondiv() && seen.needs_check(false));
        seen.note(false);
        assert_eq!(seen, MutatingCallSeen::DivergingOnly);
        assert!(seen.has_any() && !seen.has_nondiv());
        assert!(!seen.needs_check(false) && seen.needs_check(true));
        seen.note(true);
        assert_eq!(seen, MutatingCallSeen::NonDiverging);
        assert!(seen.has_any() && seen.has_nondiv() && !seen.needs_check(true));
        seen.note(false);
        assert_eq!(seen, MutatingCallSeen::NonDiverging);
    }
}
