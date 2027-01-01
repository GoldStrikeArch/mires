//! Loop-invariant field-property and slice-property candidate analysis and hoisting.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    count_ident_reads_expr, expr_has_side_effect, expr_reads_ident, is_panic_callee,
    negate_bool_expr, rt_shim_call, rt_shim_member, scan_local_rw_usage, stmts_definitely_diverge,
    subst_ident_stmts, visit_local_writes_stmts, LocalRwSummary, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    expr_has_non_panic_call, expr_is_proven_int32_or_u32, extract_iter0_then_body_mut,
    is_nv_buf_realloc_helper, is_pure_char_callee, is_pure_math_callee_ext,
    is_readonly_shim_helper, loop_guaranteed_iter0_body, prop_name_written,
    stmts_definitely_exit_loop, stmts_have_non_panic_call, DYNAMIC_PROP_WRITE_WILDCARD,
};

use super::alias::{
    collect_first_eval_prop_bases_expr, collect_iter0_non_null_stmts, collect_prop_writes_expr,
    collect_prop_writes_stmts, extract_iter0_guard_and_bases, propagate_loop_slice_aliases_stmts,
    prune_escaped_fresh_expr, prune_escaped_fresh_stmts, replace_hoisted_props_stmt,
};
use super::window::{
    collect_unwindow_field_reads_expr, collect_unwindow_field_reads_stmts, expr_has_mutating_call,
    hoist_loop_window_ops, match_raw_array_to_ref_ident, stmts_have_mutating_call,
};
use super::{
    get_or_scan_rw, hoist_props_in_block, static_prop_access, static_target_prop_access,
    HoistPropsCx, LicmState, LoopHoistAnalysis, LoopTree, LoopTreeFlags, StmtTreeChildren,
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
    loop_fresh_objs: &'a HashSet<String>,
    loop_fresh_bufs: &'a HashSet<String>,
    /// Straight-line locals guaranteed to hold a finite 32-bit JS integer at the current program
    /// point (cleared at control-flow joins/loops so iteration-0 live-in values are never trusted).
    proven_int32: HashSet<&'a str>,
    // Collected borrowed results (converted to owned `String` at most once per unique key).
    assigned_in_loop: HashSet<&'a str>,
    assigned_in_loop_closure: HashSet<String>,
    props_written_in_loop: HashSet<(&'a str, &'a str)>,
    any_prop_name_written: HashSet<&'a str>,
    call_mutated_objs: HashSet<&'a str>,
    field_prop_reads: HashMap<(&'a str, &'a str), usize>,
    slice_prop_reads: HashMap<(&'a str, &'a str), usize>,
    unwindow_field_reads: HashSet<(&'a str, &'a str)>,
    unwindow_target_idents: HashSet<&'a str>,
    slice_target_idents: HashSet<&'a str>,
    hot_single_field_reads: HashSet<(&'a str, &'a str)>,
    unwindow_assigned_fields: Vec<(&'a str, &'a str, &'a str)>,
    resolve_fn_addr_idents: BTreeSet<&'a str>,
    declared_in_loop: HashSet<&'a str>,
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
        loop_fresh_objs: &'a HashSet<String>,
        loop_fresh_bufs: &'a HashSet<String>,
    ) -> Self {
        Self {
            local_names,
            readonly_callees,
            loop_fresh_objs,
            loop_fresh_bufs,
            proven_int32: HashSet::new(),
            assigned_in_loop: HashSet::new(),
            assigned_in_loop_closure: HashSet::new(),
            props_written_in_loop: HashSet::new(),
            any_prop_name_written: HashSet::new(),
            call_mutated_objs: HashSet::new(),
            field_prop_reads: HashMap::new(),
            slice_prop_reads: HashMap::new(),
            unwindow_field_reads: HashSet::new(),
            unwindow_target_idents: HashSet::new(),
            slice_target_idents: HashSet::new(),
            hot_single_field_reads: HashSet::new(),
            unwindow_assigned_fields: Vec::new(),
            resolve_fn_addr_idents: BTreeSet::new(),
            declared_in_loop: HashSet::new(),
            ident_copy_srcs: Vec::new(),
            mutating_call: MutatingCallSeen::None,
            has_non_panic: false,
            has_nested_loop: false,
            has_window_op: false,
        }
    }

    fn flush_unwindow_phase(&mut self) {
        if !self.unwindow_target_idents.is_empty() || !self.slice_target_idents.is_empty() {
            for &(dst, obj, prop) in &self.unwindow_assigned_fields {
                if self.unwindow_target_idents.contains(dst) {
                    self.unwindow_field_reads.insert((obj, prop));
                }
                if self.slice_target_idents.contains(dst) {
                    self.hot_single_field_reads.insert((obj, prop));
                }
            }
        }
        self.unwindow_target_idents.clear();
        self.slice_target_idents.clear();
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
            let next_non_meta = stmts[i + 1..].iter().find(|s| !is_meta_stmt(s));
            let skip_mut_stmt = !scope.in_try_body()
                && matches!(stmt, Stmt::ExprStmt(_))
                && matches!(next_non_meta, Some(Stmt::Throw(_)));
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
                self.declared_in_loop.insert(dst.as_str());
                if scope.writes_active() {
                    self.assigned_in_loop.insert(dst.as_str());
                }
                if let Some(rhs) = init {
                    self.record_assign_meta(dst.as_str(), rhs, scope);
                    self.scan_expr(rhs, scope);
                    if expr_is_proven_int32_or_u32(rhs, &self.proven_int32) {
                        self.proven_int32.insert(dst.as_str());
                    } else {
                        self.proven_int32.remove(dst.as_str());
                    }
                } else {
                    self.proven_int32.remove(dst.as_str());
                }
            }
            Stmt::Const(dst, rhs) => {
                self.declared_in_loop.insert(dst.as_str());
                if scope.writes_active() {
                    self.assigned_in_loop.insert(dst.as_str());
                }
                self.record_assign_meta(dst.as_str(), rhs, scope);
                self.scan_expr(rhs, scope);
                if expr_is_proven_int32_or_u32(rhs, &self.proven_int32) {
                    self.proven_int32.insert(dst.as_str());
                } else {
                    self.proven_int32.remove(dst.as_str());
                }
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    self.declared_in_loop.insert(dst.as_str());
                    if scope.writes_active() {
                        self.assigned_in_loop.insert(dst.as_str());
                    }
                    if let Some(rhs) = init {
                        self.record_assign_meta(dst.as_str(), rhs, scope);
                        self.scan_expr(rhs, scope);
                        if expr_is_proven_int32_or_u32(rhs, &self.proven_int32) {
                            self.proven_int32.insert(dst.as_str());
                        } else {
                            self.proven_int32.remove(dst.as_str());
                        }
                    } else {
                        self.proven_int32.remove(dst.as_str());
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
                let saved_i32 = self.proven_int32.clone();
                self.scan_if_branch(a, scope);
                let after_a = std::mem::replace(&mut self.proven_int32, saved_i32.clone());
                if let Some(eb) = b {
                    self.scan_if_branch(eb, scope);
                    self.proven_int32.retain(|id| after_a.contains(id));
                } else {
                    self.proven_int32 = saved_i32;
                    self.proven_int32.retain(|id| after_a.contains(id));
                }
            }
            Stmt::Switch(disc, cases) => {
                self.scan_expr(disc, scope);
                self.proven_int32.clear();
                let test_scope = scope.without_prop_reads();
                for case in cases {
                    for t in case.tests() {
                        self.scan_expr(t, test_scope);
                    }
                    self.proven_int32.clear();
                    self.scan_stmts(case.body(), scope);
                }
                self.proven_int32.clear();
            }
            Stmt::LoopForever(b) => {
                self.has_nested_loop = true;
                self.proven_int32.clear();
                self.scan_stmts(b, scope);
                self.proven_int32.clear();
            }
            Stmt::While(c, b) => {
                self.has_nested_loop = true;
                self.proven_int32.clear();
                self.scan_expr(c, scope);
                self.scan_stmts(b, scope);
                self.proven_int32.clear();
            }
            Stmt::Block(b) => self.scan_stmts(b, scope),
            Stmt::Labeled(_, inner) => self.scan_stmt(inner, scope),
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.declared_in_loop.insert(binding.as_str());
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
            Some(ShimHelper::ResolveFnAddr) if scope.writes_active() && !scope.in_throw() => {
                if let [ArgOrElem::Value(Expr::Ident(id))] = args {
                    if self.local_names.contains(id.as_str()) {
                        self.resolve_fn_addr_idents.insert(id.as_str());
                    }
                }
            }
            _ => {}
        }
        let is_panic = is_panic_callee(callee);
        let has_spread = args.iter().any(|a| a.as_value().is_none());
        let is_nv_realloc = shim.is_some_and(is_nv_buf_realloc_helper);
        // Unconditionally record `.buf` mutation for every `NvGrow*`/`NvReserve*` helper (even
        // inside `try`, diverging arms, or `refresh_after_field_hoist`) so `v.buf` is never hoisted
        // across a reallocation.
        if is_nv_realloc {
            if let Some(ArgOrElem::Value(Expr::Ident(v))) = args.first() {
                self.props_written_in_loop.insert((v.as_str(), "buf"));
                if !self.loop_fresh_objs.contains(v) {
                    self.any_prop_name_written.insert("buf");
                }
            } else {
                self.any_prop_name_written.insert("buf");
            }
        }
        let pure_math_or_char =
            is_pure_math_callee_ext(callee, self.local_names) || is_pure_char_callee(callee);
        let is_readonly_rt = shim.is_some_and(is_readonly_shim_helper);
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
        // Fresh-local `NvGrow*`/`NvReserve*` only replaces `v.buf` and never aliases other objects.
        let is_fresh_nv_realloc = !scope.in_try_body()
            && !has_spread
            && is_nv_realloc
            && matches!(
                args.first(),
                Some(ArgOrElem::Value(Expr::Ident(v))) if self.loop_fresh_objs.contains(v)
            );
        // Fresh-local `NvBoxTrackSlot(v.buf, idx, val)` only writes numeric indices of
        // `v.buf` (plus internal `_boxes`) and cannot alias any other object's properties.
        let is_fresh_nv_track = !scope.in_try_body()
            && !has_spread
            && shim == Some(ShimHelper::NvBoxTrackSlot)
            && matches!(
                args.first(),
                Some(ArgOrElem::Value(a0))
                    if matches!(
                        static_prop_access(a0),
                        Some((Expr::Ident(v), "buf")) if self.loop_fresh_bufs.contains(v)
                    )
            );
        // Defense-in-depth: any object passed directly to (or receiver of) a non-read-only call
        // other than `arg0` of `NvGrow*`/`NvReserve*` (already marked `(v, "buf")` written) must
        // never have its properties hoisted out of the loop.
        let non_readonly_call = if is_panic {
            scope.in_try_body() || has_spread
        } else {
            has_spread
                || (!pure_math_or_char
                    && !is_readonly_rt
                    && !is_pure_array_check
                    && !is_readonly_user)
        };
        if non_readonly_call && !is_fresh_nv_track {
            let skip_arg0 = is_nv_realloc && matches!(args.first(), Some(ArgOrElem::Value(_)));
            for (idx, a) in args.iter().enumerate() {
                if idx == 0 && skip_arg0 {
                    continue;
                }
                if let Expr::Ident(id) = a.expr() {
                    self.call_mutated_objs.insert(id.as_str());
                }
            }
            if !is_nv_realloc {
                if let Expr::Member(obj, _) | Expr::Index(obj, _) = callee {
                    if let Expr::Ident(id) = obj.as_ref() {
                        self.call_mutated_objs.insert(id.as_str());
                    }
                }
            }
        }
        if !scope.in_throw() {
            if is_panic {
                if scope.in_try_body() || has_spread {
                    self.has_non_panic = true;
                    if !scope.in_raw_array_ternary() {
                        self.note_mutating_call(scope);
                    }
                }
            } else {
                if !self.has_non_panic && (!pure_math_or_char || has_spread) {
                    self.has_non_panic = true;
                }
                if !scope.in_raw_array_ternary()
                    && self.mutating_call.needs_check(scope.mut_nondiv_active())
                    && (has_spread
                        || (!pure_math_or_char
                            && !is_readonly_rt
                            && !is_fresh_nv_realloc
                            && !is_fresh_nv_track
                            && !is_pure_array_check
                            && !is_readonly_user))
                {
                    self.note_mutating_call(scope);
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
                            if scope.unwindow_active() {
                                self.slice_target_idents.insert(id.as_str());
                            }
                        }
                    } else if scope.unwindow_active() && is_slice_prop(prop) {
                        if let Some((Expr::Ident(root), field)) = static_prop_access(obj) {
                            if is_hoistable_field_prop(field) {
                                self.hot_single_field_reads.insert((root.as_str(), field));
                            }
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
                                if scope.unwindow_active() {
                                    self.slice_target_idents.insert(id.as_str());
                                }
                            }
                        } else if scope.unwindow_active() && is_slice_prop(prop) {
                            if let Some((Expr::Ident(root), field)) = static_prop_access(obj) {
                                if is_hoistable_field_prop(field) {
                                    self.hot_single_field_reads.insert((root.as_str(), field));
                                }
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
                        self.scan_expr(rhs, scope);
                        if is_plain_assign && expr_is_proven_int32_or_u32(rhs, &self.proven_int32) {
                            self.proven_int32.insert(dst.as_str());
                        } else {
                            self.proven_int32.remove(dst.as_str());
                        }
                        return;
                    }
                    AssignTarget::Member { object: obj, prop } => {
                        let is_fresh = matches!(
                            obj.as_ref(),
                            Expr::Ident(id) if self.loop_fresh_objs.contains(id)
                        );
                        if !is_fresh {
                            self.any_prop_name_written.insert(prop.as_str());
                        }
                        if let Expr::Ident(id) = obj.as_ref() {
                            self.props_written_in_loop
                                .insert((id.as_str(), prop.as_str()));
                        }
                        self.scan_expr(obj, scope);
                    }
                    AssignTarget::Index(obj, key) => {
                        if let Expr::Str(prop) = key.as_ref() {
                            let is_fresh = matches!(
                                obj.as_ref(),
                                Expr::Ident(id) if self.loop_fresh_objs.contains(id)
                            );
                            if !is_fresh {
                                self.any_prop_name_written.insert(prop.as_str());
                            }
                            if let Expr::Ident(id) = obj.as_ref() {
                                self.props_written_in_loop
                                    .insert((id.as_str(), prop.as_str()));
                            }
                        } else {
                            let is_fresh_buf_write = matches!(
                                static_prop_access(obj),
                                Some((Expr::Ident(v), "buf")) if self.loop_fresh_bufs.contains(v)
                            );
                            let is_int_key = expr_is_proven_int32_or_u32(key, &self.proven_int32);
                            if !is_fresh_buf_write && !is_int_key {
                                self.any_prop_name_written
                                    .insert(DYNAMIC_PROP_WRITE_WILDCARD);
                            }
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
pub(super) struct ScannedLoopFlags(u8);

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
    pub(super) const fn has_nested_loop(self) -> bool {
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

pub(super) struct ScannedLoop {
    pub(super) analysis: LoopHoistAnalysis,
    slice_prop_reads: HashMap<(String, String), usize>,
    hot_single_field_reads: HashSet<(String, String)>,
    invariant_resolve_fn_addrs: Vec<String>,
    pub(super) flags: ScannedLoopFlags,
}

/// Collects direct `Ident(obj).prop` hoistable field reads appearing in unconditional loop-header
/// expressions (a `while` condition, or leading straight-line statements plus the first `if`
/// condition of a `for (;;)` loop), so call-free hot loops can hoist single-use loop bounds like
/// `if (f === g.end) break;` alongside slice-feeding fields like `e = g.ptr;`.
fn collect_header_field_reads_expr(expr: &Expr, out: &mut HashSet<(String, String)>) {
    struct HeaderFieldVisitor<'a> {
        out: &'a mut HashSet<(String, String)>,
    }
    impl Visit for HeaderFieldVisitor<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, .. } => self.visit_expr(object),
                AssignTarget::Index(obj, key) => {
                    self.visit_expr(obj);
                    self.visit_expr(key);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((Expr::Ident(obj), prop)) = static_prop_access(expr) {
                if is_hoistable_field_prop(prop) {
                    self.out.insert((obj.clone(), prop.to_owned()));
                }
            }
            match expr {
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.visit_expr(l),
                Expr::Cond(c, _, _) => self.visit_expr(c),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    HeaderFieldVisitor { out }.visit_expr(expr);
}

fn scan_loop(
    stmts: &[Stmt],
    loop_idx: usize,
    local_names: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
    state: &LicmState,
) -> ScannedLoop {
    let lp = stmts[loop_idx].as_loop().expect("loop");
    // Filter pre-loop fresh locals to those neither reassigned nor escaped inside the loop itself.
    let mut loop_fresh_objs = state.fresh_unaliased_objs.clone();
    let mut loop_fresh_bufs = state.fresh_unaliased_bufs.clone();
    if !loop_fresh_objs.is_empty() || !loop_fresh_bufs.is_empty() {
        let mut loop_assigned = HashSet::new();
        if let Some(c) = lp.cond {
            collect_written_idents_expr(c, &mut loop_assigned);
            prune_escaped_fresh_expr(c, &mut loop_fresh_objs, &mut loop_fresh_bufs);
        }
        collect_written_idents_stmts_with(lp.body, &mut loop_assigned, WriteScanMode::ALL);
        prune_escaped_fresh_stmts(lp.body, &mut loop_fresh_objs, &mut loop_fresh_bufs);
        for w in &loop_assigned {
            loop_fresh_objs.remove(w);
            loop_fresh_bufs.remove(w);
        }
    }
    let mut scan = FusedLoopScan::new(
        local_names,
        readonly_callees,
        &loop_fresh_objs,
        &loop_fresh_bufs,
    );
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
    let invariant_resolve_fn_addrs: Vec<String> = if local_names.contains("__rt") {
        Vec::new()
    } else {
        scan.resolve_fn_addr_idents
            .into_iter()
            .filter(|id| !assigned_in_loop.contains(*id) && !scan.declared_in_loop.contains(*id))
            .map(str::to_owned)
            .collect()
    };
    let mut flags = ScannedLoopFlags::default();
    flags.set_if(ScannedLoopFlags::NESTED_LOOP, scan.has_nested_loop);
    flags.set_if(ScannedLoopFlags::WINDOW_OP, scan.has_window_op);
    flags.set_if(
        ScannedLoopFlags::MUTATING_CALL_ALL,
        scan.mutating_call.has_any(),
    );
    flags.set_if(ScannedLoopFlags::INV_IDENT_COPY, has_inv_ident_copy);

    let props_written_in_loop: HashSet<(String, String)> = scan
        .props_written_in_loop
        .into_iter()
        .map(|(o, p)| (o.to_owned(), p.to_owned()))
        .collect();
    let call_mutated_objs: HashSet<String> = scan
        .call_mutated_objs
        .into_iter()
        .map(str::to_owned)
        .collect();
    // When the loop has a mutating call and no slice-property reads, keep `props_written_in_loop`,
    // `call_mutated_objs`, `loop_fresh_objs`, and `loop_fresh_bufs` so guarded specialization can
    // still analyze it.
    if has_mutating_call && scan.slice_prop_reads.is_empty() {
        return ScannedLoop {
            analysis: LoopHoistAnalysis {
                assigned_in_loop,
                props_written_in_loop,
                any_prop_name_written,
                call_mutated_objs,
                field_prop_reads: HashMap::new(),
                unwindow_field_reads: HashSet::new(),
                has_non_panic: scan.has_non_panic,
                has_mutating_call: true,
                loop_non_null: HashSet::new(),
                loop_fresh_objs,
                loop_fresh_bufs,
            },
            slice_prop_reads: HashMap::new(),
            hot_single_field_reads: HashSet::new(),
            invariant_resolve_fn_addrs,
            flags,
        };
    }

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
    let mut hot_single_field_reads: HashSet<(String, String)> =
        if has_mutating_call || scan.has_non_panic {
            HashSet::new()
        } else {
            scan.hot_single_field_reads
                .into_iter()
                .map(|(o, p)| (o.to_owned(), p.to_owned()))
                .collect()
        };
    if !has_mutating_call && !scan.has_non_panic {
        if let Some(c) = lp.cond {
            collect_header_field_reads_expr(c, &mut hot_single_field_reads);
        } else {
            for s in lp.body {
                match s {
                    Stmt::Loc(_)
                    | Stmt::Comment(_)
                    | Stmt::ExprStmt(_)
                    | Stmt::Const(_, _)
                    | Stmt::Let(_, Some(_)) => {}
                    Stmt::If(c, exit_b, None)
                        if stmts_definitely_exit_loop_skip_meta(exit_b, lp.label) =>
                    {
                        collect_header_field_reads_expr(c, &mut hot_single_field_reads);
                        break;
                    }
                    Stmt::If(c, then_b, Some(else_b))
                        if stmts_definitely_exit_loop_skip_meta(else_b, lp.label)
                            || stmts_definitely_exit_loop_skip_meta(then_b, lp.label) =>
                    {
                        collect_header_field_reads_expr(c, &mut hot_single_field_reads);
                        break;
                    }
                    _ => break,
                }
            }
        }
    }

    let mut loop_non_null = state.non_null.clone();
    // Any object unconditionally dereferenced on loop entry (e.g. `while (g < a.len)` or
    // leading straight-line statements of `for (;;)`) is non-null on entry.
    if let Some(c) = lp.cond {
        collect_first_eval_prop_bases_expr(c, local_names, &mut loop_non_null);
    } else {
        for s in lp.body {
            match s {
                Stmt::Loc(_) | Stmt::Comment(_) => {}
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
            call_mutated_objs,
            field_prop_reads,
            unwindow_field_reads,
            has_non_panic: scan.has_non_panic,
            has_mutating_call,
            loop_non_null,
            loop_fresh_objs,
            loop_fresh_bufs,
        },
        slice_prop_reads,
        hot_single_field_reads,
        invariant_resolve_fn_addrs,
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
    let mut scan = FusedLoopScan::new(
        local_names,
        readonly_callees,
        &analysis.loop_fresh_objs,
        &analysis.loop_fresh_bufs,
    );
    let scope = ScanScope::refresh_after_field_hoist(need_reads);
    if let Some(c) = lp.cond {
        scan.scan_expr(c, scope);
    }
    scan.scan_stmts(lp.body, scope);
    for (o, p) in scan.props_written_in_loop {
        analysis
            .props_written_in_loop
            .insert((o.to_owned(), p.to_owned()));
    }
    for p in scan.any_prop_name_written {
        analysis.any_prop_name_written.insert(p.to_owned());
    }
    for obj in scan.call_mutated_objs {
        analysis.call_mutated_objs.insert(obj.to_owned());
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
                        || !scanned.analysis.unwindow_field_reads.is_empty()
                        || !scanned.hot_single_field_reads.is_empty())
                        && {
                            let key = (obj.clone(), prop.clone());
                            state.non_null_props.contains(&key)
                                || scanned.analysis.unwindow_field_reads.contains(&key)
                                || (!scanned.analysis.has_non_panic
                                    && scanned.hot_single_field_reads.contains(&key))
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
        if !is_slice_prop(&prop)
            || analysis.assigned_in_loop.contains(&obj)
            || (analysis.call_mutated_objs.contains(&obj) && !cx.immutable_slices.contains(&obj))
        {
            continue;
        }
        let is_unaliased_local = cx.local_names.contains(&obj)
            && (!cx.escaped_locals.contains(&obj) || analysis.loop_fresh_objs.contains(&obj));
        if (analysis
            .any_prop_name_written
            .contains(DYNAMIC_PROP_WRITE_WILDCARD)
            || (analysis.any_prop_name_written.contains(&prop) && !is_unaliased_local))
            && !cx.immutable_slices.contains(&obj)
            && !analysis.loop_fresh_objs.contains(&obj)
        {
            continue;
        }
        if analysis.has_non_panic && !cx.immutable_slices.contains(&obj) && !is_unaliased_local {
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

#[inline]
fn is_meta_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_))
}

/// Strips trailing `Stmt::Loc`/`Stmt::Comment` annotations before checking whether `stmts`
/// definitely exits the loop so source-map annotations never hide loop-exit guards.
fn stmts_definitely_exit_loop_skip_meta(stmts: &[Stmt], loop_label: Option<&str>) -> bool {
    let end = stmts
        .iter()
        .rposition(|s| !is_meta_stmt(s))
        .map_or(0, |i| i + 1);
    if end == 0 {
        return false;
    }
    let trimmed = &stmts[..end];
    if stmts_definitely_exit_loop(trimmed, loop_label) {
        return true;
    }
    let non_meta_count = trimmed.iter().filter(|s| !is_meta_stmt(s)).count();
    if non_meta_count == 1 {
        if let Some(Stmt::Block(b)) = trimmed.last() {
            return stmts_definitely_exit_loop_skip_meta(b, loop_label);
        }
    }
    false
}

enum Iter0Target {
    /// Non-meta fast path matching [`extract_iter0_guard_and_bases`] / [`extract_iter0_then_body_mut`].
    LegacyThenBody,
    /// `while (cond) { body... }` — rewrite across entire `lp.body`.
    WholeBody,
    /// `for (;;) { ... if (cond) { then_b } else { exit_b } }` — rewrite inside `then_b` of `lp.body[if_idx]`.
    ThenOfIf(usize),
    /// `for (;;) { ... if (exit_cond) { exit_b } tail... }` — rewrite across `lp.body[tail_start..]`.
    TailFrom(usize),
}

fn collect_iter0_bases_skip_meta(stmts: &[Stmt]) -> HashSet<String> {
    let mut bases = HashSet::new();
    for s in stmts {
        match s {
            Stmt::Loc(_) | Stmt::Comment(_) => {}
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
    bases
}

fn leading_assign_rhs_non_throwing(init_rhs: &Expr, loop_non_null: &HashSet<String>) -> bool {
    match init_rhs {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => true,
        _ => static_prop_access(init_rhs).is_some_and(
            |(base, _)| matches!(base, Expr::Ident(obj) if loop_non_null.contains(obj)),
        ),
    }
}

/// Meta-statement-tolerant iteration-0 guard and base extractor covering both standard `while` /
/// `for (;;)` loop-exit headers and 2-statement leading-assign headers:
/// - `iv = init_rhs; if (exit_cond(iv)) break; rest...`
/// - `iv = init_rhs; if (stay_cond(iv)) { then_b } else { exit_b }`
///
/// Works with arbitrary `Stmt::Loc` / `Stmt::Comment` annotations interleaved.
fn extract_iter0_guard_and_bases_with_meta(
    stmt: &Stmt,
    loop_non_null: &HashSet<String>,
) -> Option<(Expr, HashSet<String>, Iter0Target)> {
    let lp = stmt.as_loop()?;
    if let Some(c) = lp.cond {
        if expr_has_side_effect(c) {
            return None;
        }
        let bases = collect_iter0_bases_skip_meta(lp.body);
        return (!bases.is_empty()).then_some((c.clone(), bases, Iter0Target::WholeBody));
    }

    let mut non_meta = lp
        .body
        .iter()
        .enumerate()
        .filter(|(_, s)| !is_meta_stmt(s))
        .map(|(idx, _)| idx);
    let nm0 = non_meta.next()?;
    let nm1 = non_meta.next();
    let has_nm2 = non_meta.next().is_some();

    match (&lp.body[nm0], nm1) {
        (Stmt::If(c, then_b, Some(else_b)), None)
            if !expr_has_side_effect(c)
                && stmts_definitely_exit_loop_skip_meta(else_b, lp.label) =>
        {
            let bases = collect_iter0_bases_skip_meta(then_b);
            (!bases.is_empty()).then_some((c.clone(), bases, Iter0Target::ThenOfIf(nm0)))
        }
        (Stmt::If(c, exit_b, None), Some(_))
            if !expr_has_side_effect(c)
                && stmts_definitely_exit_loop_skip_meta(exit_b, lp.label) =>
        {
            let bases = collect_iter0_bases_skip_meta(&lp.body[nm0 + 1..]);
            (!bases.is_empty()).then_some((
                negate_bool_expr(c),
                bases,
                Iter0Target::TailFrom(nm0 + 1),
            ))
        }
        (Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(iv), init_rhs)), Some(if_idx)) => {
            if !has_nm2 {
                if let Stmt::If(Expr::Ident(fu), then_b, Some(else_b)) = &lp.body[if_idx] {
                    if iv == fu
                        && !expr_has_side_effect(init_rhs)
                        && !expr_reads_ident(init_rhs, iv)
                        && stmts_definitely_exit_loop_skip_meta(else_b, lp.label)
                    {
                        let bases = collect_iter0_bases_skip_meta(then_b);
                        if !bases.is_empty() {
                            return Some((
                                init_rhs.as_ref().clone(),
                                bases,
                                Iter0Target::ThenOfIf(if_idx),
                            ));
                        }
                    }
                }
            }
            if expr_has_side_effect(init_rhs)
                || expr_reads_ident(init_rhs, iv)
                || !leading_assign_rhs_non_throwing(init_rhs, loop_non_null)
            {
                return None;
            }
            match &lp.body[if_idx] {
                Stmt::If(exit_cond, exit_b, None)
                    if has_nm2
                        && !expr_has_side_effect(exit_cond)
                        && stmts_definitely_exit_loop_skip_meta(exit_b, lp.label)
                        && count_ident_reads_expr(exit_cond, iv) <= 1 =>
                {
                    let mut guard_stmt = Stmt::ExprStmt(negate_bool_expr(exit_cond));
                    subst_ident_stmts(std::slice::from_mut(&mut guard_stmt), iv, init_rhs);
                    let Stmt::ExprStmt(guard_cond) = guard_stmt else {
                        unreachable!();
                    };
                    let bases = collect_iter0_bases_skip_meta(&lp.body[if_idx + 1..]);
                    (!bases.is_empty()).then_some((
                        guard_cond,
                        bases,
                        Iter0Target::TailFrom(if_idx + 1),
                    ))
                }
                Stmt::If(stay_cond, then_b, Some(else_b))
                    if !has_nm2
                        && !expr_has_side_effect(stay_cond)
                        && stmts_definitely_exit_loop_skip_meta(else_b, lp.label)
                        && count_ident_reads_expr(stay_cond, iv) <= 1 =>
                {
                    let mut guard_stmt = Stmt::ExprStmt(stay_cond.clone());
                    subst_ident_stmts(std::slice::from_mut(&mut guard_stmt), iv, init_rhs);
                    let Stmt::ExprStmt(guard_cond) = guard_stmt else {
                        unreachable!();
                    };
                    let bases = collect_iter0_bases_skip_meta(then_b);
                    (!bases.is_empty()).then_some((
                        guard_cond,
                        bases,
                        Iter0Target::ThenOfIf(if_idx),
                    ))
                }
                _ => None,
            }
        }
        _ => None,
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

    let has_meta = loop_stmt
        .as_loop()
        .is_some_and(|lp| lp.body.iter().any(is_meta_stmt));
    let iter0_guard = if !analysis.has_non_panic {
        if !has_meta {
            if let Some((guard, bases)) = extract_iter0_guard_and_bases(loop_stmt) {
                Some((guard, bases, Iter0Target::LegacyThenBody))
            } else {
                extract_iter0_guard_and_bases_with_meta(loop_stmt, &analysis.loop_non_null)
            }
        } else {
            extract_iter0_guard_and_bases_with_meta(loop_stmt, &analysis.loop_non_null)
        }
    } else {
        None
    };

    let (uncond_cands, guarded_cands) = find_hoistable_props(
        analysis,
        prop_reads,
        iter0_guard.as_ref().map(|(_, bases, _)| bases),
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
        if let Some((guard_cond, _, target)) = iter0_guard {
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
            let target_tail = match target {
                Iter0Target::LegacyThenBody => extract_iter0_then_body_mut(loop_stmt),
                Iter0Target::WholeBody => loop_stmt.as_loop_mut().map(|lp| lp.body.as_mut_slice()),
                Iter0Target::ThenOfIf(if_idx) => {
                    loop_stmt
                        .as_loop_mut()
                        .and_then(|lp| match lp.body.get_mut(if_idx) {
                            Some(Stmt::If(_, then_b, _)) => Some(then_b.as_mut_slice()),
                            _ => None,
                        })
                }
                Iter0Target::TailFrom(tail_start) => loop_stmt
                    .as_loop_mut()
                    .and_then(|lp| lp.body.get_mut(tail_start..)),
            };
            if let Some(then_body) = target_tail {
                for s in then_body.iter_mut() {
                    replace_hoisted_props_stmt(s, &g_subst);
                }
                pre_hoisted_stmts.push(Stmt::If(guard_cond, g_stmts, None));
            }
        }
    }
    hoisted_ro_pairs
}

/// Minimum unconditional `buf[off + idx]` reads inside a call-free leaf loop before allocating
/// a zero-offset `.subarray(off)` / `.slice(off)` view pays off over direct `buf[off + idx]`.
const MIN_LEAF_UNCOND_ZERO_OFF_READS: usize = 4;

/// Minimum `buf[off + idx]` reads inside a call-free nested inner loop before hoisting a single
/// zero-offset view outside the enclosing loop pays off.
const MIN_INNER_LOOP_ZERO_OFF_READS: usize = 2;

/// For proven read-only loop-invariant `(buf, off)` slice pairs, hoists a zero-offset base view
/// `hz = off === 0 ? buf : ArrayBuffer.isView(buf) ? buf.subarray(off) : buf.slice(off)` before
/// `loop_stmt` and rewrites `buf[off + idx]` reads to `hz[idx]` ONLY when the view allocation is
/// amortized over either:
/// - `>= 2` offset-added reads inside a call-free nested inner loop, OR
/// - `>= 4` unconditional offset-added reads inside a call-free leaf loop.
///
/// Short/branch-guarded leaf loops and call-bearing loops stay on direct `buf[off + idx]`,
/// avoiding per-call `Uint8Array.subarray(off)` view allocations on short sub-slices.
fn hoist_zero_offset_slice_bases(
    loop_stmt: &mut Stmt,
    assigned_in_loop: &HashSet<String>,
    has_nested_loop: bool,
    has_calls: bool,
    pairs: &[(String, String)],
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    if pairs.is_empty() || cx.local_names.contains("ArrayBuffer") {
        return;
    }
    // A leaf loop that makes calls cannot amortize a `.subarray(off)` / `.slice(off)` allocation.
    if !has_nested_loop && has_calls {
        return;
    }

    struct ZeroOffScan<'a> {
        buf: &'a str,
        off: &'a str,
        unconditional_reads: usize,
        inner_call_free_reads: usize,
        has_write: bool,
        branch_depth: usize,
        nested_depth: usize,
        in_call_free_inner_loop: bool,
    }
    impl ZeroOffScan<'_> {
        fn scan_loop_body(&mut self, lp_cond: Option<&Expr>, lp_body: &[Stmt]) {
            if let Some(c) = lp_cond {
                self.visit_expr(c);
            }
            for s in lp_body {
                self.visit_stmt(s);
            }
        }
    }
    impl Visit for ZeroOffScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::If(c, then_b, else_b) => {
                    self.visit_expr(c);
                    self.branch_depth += 1;
                    self.visit_stmts(then_b);
                    if let Some(eb) = else_b {
                        self.visit_stmts(eb);
                    }
                    self.branch_depth -= 1;
                }
                Stmt::Switch(disc, cases) => {
                    self.visit_expr(disc);
                    self.branch_depth += 1;
                    for case in cases {
                        for t in case.tests() {
                            self.visit_expr(t);
                        }
                        self.visit_stmts(case.body());
                    }
                    self.branch_depth -= 1;
                }
                Stmt::While(c, body) => {
                    let prev_cf = self.in_call_free_inner_loop;
                    let this_cf = !expr_has_non_panic_call(c) && !stmts_have_non_panic_call(body);
                    self.nested_depth += 1;
                    self.in_call_free_inner_loop = if self.nested_depth == 1 {
                        this_cf
                    } else {
                        prev_cf && this_cf
                    };
                    self.visit_expr(c);
                    self.visit_stmts(body);
                    self.nested_depth -= 1;
                    self.in_call_free_inner_loop = prev_cf;
                }
                Stmt::LoopForever(body) => {
                    let prev_cf = self.in_call_free_inner_loop;
                    let this_cf = !stmts_have_non_panic_call(body);
                    self.nested_depth += 1;
                    self.in_call_free_inner_loop = if self.nested_depth == 1 {
                        this_cf
                    } else {
                        prev_cf && this_cf
                    };
                    self.visit_stmts(body);
                    self.nested_depth -= 1;
                    self.in_call_free_inner_loop = prev_cf;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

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
            match expr {
                Expr::Arrow(..) => return,
                Expr::Cond(c, t, e) => {
                    self.visit_expr(c);
                    self.branch_depth += 1;
                    self.visit_expr(t);
                    self.visit_expr(e);
                    self.branch_depth -= 1;
                    return;
                }
                Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
                    self.visit_expr(l);
                    self.branch_depth += 1;
                    self.visit_expr(r);
                    self.branch_depth -= 1;
                    return;
                }
                Expr::Index(obj, key) => {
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
                            if self.nested_depth > 0 {
                                if self.in_call_free_inner_loop {
                                    self.inner_call_free_reads += 1;
                                }
                            } else if self.branch_depth == 0 {
                                self.unconditional_reads += 1;
                            }
                        }
                    }
                }
                _ => {}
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
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }

        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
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
            unconditional_reads: 0,
            inner_call_free_reads: 0,
            has_write: false,
            branch_depth: 0,
            nested_depth: 0,
            in_call_free_inner_loop: false,
        };
        if let Some(lp) = loop_stmt.as_loop() {
            scan.scan_loop_body(lp.cond, lp.body);
        } else {
            scan.visit_stmt(loop_stmt);
        }
        if scan.has_write {
            continue;
        }
        let profitable = scan.inner_call_free_reads >= MIN_INNER_LOOP_ZERO_OFF_READS
            || (!has_nested_loop
                && !has_calls
                && scan.unconditional_reads >= MIN_LEAF_UNCOND_ZERO_OFF_READS);
        if !profitable {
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

/// Hoists loop-invariant `__rt.resolve_fn_addr(e)` reverse function-pointer lookups out of loops
/// (even loops containing mutating calls, such as `while (b > o) { ... __rt.resolve_fn_addr(e)(o); }`).
///
/// Sound unconditionally because `__rt.resolve_fn_addr(x)` never throws and has no observable side
/// effects for any JS value `x`, and an invariant `fn` pointer value `e` resolves to the exact
/// same JS function on every iteration.
fn hoist_loop_resolve_fn_addrs(
    loop_stmt: &mut Stmt,
    invariant_idents: &[String],
    cx: &mut HoistPropsCx<'_>,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) {
    struct RewriteResolveFnAddr<'a> {
        replacements: &'a HashMap<String, String>,
        rewritten: bool,
    }

    impl VisitMut for RewriteResolveFnAddr<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }

        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if rt_shim_member(callee) == Some(ShimHelper::ResolveFnAddr) {
                    if let [ArgOrElem::Value(Expr::Ident(id))] = args.as_slice() {
                        if let Some(tmp) = self.replacements.get(id) {
                            *expr = Expr::Ident(tmp.clone());
                            self.rewritten = true;
                            return;
                        }
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }

    let mut replacements: HashMap<String, String> = HashMap::new();
    let mut staged: Vec<(String, String)> = Vec::new();
    for id in invariant_idents {
        let tmp = alloc_fresh_local(cx.local_names, cx.extra_decls, "$fn_");
        replacements.insert(id.clone(), tmp.clone());
        staged.push((id.clone(), tmp));
    }
    let mut rewriter = RewriteResolveFnAddr {
        replacements: &replacements,
        rewritten: false,
    };
    rewriter.visit_stmt_mut(loop_stmt);
    if rewriter.rewritten {
        for (id, tmp) in staged {
            let init_rhs = jsast::call(
                jsast::member(jsast::id("__rt"), ShimHelper::ResolveFnAddr.name()),
                vec![Expr::Ident(id)],
            );
            pre_hoisted_stmts.push(jsast::assign_stmt(AssignTarget::ident(&tmp), init_rhs));
        }
        cx.changed = true;
    }
}

fn hoist_nested_loop_props(
    stmts: &mut [Stmt],
    i: usize,
    mut initial_scan: ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
    state: &LicmState,
    pre_hoisted_stmts: &mut Vec<Stmt>,
) -> (ScannedLoop, bool) {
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
            pre_hoisted_stmts,
        );
        pre_mutated |= field_mut;
        for nn in &initial_scan.analysis.loop_non_null {
            if !prev_nn.contains(nn) {
                extra_inner_non_null.insert(nn.clone());
            }
        }
        if initial_scan.flags.has_window_op() {
            let before_len = pre_hoisted_stmts.len();
            hoist_loop_window_ops(&mut stmts[i], &initial_scan.analysis, cx, pre_hoisted_stmts);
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
            pre_hoisted_stmts,
        );
        if !outer_ro_pairs.is_empty() {
            hoist_zero_offset_slice_bases(
                &mut stmts[i],
                &initial_scan.analysis.assigned_in_loop,
                true,
                initial_scan.analysis.has_non_panic || initial_scan.analysis.has_mutating_call,
                &outer_ro_pairs,
                cx,
                pre_hoisted_stmts,
            );
        }
        if pre_hoisted_stmts.len() != before_len {
            pre_mutated = true;
        }
    }

    // Recurse into nested loops to hoist inner-only invariants.
    let refreshed_for_inner =
        pre_mutated.then(|| scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state));
    let mut inner_changed = false;
    if let Some(lp) = stmts[i].as_loop_mut() {
        let mut inner_st = state.clone();
        inner_st.non_null.extend(extra_inner_non_null);
        inner_st.fresh_unaliased_objs = initial_scan.analysis.loop_fresh_objs.clone();
        inner_st.fresh_unaliased_bufs = initial_scan.analysis.loop_fresh_bufs.clone();
        if let Some(refreshed) = refreshed_for_inner {
            inner_st.invalidate_effects(
                refreshed.analysis.assigned_in_loop,
                refreshed.analysis.any_prop_name_written,
                refreshed.analysis.has_mutating_call,
            );
        } else {
            inner_st.invalidate_effects(
                initial_scan.analysis.assigned_in_loop.iter().cloned(),
                initial_scan.analysis.any_prop_name_written.iter().cloned(),
                initial_scan.analysis.has_mutating_call,
            );
        }
        let prev_changed = cx.changed;
        cx.changed = false;
        hoist_props_in_block(lp.body, cx, &mut inner_st);
        inner_changed = cx.changed;
        cx.changed |= prev_changed;
    }

    if !pre_mutated && !inner_changed {
        (initial_scan, true)
    } else {
        (
            scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state),
            false,
        )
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

    // Hoist loop-invariant `__rt.resolve_fn_addr(e)` BEFORE the nested-loop recursion and leaf
    // mutating-call fast path so indirect calls like `while (...) { __rt.resolve_fn_addr(e)(o); }`
    // resolve the function address ONCE outside the outermost invariant loop.
    if !initial_scan.invariant_resolve_fn_addrs.is_empty() {
        let inv_fn_addrs = std::mem::take(&mut initial_scan.invariant_resolve_fn_addrs);
        hoist_loop_resolve_fn_addrs(&mut stmts[i], &inv_fn_addrs, cx, &mut pre_hoisted_stmts);
    }

    // Hoist zero-offset read-only flat slice bases ONCE outside the outermost invariant loop
    // before recursing into nested loops (so `N[O + idx]` inside inner loops also uses `$hz_0[idx]`).
    if !cx.readonly_flat_pairs.is_empty() {
        let flat_pairs = cx.readonly_flat_pairs.to_vec();
        hoist_zero_offset_slice_bases(
            &mut stmts[i],
            &initial_scan.analysis.assigned_in_loop,
            initial_scan.flags.has_nested_loop(),
            initial_scan.analysis.has_non_panic || initial_scan.analysis.has_mutating_call,
            &flat_pairs,
            cx,
            &mut pre_hoisted_stmts,
        );
    }

    let (mut scanned, already_checked_outer_nested) = if initial_scan.flags.has_nested_loop() {
        hoist_nested_loop_props(stmts, i, initial_scan, cx, state, &mut pre_hoisted_stmts)
    } else {
        // Try guarded loop specialization (`tail_place_dynamic_untracked` + vtable PIC or
        // `Map.prototype.get` / `Set.prototype.has` loops) before bailing out on mutating calls.
        if !cx.fallback.in_guarded()
            && initial_scan.analysis.has_mutating_call
            && super::guarded::try_hoist_guarded_loop(stmts, i, &initial_scan, cx, state)
        {
            state.invalidate_effects(
                initial_scan.analysis.assigned_in_loop,
                initial_scan.analysis.any_prop_name_written,
                initial_scan.flags.has_mutating_call_all(),
            );
            prune_escaped_fresh_stmts(
                std::slice::from_ref(&stmts[i]),
                &mut state.fresh_unaliased_objs,
                &mut state.fresh_unaliased_bufs,
            );
            if !pre_hoisted_stmts.is_empty() {
                let inserted = pre_hoisted_stmts.len();
                stmts.splice(i..i, pre_hoisted_stmts);
                return inserted;
            }
            return 0;
        }

        // Leaf loop fast path: if the loop has a mutating call and no slice-property reads, no
        // hoisting pass can fire.
        if initial_scan.analysis.has_mutating_call && initial_scan.slice_prop_reads.is_empty() {
            state.invalidate_effects(
                initial_scan.analysis.assigned_in_loop,
                initial_scan.analysis.any_prop_name_written,
                initial_scan.flags.has_mutating_call_all(),
            );
            prune_escaped_fresh_stmts(
                std::slice::from_ref(&stmts[i]),
                &mut state.fresh_unaliased_objs,
                &mut state.fresh_unaliased_bufs,
            );
            if !pre_hoisted_stmts.is_empty() {
                let inserted = pre_hoisted_stmts.len();
                stmts.splice(i..i, pre_hoisted_stmts);
                return inserted;
            }
            return 0;
        }
        (initial_scan, false)
    };

    let (ran_alias_prop, ran_window_hoist) = if already_checked_outer_nested {
        (false, false)
    } else {
        let (field_mutated, ran_alias_prop) = hoist_loop_field_props(
            &mut stmts[i],
            &mut scanned,
            cx,
            state,
            &mut pre_hoisted_stmts,
        );
        let prescanned_slices =
            (!field_mutated).then(|| std::mem::take(&mut scanned.slice_prop_reads));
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
                scanned.flags.has_nested_loop(),
                scanned.analysis.has_non_panic || scanned.analysis.has_mutating_call,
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
        if !scanned.analysis.has_mutating_call {
            super::guarded::hoist_unconditional_const_index_and_arith(
                &mut stmts[i],
                &scanned,
                cx,
                &mut pre_hoisted_stmts,
            );
        }
        (ran_alias_prop, ran_window_hoist)
    };
    let specialized_soa = !scanned.analysis.has_mutating_call
        && try_hoist_disjoint_soa_columns(stmts, i, &scanned, cx);

    let spliced = pre_hoisted_stmts.len();
    if spliced > 0 {
        cx.changed = true;
        stmts.splice(i..i, pre_hoisted_stmts);
    }

    let post_has_mutating_call = if !specialized_soa && (ran_alias_prop || ran_window_hoist) {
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
    prune_escaped_fresh_stmts(
        std::slice::from_ref(&stmts[i + spliced]),
        &mut state.fresh_unaliased_objs,
        &mut state.fresh_unaliased_bufs,
    );
    spliced
}

// =================================================================================================
// Disjoint SoA Column Hoisting (guarded byte-range / identity disjointness)
// =================================================================================================

/// Maximum loop statement count eligible for guarded disjoint SoA column specialization.
const MAX_SOA_HOIST_LOOP_STMTS: usize = 200;

/// Maximum pairwise `(read_col, write_array)` disjointness checks emitted in a single guard.
const MAX_SOA_DISJOINT_PAIRS: usize = 24;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum SoaBaseKey {
    Ident(String),
    Member(String, String),
}

impl SoaBaseKey {
    fn root_ident(&self) -> &str {
        match self {
            Self::Ident(id) | Self::Member(id, _) => id.as_str(),
        }
    }

    fn prop(&self) -> Option<&str> {
        match self {
            Self::Ident(_) => None,
            Self::Member(_, p) => Some(p.as_str()),
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum SoaIdxKey {
    Ident(String),
    Member(String, String),
}

impl SoaIdxKey {
    fn root_ident(&self) -> &str {
        match self {
            Self::Ident(id) | Self::Member(id, _) => id.as_str(),
        }
    }

    fn prop(&self) -> Option<&str> {
        match self {
            Self::Ident(_) => None,
            Self::Member(_, p) => Some(p.as_str()),
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct SoaColKey {
    base: SoaBaseKey,
    col: String,
}

fn match_soa_base(expr: &Expr) -> Option<SoaBaseKey> {
    if let Expr::Ident(id) = expr {
        if !matches!(
            id.as_str(),
            "__rt" | "Math" | "BigInt" | "Object" | "Array" | "ArrayBuffer" | "String" | "Number"
        ) {
            return Some(SoaBaseKey::Ident(id.clone()));
        }
        return None;
    }
    let (Expr::Ident(id), prop) = static_prop_access(expr)? else {
        return None;
    };
    if matches!(prop, "buf" | mires_jsast::ptr::BUF) {
        Some(SoaBaseKey::Member(id.clone(), prop.to_owned()))
    } else {
        None
    }
}

fn match_soa_col(expr: &Expr) -> Option<SoaColKey> {
    let (base_expr, col) = static_prop_access(expr)?;
    if !is_hoistable_field_prop(col) {
        return None;
    }
    Some(SoaColKey {
        base: match_soa_base(base_expr)?,
        col: col.to_owned(),
    })
}

fn match_soa_idx(expr: &Expr) -> Option<SoaIdxKey> {
    if let Expr::Ident(id) = expr {
        return Some(SoaIdxKey::Ident(id.clone()));
    }
    let (Expr::Ident(id), prop) = static_prop_access(expr)? else {
        return None;
    };
    if matches!(prop, "off" | mires_jsast::ptr::OFF) {
        Some(SoaIdxKey::Member(id.clone(), prop.to_owned()))
    } else {
        None
    }
}

struct SoaColumnScan<'a> {
    assigned_in_loop: &'a HashSet<String>,
    call_mutated_objs: &'a HashSet<String>,
    loop_fresh_objs: &'a HashSet<String>,
    loop_fresh_bufs: &'a HashSet<String>,
    stmt_count: usize,
    aborted: bool,
    named_prop_writes: BTreeSet<String>,
    written_cols: BTreeSet<SoaColKey>,
    extra_write_arrs: BTreeSet<String>,
    col_refs: BTreeMap<SoaColKey, usize>,
    elem_reads: BTreeMap<(SoaColKey, SoaIdxKey), usize>,
}

impl SoaColumnScan<'_> {
    fn is_invariant_ident(&self, id: &str) -> bool {
        !self.assigned_in_loop.contains(id) && !self.call_mutated_objs.contains(id)
    }

    fn scan_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if self.aborted {
                return;
            }
            self.scan_stmt(s);
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt) {
        self.stmt_count += 1;
        if self.stmt_count > MAX_SOA_HOIST_LOOP_STMTS {
            self.aborted = true;
            return;
        }
        match stmt {
            Stmt::TryCatch { .. } | Stmt::FunctionDecl { .. } => {
                self.aborted = true;
            }
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Throw(e) => self.scan_expr(e),
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => self.scan_expr(e),
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        self.scan_expr(e);
                    }
                }
            }
            Stmt::If(c, a, b) => {
                self.scan_expr(c);
                self.scan_stmts(a);
                if let Some(eb) = b {
                    self.scan_stmts(eb);
                }
            }
            Stmt::Switch(d, cases) => {
                self.scan_expr(d);
                for c in cases {
                    for t in c.tests() {
                        self.scan_expr(t);
                    }
                    self.scan_stmts(c.body());
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) => self.scan_stmts(b),
            Stmt::While(c, b) => {
                self.scan_expr(c);
                self.scan_stmts(b);
            }
            Stmt::Labeled(_, inner) => self.scan_stmt(inner),
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
        }
    }

    fn scan_expr(&mut self, expr: &Expr) {
        if self.aborted {
            return;
        }
        match expr {
            Expr::Arrow(..) | Expr::Raw(_) | Expr::New(..) => {
                self.aborted = true;
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, prop } => {
                        let is_fresh = matches!(
                            object.as_ref(),
                            Expr::Ident(id) if self.loop_fresh_objs.contains(id)
                        );
                        if !is_fresh {
                            self.named_prop_writes.insert(prop.as_str().to_owned());
                        }
                        self.scan_expr(object);
                    }
                    AssignTarget::Index(obj, key) => {
                        if let Expr::Str(prop) = key.as_ref() {
                            let is_fresh = matches!(
                                obj.as_ref(),
                                Expr::Ident(id) if self.loop_fresh_objs.contains(id)
                            );
                            if !is_fresh {
                                self.named_prop_writes.insert(prop.clone());
                            }
                            self.scan_expr(obj);
                        } else {
                            let is_fresh_buf = matches!(
                                static_prop_access(obj),
                                Some((Expr::Ident(v), "buf")) if self.loop_fresh_bufs.contains(v)
                            );
                            if !is_fresh_buf {
                                if let Some(col_key) = match_soa_col(obj) {
                                    if self.is_invariant_ident(col_key.base.root_ident()) {
                                        *self.col_refs.entry(col_key.clone()).or_default() += 1;
                                        self.written_cols.insert(col_key);
                                    } else {
                                        self.aborted = true;
                                        return;
                                    }
                                } else if let Expr::Ident(arr) = obj.as_ref() {
                                    if self.is_invariant_ident(arr) {
                                        self.extra_write_arrs.insert(arr.clone());
                                    } else {
                                        self.aborted = true;
                                        return;
                                    }
                                } else {
                                    self.aborted = true;
                                    return;
                                }
                            }
                            // Only scan `key` (avoid double-counting `obj` as a read when it's an
                            // SoA col target; `col_refs` was already incremented above).
                            if match_soa_col(obj).is_none() {
                                self.scan_expr(obj);
                            }
                            self.scan_expr(key);
                        }
                    }
                }
                self.scan_expr(rhs);
            }
            Expr::Index(obj, key) => {
                if let (Some(col_key), Some(idx_key)) = (match_soa_col(obj), match_soa_idx(key)) {
                    if self.is_invariant_ident(col_key.base.root_ident()) {
                        *self.col_refs.entry(col_key.clone()).or_default() += 1;
                        if self.is_invariant_ident(idx_key.root_ident()) {
                            *self.elem_reads.entry((col_key, idx_key)).or_default() += 1;
                        }
                        return;
                    }
                }
                if let Some(col_key) = match_soa_col(obj) {
                    if self.is_invariant_ident(col_key.base.root_ident()) {
                        *self.col_refs.entry(col_key).or_default() += 1;
                        self.scan_expr(key);
                        return;
                    }
                }
                self.scan_expr(obj);
                self.scan_expr(key);
            }
            Expr::Member(obj, _) => {
                self.scan_expr(obj);
            }
            Expr::Call(callee, args) => {
                if rt_shim_member(callee).is_some_and(is_nv_buf_realloc_helper) {
                    self.aborted = true;
                    return;
                }
                self.scan_expr(callee);
                for a in args {
                    self.scan_expr(a.expr());
                }
            }
            Expr::Unary(_, inner) => self.scan_expr(inner),
            Expr::Binary(_, l, r) => {
                self.scan_expr(l);
                self.scan_expr(r);
            }
            Expr::Cond(c, t, e) => {
                self.scan_expr(c);
                self.scan_expr(t);
                self.scan_expr(e);
            }
            Expr::Array(elems) => {
                for e in elems {
                    self.scan_expr(e.expr());
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.scan_expr(v);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.scan_expr(item);
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Ident(_) => {}
        }
    }
}

fn is_non_null_obj_check(expr: Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, expr),
            jsast::string("object"),
        ),
    )
}

fn is_typed_array_or_array_check(expr: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![expr.clone()]),
        jsast::method_call(jsast::id("Array"), "isArray", vec![expr]),
    )
}

/// Emits a 100%-sound runtime disjointness guard between two arrays/TypedArrays `r` and `w`
/// (handling separate `ArrayBuffer`s, Mires single-`ArrayBuffer` packed SoA columns via exact
/// `[byteOffset, byteOffset + byteLength)` non-overlap, and plain JS `Array`s).
fn arrays_disjoint_guard(r: &str, w: &str) -> Expr {
    let re = jsast::id(r);
    let we = jsast::id(w);
    let r_end = jsast::binary(
        BinOp::Add,
        jsast::member(re.clone(), "byteOffset"),
        jsast::member(re.clone(), "byteLength"),
    );
    let w_end = jsast::binary(
        BinOp::Add,
        jsast::member(we.clone(), "byteOffset"),
        jsast::member(we.clone(), "byteLength"),
    );
    let byte_disjoint = jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(re.clone(), "buffer"),
            jsast::member(we.clone(), "buffer"),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Le, r_end, jsast::member(we.clone(), "byteOffset")),
            jsast::binary(BinOp::Le, w_end, jsast::member(re.clone(), "byteOffset")),
        ),
    );
    let view_disjoint = jsast::binary(
        BinOp::Or,
        jsast::unary(
            UnOp::Not,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![re.clone()]),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::unary(
                UnOp::Not,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![we.clone()]),
            ),
            byte_disjoint,
        ),
    );
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, re, we),
        view_disjoint,
    )
}

struct SoaColumnRewriter<'a> {
    elem_subst: &'a BTreeMap<(SoaColKey, SoaIdxKey), String>,
    col_subst: &'a BTreeMap<SoaColKey, String>,
    base_subst: &'a BTreeMap<SoaBaseKey, String>,
    idx_subst: &'a BTreeMap<SoaIdxKey, String>,
}

impl VisitMut for SoaColumnRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object, .. } => self.visit_expr_mut(object),
            AssignTarget::Index(obj, key) => {
                if let Some(col_key) = match_soa_col(obj) {
                    if let Some(tmp) = self.col_subst.get(&col_key) {
                        *obj.as_mut() = Expr::Ident(tmp.clone());
                    } else {
                        self.visit_expr_mut(obj);
                    }
                } else {
                    self.visit_expr_mut(obj);
                }
                self.visit_expr_mut(key);
            }
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) = expr {
            self.visit_assign_target_mut(lhs);
            self.visit_expr_mut(rhs);
            return;
        }
        if let Expr::Index(obj, key) = expr {
            if let (Some(col_key), Some(idx_key)) = (match_soa_col(obj), match_soa_idx(key)) {
                if let Some(hv) = self.elem_subst.get(&(col_key, idx_key)) {
                    *expr = Expr::Ident(hv.clone());
                    return;
                }
            }
        }
        if let Some(col_key) = match_soa_col(expr) {
            if let Some(hc) = self.col_subst.get(&col_key) {
                *expr = Expr::Ident(hc.clone());
                return;
            }
        }
        if let Some(base_key @ SoaBaseKey::Member(..)) = match_soa_base(expr) {
            if let Some(hb) = self.base_subst.get(&base_key) {
                *expr = Expr::Ident(hb.clone());
                return;
            }
        }
        if let Some(idx_key @ SoaIdxKey::Member(..)) = match_soa_idx(expr) {
            if let Some(ho) = self.idx_subst.get(&idx_key) {
                *expr = Expr::Ident(ho.clone());
                return;
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

struct SoaHoistPlan {
    guards: Vec<Expr>,
    base_subst: BTreeMap<SoaBaseKey, String>,
    idx_subst: BTreeMap<SoaIdxKey, String>,
    col_subst: BTreeMap<SoaColKey, String>,
}

fn build_soa_hoist_guards(
    scan: &SoaColumnScan<'_>,
    hoist_cols: &BTreeSet<SoaColKey>,
    readonly_elem_cols: &BTreeSet<SoaColKey>,
    disjoint_elem_reads: &[(SoaColKey, SoaIdxKey)],
    cx: &mut HoistPropsCx<'_>,
) -> SoaHoistPlan {
    let mut member_roots: BTreeSet<String> = BTreeSet::new();
    let mut bases: BTreeSet<SoaBaseKey> = BTreeSet::new();
    for ck in hoist_cols {
        if let SoaBaseKey::Member(root, _) = &ck.base {
            member_roots.insert(root.clone());
        }
        bases.insert(ck.base.clone());
    }
    let mut idxs: BTreeSet<SoaIdxKey> = BTreeSet::new();
    for (_, ik) in disjoint_elem_reads {
        if let SoaIdxKey::Member(root, _) = ik {
            member_roots.insert(root.clone());
        }
        idxs.insert(ik.clone());
    }

    let mut guards: Vec<Expr> = Vec::new();
    let mut guarded_containers: BTreeSet<String> = BTreeSet::new();

    for root in &member_roots {
        guards.push(is_non_null_obj_check(jsast::id(root)));
        guarded_containers.insert(root.clone());
    }

    let mut base_subst: BTreeMap<SoaBaseKey, String> = BTreeMap::new();
    for base in bases {
        match base {
            SoaBaseKey::Ident(b) => {
                guards.push(is_non_null_obj_check(jsast::id(&b)));
                guarded_containers.insert(b.clone());
                base_subst.insert(SoaBaseKey::Ident(b.clone()), b);
            }
            SoaBaseKey::Member(root, prop) => {
                let hb = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hb_");
                let assign = jsast::assign(
                    AssignTarget::ident(&hb),
                    jsast::member(jsast::id(&root), prop.clone()),
                );
                guards.push(jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, assign, jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, jsast::id(&hb)),
                        jsast::string("object"),
                    ),
                ));
                guarded_containers.insert(hb.clone());
                base_subst.insert(SoaBaseKey::Member(root, prop), hb);
            }
        }
    }

    let mut idx_subst: BTreeMap<SoaIdxKey, String> = BTreeMap::new();
    for ik in idxs {
        match ik {
            SoaIdxKey::Ident(o) => {
                guards.push(jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::UShr, jsast::id(&o), jsast::num(0.0)),
                    jsast::id(&o),
                ));
                idx_subst.insert(SoaIdxKey::Ident(o.clone()), o);
            }
            SoaIdxKey::Member(root, prop) => {
                let ho = alloc_fresh_local(cx.local_names, cx.extra_decls, "$ho_");
                let assign = jsast::assign(
                    AssignTarget::ident(&ho),
                    jsast::member(jsast::id(&root), prop.clone()),
                );
                guards.push(jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::UShr, assign, jsast::num(0.0)),
                    jsast::id(&ho),
                ));
                idx_subst.insert(SoaIdxKey::Member(root, prop), ho);
            }
        }
    }

    let mut col_subst: BTreeMap<SoaColKey, String> = BTreeMap::new();
    for ck in hoist_cols {
        let base_var = &base_subst[&ck.base];
        let hc = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hc_");
        let assign = jsast::assign(
            AssignTarget::ident(&hc),
            jsast::member(jsast::id(base_var), ck.col.clone()),
        );
        guards.push(jsast::binary(
            BinOp::Or,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![assign]),
            jsast::method_call(jsast::id("Array"), "isArray", vec![jsast::id(&hc)]),
        ));
        col_subst.insert(ck.clone(), hc);
    }

    let mut write_arr_vars: Vec<String> = scan
        .written_cols
        .iter()
        .map(|ck| col_subst[ck].clone())
        .collect();
    for arr in &scan.extra_write_arrs {
        guards.push(is_typed_array_or_array_check(jsast::id(arr)));
        write_arr_vars.push(arr.clone());
    }

    for w in &write_arr_vars {
        for container in &guarded_containers {
            guards.push(jsast::binary(
                BinOp::StrictNe,
                jsast::id(w),
                jsast::id(container),
            ));
        }
    }

    for r_ck in readonly_elem_cols {
        let r_var = &col_subst[r_ck];
        for w_var in &write_arr_vars {
            guards.push(arrays_disjoint_guard(r_var, w_var));
        }
    }

    SoaHoistPlan {
        guards,
        base_subst,
        idx_subst,
        col_subst,
    }
}

/// True iff `cond` contains a runtime `ArrayBuffer.isView(...)` or `Array.isArray(...)` guard
/// characteristic of a generated disjoint-SoA specialization `if`, used to prevent re-specializing
/// the untouched `else` fallback loop on a second `post_opt` pass.
pub(super) fn is_soa_hoist_guard_cond(cond: &Expr) -> bool {
    struct Finder {
        hit: bool,
    }
    impl Visit for Finder {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, _) = expr {
                if let Expr::Member(obj, prop) = callee.as_ref() {
                    if (matches!(obj.as_ref(), Expr::Ident(o) if o == "ArrayBuffer")
                        && prop == "isView")
                        || (matches!(obj.as_ref(), Expr::Ident(o) if o == "Array")
                            && prop == "isArray")
                    {
                        self.hit = true;
                        return;
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut finder = Finder { hit: false };
    finder.visit_expr(cond);
    finder.hit
}

/// True iff `cond` contains a runtime guard emitted by `try_hoist_guarded_loop`
/// (`Map.prototype.get`, `Map.prototype.has`, `Set.prototype.has`, or a `$df_*`/`$dp_*`
/// dynamic-PIC prelude assignment), used to prevent re-specializing the untouched `else`
/// fallback loop on a second `post_opt` pass.
pub(super) fn is_guarded_loop_guard_cond(cond: &Expr) -> bool {
    struct Finder {
        hit: bool,
    }
    impl Visit for Finder {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Member(proto_obj, method)
                    if matches!(method.as_str(), "get" | "has")
                        && matches!(
                            proto_obj.as_ref(),
                            Expr::Member(ctor, p)
                                if p == "prototype"
                                    && matches!(
                                        ctor.as_ref(),
                                        Expr::Ident(c) if c == "Map" || c == "Set"
                                    )
                        ) =>
                {
                    self.hit = true;
                    return;
                }
                Expr::Assign(AssignTarget::Ident(id), _)
                    if id.starts_with("$df_") || id.starts_with("$dp_") =>
                {
                    self.hit = true;
                    return;
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut finder = Finder { hit: false };
    finder.visit_expr(cond);
    finder.hit
}

/// Guarded disjoint SoA column hoisting for mutation-free loops that write to one or more SoA
/// columns (e.g. `d.$b.f3[d.$o] += fx`, `d.$b.f4[d.$o] += fy`) while reading loop-invariant
/// elements from distinct columns (e.g. `d.$b.f1[d.$o]`, `d.$b.f2[d.$o]`).
///
/// Emits a guarded fast path verifying non-null containers, canonical `u32` offsets
/// (`(o >>> 0) === o`), TypedArray/Array column types, container non-aliasing, and exact
/// `ArrayBuffer` byte-range disjointness (supporting Mires single-`ArrayBuffer` SoA packing),
/// keeping the untouched original loop in the `else` branch.
fn try_hoist_disjoint_soa_columns(
    stmts: &mut [Stmt],
    loop_idx: usize,
    scanned: &ScannedLoop,
    cx: &mut HoistPropsCx<'_>,
) -> bool {
    if cx.fallback.in_soa()
        || cx.local_names.contains("ArrayBuffer")
        || cx.local_names.contains("Array")
    {
        return false;
    }
    let Some(lp) = stmts[loop_idx].as_loop() else {
        return false;
    };
    let mut scan = SoaColumnScan {
        assigned_in_loop: &scanned.analysis.assigned_in_loop,
        call_mutated_objs: &scanned.analysis.call_mutated_objs,
        loop_fresh_objs: &scanned.analysis.loop_fresh_objs,
        loop_fresh_bufs: &scanned.analysis.loop_fresh_bufs,
        stmt_count: 0,
        aborted: false,
        named_prop_writes: BTreeSet::new(),
        written_cols: BTreeSet::new(),
        extra_write_arrs: BTreeSet::new(),
        col_refs: BTreeMap::new(),
        elem_reads: BTreeMap::new(),
    };
    if let Some(c) = lp.cond {
        scan.scan_expr(c);
    }
    scan.scan_stmts(lp.body);
    if scan.aborted || scan.written_cols.is_empty() {
        return false;
    }

    let col_prop_clean = |col_key: &SoaColKey| -> bool {
        !scan.named_prop_writes.contains(&col_key.col)
            && col_key
                .base
                .prop()
                .is_none_or(|p| !scan.named_prop_writes.contains(p))
    };
    let idx_clean = |idx_key: &SoaIdxKey| -> bool {
        idx_key
            .prop()
            .is_none_or(|p| !scan.named_prop_writes.contains(p))
    };

    if !scan.written_cols.iter().all(col_prop_clean) {
        return false;
    }

    let disjoint_elem_reads: Vec<(SoaColKey, SoaIdxKey)> = scan
        .elem_reads
        .keys()
        .filter(|(ck, ik)| !scan.written_cols.contains(ck) && col_prop_clean(ck) && idx_clean(ik))
        .cloned()
        .collect();

    let mut hoist_cols: BTreeSet<SoaColKey> = scan.written_cols.clone();
    for (ck, _) in &disjoint_elem_reads {
        hoist_cols.insert(ck.clone());
    }
    for (ck, &cnt) in &scan.col_refs {
        if cnt >= 2 && col_prop_clean(ck) {
            hoist_cols.insert(ck.clone());
        }
    }

    let total_col_uses: usize = hoist_cols
        .iter()
        .map(|ck| scan.col_refs.get(ck).copied().unwrap_or(0))
        .sum();
    if disjoint_elem_reads.is_empty() && (hoist_cols.len() < 2 || total_col_uses < 4) {
        return false;
    }

    let readonly_elem_cols: BTreeSet<SoaColKey> = disjoint_elem_reads
        .iter()
        .map(|(ck, _)| ck.clone())
        .collect();
    let total_write_arrs = scan.written_cols.len() + scan.extra_write_arrs.len();
    if readonly_elem_cols.len() * total_write_arrs > MAX_SOA_DISJOINT_PAIRS {
        return false;
    }

    let plan = build_soa_hoist_guards(
        &scan,
        &hoist_cols,
        &readonly_elem_cols,
        &disjoint_elem_reads,
        cx,
    );

    let mut then_body: Vec<Stmt> = Vec::with_capacity(disjoint_elem_reads.len() + 1);
    let mut elem_subst: BTreeMap<(SoaColKey, SoaIdxKey), String> = BTreeMap::new();
    for (ck, ik) in disjoint_elem_reads {
        let hv = alloc_fresh_local(cx.local_names, cx.extra_decls, "$hv_");
        let col_var = &plan.col_subst[&ck];
        let idx_var = &plan.idx_subst[&ik];
        then_body.push(jsast::assign_stmt(
            AssignTarget::ident(&hv),
            jsast::index(jsast::id(col_var), jsast::id(idx_var)),
        ));
        elem_subst.insert((ck, ik), hv);
    }

    let orig_loop = stmts[loop_idx].clone();
    let mut fast_loop = orig_loop.clone();
    SoaColumnRewriter {
        elem_subst: &elem_subst,
        col_subst: &plan.col_subst,
        base_subst: &plan.base_subst,
        idx_subst: &plan.idx_subst,
    }
    .visit_stmt_mut(&mut fast_loop);
    then_body.push(fast_loop);

    let mut guard_iter = plan.guards.into_iter();
    let Some(first_guard) = guard_iter.next() else {
        return false;
    };
    let guard_cond = guard_iter.fold(first_guard, |acc, g| jsast::binary(BinOp::And, acc, g));
    stmts[loop_idx] = Stmt::If(guard_cond, then_body, Some(vec![orig_loop]));
    cx.changed = true;
    true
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
            | ShimHelper::NvWithCapArr
            | ShimHelper::NvZeroedU8
            | ShimHelper::NvZeroedI8
            | ShimHelper::NvZeroedU16
            | ShimHelper::NvZeroedI16
            | ShimHelper::NvZeroedU32
            | ShimHelper::NvZeroedI32
            | ShimHelper::NvZeroedF32
            | ShimHelper::NvZeroedF64
            | ShimHelper::NvZeroedArr
            | ShimHelper::NvZeroedArrP
            | ShimHelper::NvZeroedArrFn
            | ShimHelper::NvZeroedArrFnP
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
        if let Expr::Index(obj, key) = expr {
            if matches!(key.as_ref(), Expr::Num(_)) {
                if let Expr::Ident(id) = obj.as_ref() {
                    self.bases.insert(id.clone());
                }
                self.visit_expr(obj);
                return;
            }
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

// =================================================================================================
// Loop struct-field scalar counter promotion (`a.pos = a.pos + 1 | 0` -> `$lp_0`)
// =================================================================================================

fn is_safe_scalar_counter_prop(prop: &str) -> bool {
    if prop.is_empty()
        || matches!(
            prop,
            "length"
                | "byteLength"
                | "byteOffset"
                | "size"
                | "NaN"
                | "Infinity"
                | "__proto__"
                | "constructor"
                | "prototype"
        )
    {
        return false;
    }
    let mut bytes = prop.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_' || first == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

/// True iff `prop` cannot be formed as the trailing end of `String(x + num)` for any JS `x`
/// and any JS `number` `num` (every `String(num)` ends with an ASCII digit, `"NaN"`, or
/// `"Infinity"`).
fn prop_disjoint_from_number_suffix(prop: &str) -> bool {
    !prop.ends_with(|c: char| c.is_ascii_digit())
        && !prop.ends_with("NaN")
        && !prop.ends_with("Infinity")
}

/// True iff `prop` cannot be formed as the leading start of `String(num + x)` for any JS `x`
/// and any JS `number` `num` (every `String(num)` starts with an ASCII digit, `'-'`, `"NaN"`, or
/// `"Infinity"`).
fn prop_disjoint_from_number_prefix(prop: &str) -> bool {
    !prop.starts_with(|c: char| c.is_ascii_digit() || c == '-')
        && !prop.starts_with("NaN")
        && !prop.starts_with("Infinity")
}

/// True iff `expr` is guaranteed by ECMAScript semantics to evaluate to a JS `number` (or throw),
/// independent of the runtime type of any unverified object property.
fn is_strictly_numeric_expr(
    expr: &Expr,
    strict_num_locals: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    let empty_ints = HashSet::new();
    if expr_is_proven_int32_or_u32(expr, &empty_ints) {
        return true;
    }
    match expr {
        Expr::Num(n) => n.is_finite(),
        Expr::Ident(id) => strict_num_locals.contains(id),
        Expr::Member(_, p) => p == "length" || p == "byteLength" || p == "byteOffset",
        Expr::Call(callee, _) => {
            is_pure_char_callee(callee) || is_pure_math_callee_ext(callee, local_names)
        }
        Expr::Unary(UnOp::Neg | UnOp::BitNot | UnOp::Pos, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Add, l, r) => {
            is_strictly_numeric_expr(l, strict_num_locals, local_names)
                && is_strictly_numeric_expr(r, strict_num_locals, local_names)
        }
        Expr::Cond(_, t, e) => {
            is_strictly_numeric_expr(t, strict_num_locals, local_names)
                && is_strictly_numeric_expr(e, strict_num_locals, local_names)
        }
        _ => false,
    }
}

fn is_numeric_counter_expr(
    expr: &Expr,
    obj: &str,
    prop: &str,
    num_locals: &HashSet<String>,
    strict_num_locals: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    if is_strictly_numeric_expr(expr, strict_num_locals, local_names) {
        return true;
    }
    match expr {
        Expr::Ident(id) => num_locals.contains(id),
        Expr::Member(base, p) if p == prop => {
            matches!(base.as_ref(), Expr::Ident(id) if id == obj)
        }
        Expr::Binary(BinOp::Add, l, r) => {
            is_numeric_counter_expr(l, obj, prop, num_locals, strict_num_locals, local_names)
                && is_numeric_counter_expr(r, obj, prop, num_locals, strict_num_locals, local_names)
        }
        Expr::Cond(_, t, e) => {
            is_numeric_counter_expr(t, obj, prop, num_locals, strict_num_locals, local_names)
                && is_numeric_counter_expr(e, obj, prop, num_locals, strict_num_locals, local_names)
        }
        _ => false,
    }
}

fn is_allowed_counter_call(callee: &Expr, local_names: &HashSet<String>) -> bool {
    is_panic_callee(callee)
        || is_pure_math_callee_ext(callee, local_names)
        || is_pure_char_callee(callee)
}

fn expr_has_disallowed_counter_call(expr: &Expr, local_names: &HashSet<String>) -> bool {
    struct Scan<'a> {
        local_names: &'a HashSet<String>,
        hit: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, s: &Stmt) {
            if !self.hit && !matches!(s, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, _) = e {
                if !is_allowed_counter_call(callee, self.local_names) {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    let mut s = Scan {
        local_names,
        hit: false,
    };
    s.visit_expr(expr);
    s.hit
}

/// Walks `expr` in left-to-right JS evaluation order, recording every property name accessed via
/// `Member` AFTER a disallowed call has executed in the same expression. Promoting any such
/// property would observe a stale `$lp` instead of the post-call value written by the callee, so
/// callers disqualify those properties.
fn collect_props_read_after_call(
    expr: &Expr,
    local_names: &HashSet<String>,
    seen_call: &mut bool,
    out: &mut HashSet<String>,
) {
    match expr {
        Expr::Call(callee, args) => {
            collect_props_read_after_call(callee, local_names, seen_call, out);
            for a in args {
                collect_props_read_after_call(a.expr(), local_names, seen_call, out);
            }
            if !is_allowed_counter_call(callee, local_names) {
                *seen_call = true;
            }
        }
        Expr::Member(obj, prop) => {
            collect_props_read_after_call(obj, local_names, seen_call, out);
            if *seen_call {
                out.insert(prop.clone());
            }
        }
        Expr::Index(obj, idx) => {
            collect_props_read_after_call(obj, local_names, seen_call, out);
            collect_props_read_after_call(idx, local_names, seen_call, out);
        }
        Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
            match lhs {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, prop } => {
                    collect_props_read_after_call(object, local_names, seen_call, out);
                    if *seen_call {
                        out.insert(prop.as_str().to_owned());
                    }
                }
                AssignTarget::Index(obj, idx) => {
                    collect_props_read_after_call(obj, local_names, seen_call, out);
                    collect_props_read_after_call(idx, local_names, seen_call, out);
                }
            }
            collect_props_read_after_call(rhs, local_names, seen_call, out);
        }
        Expr::Unary(_, inner) => collect_props_read_after_call(inner, local_names, seen_call, out),
        Expr::Binary(BinOp::And | BinOp::Or, l, r) => {
            collect_props_read_after_call(l, local_names, seen_call, out);
            let mut r_seen = *seen_call;
            collect_props_read_after_call(r, local_names, &mut r_seen, out);
            *seen_call |= r_seen;
        }
        Expr::Binary(_, l, r) => {
            collect_props_read_after_call(l, local_names, seen_call, out);
            collect_props_read_after_call(r, local_names, seen_call, out);
        }
        Expr::Cond(c, t, e) => {
            collect_props_read_after_call(c, local_names, seen_call, out);
            let mut t_seen = *seen_call;
            let mut e_seen = *seen_call;
            collect_props_read_after_call(t, local_names, &mut t_seen, out);
            collect_props_read_after_call(e, local_names, &mut e_seen, out);
            *seen_call |= t_seen || e_seen;
        }
        Expr::Seq(items) => {
            for it in items {
                collect_props_read_after_call(it, local_names, seen_call, out);
            }
        }
        Expr::Array(items) => {
            for it in items {
                collect_props_read_after_call(it.expr(), local_names, seen_call, out);
            }
        }
        Expr::Object(entries) => {
            for (_, v) in entries {
                collect_props_read_after_call(v, local_names, seen_call, out);
            }
        }
        Expr::New(callee, args) => {
            collect_props_read_after_call(callee, local_names, seen_call, out);
            for a in args {
                collect_props_read_after_call(a.expr(), local_names, seen_call, out);
            }
            *seen_call = true;
        }
        Expr::Arrow(..)
        | Expr::Raw(..)
        | Expr::Ident(_)
        | Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::Undefined => {}
    }
}

#[derive(Clone, Copy, Default)]
struct CounterScanFlags(u8);

impl CounterScanFlags {
    const ABORTED: u8 = 1 << 0;
    const ALLOW_COND_CALL: u8 = 1 << 1;
    const HAS_COND_CALLS: u8 = 1 << 2;
    const EXPR_HAD_COND_CALL: u8 = 1 << 3;

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    fn set_to(&mut self, bit: u8, val: bool) {
        if val {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }
}

struct CounterLoopScan<'a> {
    local_names: &'a HashSet<String>,
    flags: CounterScanFlags,
    /// Nesting depth strictly inside `If` arms or `Switch` case bodies (`0` = unconditional in loop).
    cond_depth: u32,
    escaped_idents: HashSet<String>,
    /// Direct `Ident` arguments or receivers passed to disallowed conditional calls inside the
    /// loop (prevents treating those objects as `fresh_unaliased`, since the callee may observe,
    /// mutate, or store a reference to them).
    cond_call_arg_idents: HashSet<String>,
    /// Standalone `(obj, prop)` writes from `Stmt::ExprStmt(obj.prop = rhs)` or `obj.prop += rhs`.
    standalone_writes: BTreeMap<(String, String), Vec<Expr>>,
    /// Total reads of `Ident(obj).prop`.
    ident_prop_reads: BTreeMap<(String, String), usize>,
    /// `(obj, prop)` pairs read in any position other than a bare `dst = obj.prop` reload copy.
    non_spill_reads: HashSet<(String, String)>,
    /// Destination locals of bare `dst = obj.prop` assignments per `(obj, prop)`.
    spill_read_locals: BTreeMap<(String, String), HashSet<String>>,
    /// Any `(obj_opt, prop)` read or write where `obj_opt` is `Some(id)` for `Ident(id).prop` or
    /// `None` for non-ident base `expr.prop`.
    all_prop_bases: BTreeMap<String, Vec<Option<String>>>,
    /// Non-standalone writes to `obj.prop` (inside sub-expressions / returns / throws) -> disqualify.
    bad_props: HashSet<(String, String)>,
    /// Property names read AFTER a disallowed call in the same expression -> disqualify.
    props_read_after_call: HashSet<String>,
}

impl CounterLoopScan<'_> {
    #[inline]
    fn aborted(&self) -> bool {
        self.flags.has(CounterScanFlags::ABORTED)
    }

    #[inline]
    fn has_cond_calls(&self) -> bool {
        self.flags.has(CounterScanFlags::HAS_COND_CALLS)
    }

    fn record_prop_access(&mut self, base: &Expr, prop: &str) {
        let base_id = match base {
            Expr::Ident(id) => Some(id.clone()),
            _ => None,
        };
        let list = self.all_prop_bases.entry(prop.to_owned()).or_default();
        if !list.contains(&base_id) {
            list.push(base_id);
        }
    }

    fn scan_top_expr(&mut self, expr: &Expr, allow_cond_call: bool) {
        let prev_allow = self.flags.has(CounterScanFlags::ALLOW_COND_CALL);
        let prev_expr_call = self.flags.has(CounterScanFlags::EXPR_HAD_COND_CALL);
        self.flags
            .set_to(CounterScanFlags::ALLOW_COND_CALL, allow_cond_call);
        self.flags
            .set_to(CounterScanFlags::EXPR_HAD_COND_CALL, false);
        self.scan_expr(expr);
        let saw_cond_call = self.flags.has(CounterScanFlags::EXPR_HAD_COND_CALL);
        self.flags
            .set_to(CounterScanFlags::ALLOW_COND_CALL, prev_allow);
        self.flags
            .set_to(CounterScanFlags::EXPR_HAD_COND_CALL, prev_expr_call);
        if !self.aborted() && allow_cond_call && self.cond_depth > 0 && saw_cond_call {
            let mut seen_call = false;
            collect_props_read_after_call(
                expr,
                self.local_names,
                &mut seen_call,
                &mut self.props_read_after_call,
            );
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt) {
        if self.aborted() {
            return;
        }
        match stmt {
            Stmt::FunctionDecl { .. } | Stmt::TryCatch { .. } => {
                self.flags.set(CounterScanFlags::ABORTED);
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs))
                if matches!(
                    rhs.as_ref(),
                    Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(_))
                ) =>
            {
                let Expr::Member(obj, prop) = rhs.as_ref() else {
                    unreachable!();
                };
                let Expr::Ident(id) = obj.as_ref() else {
                    unreachable!();
                };
                self.record_prop_access(obj, prop);
                *self
                    .ident_prop_reads
                    .entry((id.clone(), prop.clone()))
                    .or_default() += 1;
                self.spill_read_locals
                    .entry((id.clone(), prop.clone()))
                    .or_default()
                    .insert(dst.clone());
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop }, rhs))
                if matches!(object.as_ref(), Expr::Ident(_)) =>
            {
                let Expr::Ident(id) = object.as_ref() else {
                    unreachable!();
                };
                self.record_prop_access(object, prop.as_str());
                if expr_has_disallowed_counter_call(rhs, self.local_names) {
                    // Disallow `obj.prop = call(...)` for this `(obj, prop)` (still allows
                    // promoting OTHER props like `a.pos` when cold `c.s = call(...)` runs!).
                    self.bad_props
                        .insert((id.clone(), prop.as_str().to_owned()));
                    self.scan_top_expr(rhs, true);
                } else {
                    self.standalone_writes
                        .entry((id.clone(), prop.as_str().to_owned()))
                        .or_default()
                        .push(rhs.as_ref().clone());
                    self.scan_top_expr(rhs, false);
                }
            }
            Stmt::ExprStmt(Expr::CompoundAssign(
                op @ (jsast::CompoundOp::Add | jsast::CompoundOp::Sub),
                AssignTarget::Member { object, prop },
                rhs,
            )) if matches!(object.as_ref(), Expr::Ident(_)) => {
                let Expr::Ident(id) = object.as_ref() else {
                    unreachable!();
                };
                self.record_prop_access(object, prop.as_str());
                *self
                    .ident_prop_reads
                    .entry((id.clone(), prop.as_str().to_owned()))
                    .or_default() += 1;
                self.non_spill_reads
                    .insert((id.clone(), prop.as_str().to_owned()));
                if expr_has_disallowed_counter_call(rhs, self.local_names) {
                    // Cold compound write on another object (e.g. `c.s += $_Ma(...)`) is safe to
                    // spill/reload around for `a.pos`, while disqualifying `(id, prop)` itself.
                    self.bad_props
                        .insert((id.clone(), prop.as_str().to_owned()));
                    self.scan_top_expr(rhs, true);
                } else {
                    let synth_rhs = jsast::binary(
                        if *op == jsast::CompoundOp::Add {
                            BinOp::Add
                        } else {
                            BinOp::Sub
                        },
                        jsast::member(jsast::id(id), prop.as_str()),
                        rhs.as_ref().clone(),
                    );
                    self.standalone_writes
                        .entry((id.clone(), prop.as_str().to_owned()))
                        .or_default()
                        .push(synth_rhs);
                    self.scan_top_expr(rhs, false);
                }
            }
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                self.scan_top_expr(e, true);
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                self.scan_top_expr(e, true);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        self.scan_top_expr(e, false);
                    }
                }
            }
            Stmt::If(c, tb, eb) => {
                self.scan_top_expr(c, true);
                self.cond_depth += 1;
                for s in tb {
                    self.scan_stmt(s);
                }
                if let Some(e) = eb {
                    for s in e {
                        self.scan_stmt(s);
                    }
                }
                self.cond_depth -= 1;
            }
            Stmt::While(c, b) => {
                self.scan_top_expr(c, false);
                for s in b {
                    self.scan_stmt(s);
                }
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                for s in b {
                    self.scan_stmt(s);
                }
            }
            Stmt::Labeled(_, inner) => self.scan_stmt(inner),
            Stmt::Switch(d, cases) => {
                self.scan_top_expr(d, false);
                for c in cases {
                    for t in c.tests() {
                        self.scan_top_expr(t, false);
                    }
                    self.cond_depth += 1;
                    for s in c.body() {
                        self.scan_stmt(s);
                    }
                    self.cond_depth -= 1;
                }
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

    fn scan_expr(&mut self, expr: &Expr) {
        if self.aborted() {
            return;
        }
        match expr {
            Expr::Arrow(..) | Expr::New(..) | Expr::Raw(..) => {
                self.flags.set(CounterScanFlags::ABORTED);
            }
            Expr::Call(callee, args) => {
                let allowed = is_allowed_counter_call(callee, self.local_names);
                if !allowed {
                    if self.cond_depth == 0 || !self.flags.has(CounterScanFlags::ALLOW_COND_CALL) {
                        self.flags.set(CounterScanFlags::ABORTED);
                        return;
                    }
                    self.flags.set(CounterScanFlags::HAS_COND_CALLS);
                    self.flags.set(CounterScanFlags::EXPR_HAD_COND_CALL);
                }
                if let Expr::Member(recv, _) = callee.as_ref() {
                    // For `obj.charCodeAt(idx)`, `Math.imul(...)`, or `m.f1.push(x)`, inspect
                    // receiver (note: a direct `Ident` receiver of a conditional call is passed as
                    // `this` and protected by spill/reload just like direct args).
                    if !allowed && matches!(recv.as_ref(), Expr::Ident(_)) {
                        if let Expr::Ident(id) = recv.as_ref() {
                            self.cond_call_arg_idents.insert(id.clone());
                        }
                    } else {
                        self.scan_expr(recv);
                    }
                } else if !matches!(callee.as_ref(), Expr::Ident(_)) {
                    // Indirect call callee (e.g. `$_ba(c)(d, x)`): scan inner call expression.
                    self.scan_expr(callee);
                }
                for a in args {
                    let arg_e = a.expr();
                    if !allowed && matches!(arg_e, Expr::Ident(_)) {
                        // Direct ident arguments of conditional calls are protected by mandatory
                        // spill-before + reload-after around the statement, so passing `a` to
                        // `$bI(a)` or `$cg(a, ...)` does not require failing closed as an escape.
                        if let Expr::Ident(id) = arg_e {
                            self.cond_call_arg_idents.insert(id.clone());
                        }
                        continue;
                    }
                    self.scan_expr(arg_e);
                }
            }
            Expr::Ident(id) => {
                self.escaped_idents.insert(id.clone());
            }
            Expr::Member(obj, prop) => {
                self.record_prop_access(obj, prop);
                if let Expr::Ident(id) = obj.as_ref() {
                    *self
                        .ident_prop_reads
                        .entry((id.clone(), prop.clone()))
                        .or_default() += 1;
                    self.non_spill_reads.insert((id.clone(), prop.clone()));
                } else {
                    self.scan_expr(obj);
                }
            }
            Expr::Index(obj, idx) => {
                if let Expr::Str(s) = idx.as_ref() {
                    self.record_prop_access(obj, s);
                }
                self.scan_expr(obj);
                self.scan_expr(idx);
            }
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                match lhs {
                    AssignTarget::Ident(_) => {}
                    AssignTarget::Member { object, prop } => {
                        self.record_prop_access(object, prop.as_str());
                        if let Expr::Ident(id) = object.as_ref() {
                            self.bad_props
                                .insert((id.clone(), prop.as_str().to_owned()));
                        } else {
                            self.scan_expr(object);
                        }
                    }
                    AssignTarget::Index(obj, idx) => {
                        if let Expr::Str(s) = idx.as_ref() {
                            self.record_prop_access(obj, s);
                        }
                        self.scan_expr(obj);
                        self.scan_expr(idx);
                    }
                }
                self.scan_expr(rhs);
            }
            Expr::Unary(_, inner) => self.scan_expr(inner),
            Expr::Binary(_, l, r) => {
                self.scan_expr(l);
                self.scan_expr(r);
            }
            Expr::Cond(c, t, e) => {
                self.scan_expr(c);
                self.scan_expr(t);
                self.scan_expr(e);
            }
            Expr::Seq(items) => {
                for it in items {
                    self.scan_expr(it);
                }
            }
            Expr::Array(items) => {
                for it in items {
                    self.scan_expr(it.expr());
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.scan_expr(v);
                }
            }
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined => {}
        }
    }
}

/// Pre-order DFS statement-id spill/reload actions computed by [`verify_candidate_flow`] and
/// executed identically by [`rewrite_promoted_counters_in_stmts`].
#[derive(Default)]
struct CounterSpillPlan {
    spill_before: HashSet<usize>,
    spill_after: HashSet<usize>,
    reload_after: HashSet<usize>,
    if_cond_spill_reload: HashSet<usize>,
}

struct PromotedCounter {
    local: String,
    fresh_unaliased: bool,
    plan: CounterSpillPlan,
}

#[derive(Clone, Default)]
struct PreLoopFacts {
    non_null: HashSet<String>,
    /// Locals bound to a fresh plain object literal `{ ... }` (no `__proto__`) that has never
    /// escaped as a value, index base, or method `this` receiver since its latest definition.
    fresh_plain_objs: HashSet<String>,
    /// Locals guaranteed to evaluate to a JS `number` (strictly numeric).
    strict_num: HashSet<String>,
    /// Locals guaranteed to hold `strict_num + x` (cannot stringify to any prop with
    /// `prop_disjoint_from_number_prefix(prop)`).
    safe_prefix_num: HashSet<String>,
    /// Locals guaranteed to hold `x + strict_num` (cannot stringify to any prop with
    /// `prop_disjoint_from_number_suffix(prop)`).
    safe_suffix_num: HashSet<String>,
    /// `(obj, prop)` pairs already promoted around an enclosing loop.
    already_promoted: HashSet<(String, String)>,
    /// Nesting depth inside `Stmt::TryCatch { body, .. }`.
    in_try_depth: u32,
}

impl PreLoopFacts {
    fn clear_flow(&mut self) {
        self.non_null.clear();
        self.fresh_plain_objs.clear();
        self.strict_num.clear();
        self.safe_prefix_num.clear();
        self.safe_suffix_num.clear();
    }

    fn kill_ident(&mut self, id: &str) {
        self.non_null.remove(id);
        self.fresh_plain_objs.remove(id);
        self.strict_num.remove(id);
        self.safe_prefix_num.remove(id);
        self.safe_suffix_num.remove(id);
    }
}

fn is_plain_object_literal_rhs(expr: &Expr) -> bool {
    let Expr::Object(entries) = expr else {
        return false;
    };
    entries.iter().all(|(k, _)| k != "__proto__")
}

/// Removes from `fresh_plain_objs` any local that escapes as a bare value, index base, method
/// `this` receiver, or closure capture inside `expr`. Plain `id.prop` member reads and
/// `id.prop = rhs` member writes (excluding `id` escaping inside `rhs`) do not escape `id`.
fn prune_escaped_plain_objs_expr(expr: &Expr, fresh_plain_objs: &mut HashSet<String>) {
    if fresh_plain_objs.is_empty() {
        return;
    }
    struct Pruner<'a> {
        fresh: &'a mut HashSet<String>,
    }
    impl Visit for Pruner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !self.fresh.is_empty() && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if self.fresh.is_empty() {
                return;
            }
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, .. } => {
                    if !matches!(object.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(object);
                    }
                }
                AssignTarget::Index(object, key) => {
                    self.visit_expr(object);
                    self.visit_expr(key);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.fresh.is_empty() {
                return;
            }
            match expr {
                Expr::Ident(id) => {
                    self.fresh.remove(id);
                }
                Expr::Member(obj, _) => {
                    if !matches!(obj.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(obj);
                    }
                }
                Expr::Call(callee, args) => {
                    // `id.method(...)` passes `id` as `this` (an escape); `id.sub.method(...)`
                    // only passes `id.sub` as `this`, so visiting `recv` directly handles both.
                    if let Expr::Member(recv, _) = callee.as_ref() {
                        self.visit_expr(recv);
                    } else {
                        self.visit_expr(callee);
                    }
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Arrow(..) => {
                    jsast::walk_expr(self, expr);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Pruner {
        fresh: fresh_plain_objs,
    }
    .visit_expr(expr);
}

fn prune_escaped_plain_objs_stmts(stmts: &[Stmt], fresh_plain_objs: &mut HashSet<String>) {
    if fresh_plain_objs.is_empty() {
        return;
    }
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                prune_escaped_plain_objs_expr(e, fresh_plain_objs);
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                prune_escaped_plain_objs_expr(e, fresh_plain_objs);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        prune_escaped_plain_objs_expr(e, fresh_plain_objs);
                    }
                }
            }
            Stmt::If(c, tb, eb) => {
                prune_escaped_plain_objs_expr(c, fresh_plain_objs);
                prune_escaped_plain_objs_stmts(tb, fresh_plain_objs);
                if let Some(e) = eb {
                    prune_escaped_plain_objs_stmts(e, fresh_plain_objs);
                }
            }
            Stmt::While(c, b) => {
                prune_escaped_plain_objs_expr(c, fresh_plain_objs);
                prune_escaped_plain_objs_stmts(b, fresh_plain_objs);
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                prune_escaped_plain_objs_stmts(b, fresh_plain_objs);
            }
            Stmt::Labeled(_, inner) => {
                prune_escaped_plain_objs_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    fresh_plain_objs,
                );
            }
            Stmt::Switch(d, cases) => {
                prune_escaped_plain_objs_expr(d, fresh_plain_objs);
                for c in cases {
                    for t in c.tests() {
                        prune_escaped_plain_objs_expr(t, fresh_plain_objs);
                    }
                    prune_escaped_plain_objs_stmts(c.body(), fresh_plain_objs);
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                prune_escaped_plain_objs_stmts(body, fresh_plain_objs);
                prune_escaped_plain_objs_stmts(handler, fresh_plain_objs);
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
}

fn expr_is_safe_prefix_num(
    expr: &Expr,
    strict_num: &HashSet<String>,
    safe_prefix: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => safe_prefix.contains(id) || strict_num.contains(id),
        Expr::Binary(BinOp::Add, l, _) => is_strictly_numeric_expr(l, strict_num, local_names),
        _ => is_strictly_numeric_expr(expr, strict_num, local_names),
    }
}

fn expr_is_safe_suffix_num(
    expr: &Expr,
    strict_num: &HashSet<String>,
    safe_suffix: &HashSet<String>,
    local_names: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => safe_suffix.contains(id) || strict_num.contains(id),
        Expr::Binary(BinOp::Add, _, r) => is_strictly_numeric_expr(r, strict_num, local_names),
        _ => is_strictly_numeric_expr(expr, strict_num, local_names),
    }
}

fn record_pre_loop_binding(
    dst: &str,
    rhs: &Expr,
    facts: &mut PreLoopFacts,
    local_names: &HashSet<String>,
    closure_or_shadowed: &HashSet<String>,
) {
    UncondPropVisitor {
        bases: &mut facts.non_null,
        nested: None,
    }
    .visit_expr(rhs);
    prune_escaped_plain_objs_expr(rhs, &mut facts.fresh_plain_objs);
    let rhs_plain_obj = is_plain_object_literal_rhs(rhs) && !closure_or_shadowed.contains(dst);
    let rhs_strict = is_strictly_numeric_expr(rhs, &facts.strict_num, local_names);
    let rhs_safe_prefix =
        expr_is_safe_prefix_num(rhs, &facts.strict_num, &facts.safe_prefix_num, local_names);
    let rhs_safe_suffix =
        expr_is_safe_suffix_num(rhs, &facts.strict_num, &facts.safe_suffix_num, local_names);
    let mut written = HashSet::new();
    collect_written_idents_expr(rhs, &mut written);
    for w in &written {
        facts.kill_ident(w);
    }
    facts.kill_ident(dst);
    if rhs_plain_obj {
        facts.fresh_plain_objs.insert(dst.to_owned());
        facts.non_null.insert(dst.to_owned());
    }
    if rhs_strict {
        facts.strict_num.insert(dst.to_owned());
    }
    if rhs_safe_prefix {
        facts.safe_prefix_num.insert(dst.to_owned());
    }
    if rhs_safe_suffix {
        facts.safe_suffix_num.insert(dst.to_owned());
    }
}

/// Computes the greatest subset of `pre_strict_num` whose every write inside `cond_opt`/`body`
/// (if any) is a standalone assignment `id = rhs` proven strictly numeric under that subset.
fn compute_loop_carried_strict_num(
    cond_opt: Option<&Expr>,
    body: &[Stmt],
    pre_strict_num: &HashSet<String>,
    local_names: &HashSet<String>,
) -> HashSet<String> {
    if pre_strict_num.is_empty() {
        return HashSet::new();
    }
    let mut cand = pre_strict_num.clone();
    let mut standalone_writes: HashMap<String, Vec<&Expr>> = HashMap::new();
    let mut non_standalone: HashSet<String> = HashSet::new();

    if let Some(c) = cond_opt {
        collect_written_idents_expr(c, &mut non_standalone);
    }

    fn scan<'a>(
        stmts: &'a [Stmt],
        standalone: &mut HashMap<String, Vec<&'a Expr>>,
        non_standalone: &mut HashSet<String>,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                    let mut inner_written = HashSet::new();
                    collect_written_idents_expr(rhs, &mut inner_written);
                    non_standalone.extend(inner_written);
                    standalone.entry(dst.clone()).or_default().push(rhs);
                }
                Stmt::Let(dst, Some(rhs)) | Stmt::Const(dst, rhs) => {
                    let mut inner_written = HashSet::new();
                    collect_written_idents_expr(rhs, &mut inner_written);
                    non_standalone.extend(inner_written);
                    standalone.entry(dst.clone()).or_default().push(rhs);
                }
                Stmt::Let(dst, None) => {
                    non_standalone.insert(dst.clone());
                }
                Stmt::Lets(decls) => {
                    for (dst, init) in decls {
                        if let Some(rhs) = init {
                            let mut inner_written = HashSet::new();
                            collect_written_idents_expr(rhs, &mut inner_written);
                            non_standalone.extend(inner_written);
                            standalone.entry(dst.clone()).or_default().push(rhs);
                        } else {
                            non_standalone.insert(dst.clone());
                        }
                    }
                }
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    collect_written_idents_expr(e, non_standalone);
                }
                Stmt::If(c, tb, eb) => {
                    collect_written_idents_expr(c, non_standalone);
                    scan(tb, standalone, non_standalone);
                    if let Some(e) = eb {
                        scan(e, standalone, non_standalone);
                    }
                }
                Stmt::While(c, b) => {
                    collect_written_idents_expr(c, non_standalone);
                    scan(b, standalone, non_standalone);
                }
                Stmt::LoopForever(b) | Stmt::Block(b) => scan(b, standalone, non_standalone),
                Stmt::Labeled(_, inner) => {
                    scan(
                        std::slice::from_ref(inner.as_ref()),
                        standalone,
                        non_standalone,
                    );
                }
                Stmt::Switch(d, cases) => {
                    collect_written_idents_expr(d, non_standalone);
                    for c in cases {
                        for t in c.tests() {
                            collect_written_idents_expr(t, non_standalone);
                        }
                        scan(c.body(), standalone, non_standalone);
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    scan(body, standalone, non_standalone);
                    scan(handler, standalone, non_standalone);
                }
                Stmt::FunctionDecl { .. }
                | Stmt::Return(None)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::Import { .. }
                | Stmt::Comment(_)
                | Stmt::Loc(_) => {}
            }
        }
    }

    scan(body, &mut standalone_writes, &mut non_standalone);
    for bad in &non_standalone {
        cand.remove(bad);
    }
    loop {
        let mut removed = Vec::new();
        for id in &cand {
            if let Some(rhss) = standalone_writes.get(id) {
                if rhss
                    .iter()
                    .any(|rhs| !is_strictly_numeric_expr(rhs, &cand, local_names))
                {
                    removed.push(id.clone());
                }
            }
        }
        if removed.is_empty() {
            break;
        }
        for id in removed {
            cand.remove(&id);
        }
    }
    cand
}

struct BracketedPromoted {
    pairs: HashSet<(String, String)>,
    bindings: Vec<(String, String, String)>,
}

/// Detects `(obj, prop)` pairs already bracketed around `stmts[idx]` by pre-loop loads
/// (`local = obj.prop`) and post-loop writebacks (`obj.prop = local`), or any `$lp_*` shadow
/// load/store immediately adjacent to the loop, so repeated `post_opt` rounds never double-promote.
/// Also returns the exact `(obj, prop, local)` triples whose pre-load and post-store match on the
/// same local, for post-slot-elision redundant spill pruning.
fn collect_bracketed_promoted_bindings(stmts: &[Stmt], idx: usize) -> BracketedPromoted {
    let mut pre_locals: BTreeMap<(String, String), HashSet<String>> = BTreeMap::new();
    let mut out = HashSet::new();
    let mut matched_bindings: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut k = idx;
    while k > 0 {
        k -= 1;
        if is_meta_stmt(&stmts[k]) {
            continue;
        }
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(local), rhs)) = &stmts[k] else {
            break;
        };
        let Expr::Member(obj, prop) = rhs.as_ref() else {
            break;
        };
        let Expr::Ident(obj_id) = obj.as_ref() else {
            break;
        };
        if local.starts_with("$lp_") {
            out.insert((obj_id.clone(), prop.clone()));
        }
        pre_locals
            .entry((obj_id.clone(), prop.clone()))
            .or_default()
            .insert(local.clone());
    }
    let mut k = idx + 1;
    while k < stmts.len() {
        if is_meta_stmt(&stmts[k]) {
            k += 1;
            continue;
        }
        let Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop }, rhs)) = &stmts[k]
        else {
            break;
        };
        let (Expr::Ident(obj_id), Expr::Ident(local)) = (object.as_ref(), rhs.as_ref()) else {
            break;
        };
        let key = (obj_id.clone(), prop.as_str().to_owned());
        let has_matching_pre = pre_locals
            .get(&key)
            .is_some_and(|locals| locals.contains(local));
        if local.starts_with("$lp_") || has_matching_pre {
            out.insert(key);
        }
        if has_matching_pre {
            matched_bindings.insert((obj_id.clone(), prop.as_str().to_owned(), local.clone()));
        }
        k += 1;
    }
    BracketedPromoted {
        pairs: out,
        bindings: matched_bindings.into_iter().collect(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExprIndexHazard {
    Clean,
    UnsafeRead,
    UnsafeWrite,
    UnsafeReadWrite,
    DirectObjWrite,
}

impl ExprIndexHazard {
    fn record_read(&mut self) {
        *self = match *self {
            Self::Clean => Self::UnsafeRead,
            Self::UnsafeWrite => Self::UnsafeReadWrite,
            other => other,
        };
    }

    fn record_write(&mut self) {
        *self = match *self {
            Self::Clean => Self::UnsafeWrite,
            Self::UnsafeRead => Self::UnsafeReadWrite,
            other => other,
        };
    }

    fn is_ok(self) -> bool {
        self != Self::DirectObjWrite
    }

    fn has_any(self) -> bool {
        self != Self::Clean
    }

    fn has_unsafe_write(self) -> bool {
        matches!(self, Self::UnsafeWrite | Self::UnsafeReadWrite)
    }
}

struct CandidateFlowVerifier<'a> {
    obj: &'a str,
    prop: &'a str,
    /// When `Some(local)`, verifies an already-promoted bracketed counter where `local` holds the
    /// scalar value and standalone `obj.prop = local` spills are ignored when computing hazards.
    promoted_local: Option<&'a str>,
    local_names: &'a HashSet<String>,
    has_cond_calls: bool,
    fresh_unaliased: bool,
    in_try_depth: u32,
    next_stmt_id: usize,
    cond_depth: u32,
    ok: bool,
    plan: CounterSpillPlan,
}

#[derive(Clone, Default)]
struct FlowNumState {
    cur_num: HashSet<String>,
    strict_num: HashSet<String>,
    safe_prefix: HashSet<String>,
    safe_suffix: HashSet<String>,
    cur_safe_prefix: HashSet<String>,
    cur_safe_suffix: HashSet<String>,
}

impl FlowNumState {
    fn remove(&mut self, ident: &str) {
        self.cur_num.remove(ident);
        self.strict_num.remove(ident);
        self.safe_prefix.remove(ident);
        self.safe_suffix.remove(ident);
        self.cur_safe_prefix.remove(ident);
        self.cur_safe_suffix.remove(ident);
    }

    fn intersect_from(&mut self, a: &Self, b: &Self) {
        fn intersect_set(dst: &mut HashSet<String>, x: &HashSet<String>, y: &HashSet<String>) {
            dst.retain(|v| x.contains(v) && y.contains(v));
            for v in x {
                if y.contains(v) {
                    dst.insert(v.clone());
                }
            }
        }
        intersect_set(&mut self.cur_num, &a.cur_num, &b.cur_num);
        intersect_set(&mut self.strict_num, &a.strict_num, &b.strict_num);
        intersect_set(&mut self.safe_prefix, &a.safe_prefix, &b.safe_prefix);
        intersect_set(&mut self.safe_suffix, &a.safe_suffix, &b.safe_suffix);
        intersect_set(
            &mut self.cur_safe_prefix,
            &a.cur_safe_prefix,
            &b.cur_safe_prefix,
        );
        intersect_set(
            &mut self.cur_safe_suffix,
            &a.cur_safe_suffix,
            &b.cur_safe_suffix,
        );
    }
}

impl CandidateFlowVerifier<'_> {
    /// Checks whether `expr` used as a dynamic index `x[expr]` cannot alias `self.prop` under the
    /// clean-or-numeric invariant (`whenever $lp !== obj.prop, typeof $lp === 'number'`):
    /// - A `strictly_numeric` expression can never stringify to `prop`.
    /// - Locals in `safe_prefix` (`strict_num + x`) / `safe_suffix` (`x + strict_num`) cannot
    ///   stringify to `prop` when `prop` is disjoint from number prefixes / suffixes.
    /// - For reads (`!is_write`), an expression derived from `obj.prop` (`is_numeric_counter_expr`)
    ///   or `any + num` (when `prop` cannot end with a number) is ALSO safe: if `$lp === obj.prop`
    ///   (clean), reading `obj[prop]` returns the exact value of `$lp`; if `$lp !== obj.prop`
    ///   (dirty), `$lp` is guaranteed a `number`, so `idx` cannot stringify to `prop`.
    /// - For writes (`is_write`), require strict numericness independent of `obj.prop` (unless
    ///   there are no conditional calls and all writes to `obj.prop` preserve numericness).
    fn is_safe_index_for_prop(&self, expr: &Expr, is_write: bool, state: &FlowNumState) -> bool {
        match expr {
            Expr::Str(s) => s != self.prop,
            other => {
                if is_strictly_numeric_expr(other, &state.strict_num, self.local_names) {
                    return true;
                }
                if let Expr::Ident(id) = other {
                    if (prop_disjoint_from_number_prefix(self.prop)
                        && state.safe_prefix.contains(id))
                        || (prop_disjoint_from_number_suffix(self.prop)
                            && state.safe_suffix.contains(id))
                    {
                        return true;
                    }
                }
                let allow_prop_derived = !is_write || !self.has_cond_calls;
                if allow_prop_derived {
                    if let Expr::Ident(id) = other {
                        if (prop_disjoint_from_number_prefix(self.prop)
                            && state.cur_safe_prefix.contains(id))
                            || (prop_disjoint_from_number_suffix(self.prop)
                                && state.cur_safe_suffix.contains(id))
                        {
                            return true;
                        }
                    }
                }
                if allow_prop_derived
                    && is_numeric_counter_expr(
                        other,
                        self.obj,
                        self.prop,
                        &state.cur_num,
                        &state.strict_num,
                        self.local_names,
                    )
                {
                    return true;
                }
                if let Expr::Binary(BinOp::Add, l, r) = other {
                    if prop_disjoint_from_number_suffix(self.prop)
                        && (is_strictly_numeric_expr(r, &state.strict_num, self.local_names)
                            || (allow_prop_derived
                                && is_numeric_counter_expr(
                                    r,
                                    self.obj,
                                    self.prop,
                                    &state.cur_num,
                                    &state.strict_num,
                                    self.local_names,
                                )))
                    {
                        return true;
                    }
                    if prop_disjoint_from_number_prefix(self.prop)
                        && (is_strictly_numeric_expr(l, &state.strict_num, self.local_names)
                            || (allow_prop_derived
                                && is_numeric_counter_expr(
                                    l,
                                    self.obj,
                                    self.prop,
                                    &state.cur_num,
                                    &state.strict_num,
                                    self.local_names,
                                )))
                    {
                        return true;
                    }
                }
                false
            }
        }
    }

    fn check_indices_in_expr(&self, expr: &Expr, state: &FlowNumState) -> ExprIndexHazard {
        struct IdxScan<'a> {
            verifier: &'a CandidateFlowVerifier<'a>,
            state: &'a FlowNumState,
            hazard: ExprIndexHazard,
        }
        impl Visit for IdxScan<'_> {
            fn visit_stmt(&mut self, s: &Stmt) {
                if self.hazard.is_ok() && !matches!(s, Stmt::FunctionDecl { .. }) {
                    jsast::walk_stmt(self, s);
                }
            }
            fn visit_expr(&mut self, e: &Expr) {
                if !self.hazard.is_ok() || matches!(e, Expr::Arrow(..)) {
                    return;
                }
                match e {
                    Expr::Index(base, idx) => {
                        let base_is_obj =
                            matches!(base.as_ref(), Expr::Ident(id) if id == self.verifier.obj);
                        if (base_is_obj || !self.verifier.fresh_unaliased)
                            && !self.verifier.is_safe_index_for_prop(idx, false, self.state)
                        {
                            self.hazard.record_read();
                        }
                        self.visit_expr(base);
                        self.visit_expr(idx);
                    }
                    Expr::Assign(AssignTarget::Index(base, idx), rhs)
                    | Expr::CompoundAssign(_, AssignTarget::Index(base, idx), rhs) => {
                        if matches!(base.as_ref(), Expr::Ident(id) if id == self.verifier.obj) {
                            self.hazard = ExprIndexHazard::DirectObjWrite;
                            return;
                        }
                        if !self.verifier.fresh_unaliased
                            && !self.verifier.is_safe_index_for_prop(idx, true, self.state)
                        {
                            self.hazard.record_write();
                        }
                        self.visit_expr(base);
                        self.visit_expr(idx);
                        self.visit_expr(rhs);
                    }
                    _ => jsast::walk_expr(self, e),
                }
            }
        }
        let mut s = IdxScan {
            verifier: self,
            state,
            hazard: ExprIndexHazard::Clean,
        };
        s.visit_expr(expr);
        s.hazard
    }

    fn kill_written_in_expr(&mut self, expr: &Expr, state: &mut FlowNumState) {
        let mut written = HashSet::new();
        collect_written_idents_expr(expr, &mut written);
        if self.promoted_local.is_some_and(|pl| written.contains(pl)) {
            self.ok = false;
        }
        for w in &written {
            state.remove(w);
        }
    }

    fn stmts_definitely_terminate(stmts: &[Stmt]) -> bool {
        stmts
            .iter()
            .rev()
            .find(|s| !is_meta_stmt(s))
            .is_some_and(|s| {
                matches!(
                    s,
                    Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_)
                )
            })
    }

    fn update_local_numericness(&mut self, dst: &str, rhs: &Expr, state: &mut FlowNumState) {
        let rhs_strict = is_strictly_numeric_expr(rhs, &state.strict_num, self.local_names);
        let rhs_num = is_numeric_counter_expr(
            rhs,
            self.obj,
            self.prop,
            &state.cur_num,
            &state.strict_num,
            self.local_names,
        );
        let rhs_safe_prefix =
            expr_is_safe_prefix_num(rhs, &state.strict_num, &state.safe_prefix, self.local_names);
        let rhs_safe_suffix =
            expr_is_safe_suffix_num(rhs, &state.strict_num, &state.safe_suffix, self.local_names);
        let rhs_cur_safe_prefix = rhs_safe_prefix
            || rhs_num
            || match rhs {
                Expr::Ident(id) => state.cur_safe_prefix.contains(id),
                Expr::Binary(BinOp::Add, l, _) => is_numeric_counter_expr(
                    l,
                    self.obj,
                    self.prop,
                    &state.cur_num,
                    &state.strict_num,
                    self.local_names,
                ),
                _ => false,
            };
        let rhs_cur_safe_suffix = rhs_safe_suffix
            || rhs_num
            || match rhs {
                Expr::Ident(id) => state.cur_safe_suffix.contains(id),
                Expr::Binary(BinOp::Add, _, r) => is_numeric_counter_expr(
                    r,
                    self.obj,
                    self.prop,
                    &state.cur_num,
                    &state.strict_num,
                    self.local_names,
                ),
                _ => false,
            };
        self.kill_written_in_expr(rhs, state);
        if rhs_strict {
            state.strict_num.insert(dst.to_owned());
            state.cur_num.insert(dst.to_owned());
        } else if rhs_num {
            state.strict_num.remove(dst);
            state.cur_num.insert(dst.to_owned());
        } else {
            state.strict_num.remove(dst);
            state.cur_num.remove(dst);
        }
        if rhs_safe_prefix {
            state.safe_prefix.insert(dst.to_owned());
        } else {
            state.safe_prefix.remove(dst);
        }
        if rhs_safe_suffix {
            state.safe_suffix.insert(dst.to_owned());
        } else {
            state.safe_suffix.remove(dst);
        }
        if rhs_cur_safe_prefix {
            state.cur_safe_prefix.insert(dst.to_owned());
        } else {
            state.cur_safe_prefix.remove(dst);
        }
        if rhs_cur_safe_suffix {
            state.cur_safe_suffix.insert(dst.to_owned());
        } else {
            state.cur_safe_suffix.remove(dst);
        }
    }

    fn record_call_and_hazard_spills(
        &mut self,
        stmt_id: usize,
        has_call: bool,
        hazard: ExprIndexHazard,
        is_if_cond: bool,
    ) {
        if self.fresh_unaliased {
            // Fresh unaliased plain objects cannot be read or written by any external call or
            // disjoint array access. Only when inside an enclosing `try { ... } catch` must we
            // spill before a potentially throwing call so the `catch` handler sees the exact value.
            if has_call && self.in_try_depth > 0 {
                self.plan.spill_before.insert(stmt_id);
            }
            return;
        }
        if is_if_cond {
            if has_call || hazard.has_unsafe_write() {
                self.plan.if_cond_spill_reload.insert(stmt_id);
            } else if hazard.has_any() {
                self.plan.spill_before.insert(stmt_id);
            }
        } else {
            if has_call || hazard.has_any() {
                self.plan.spill_before.insert(stmt_id);
            }
            if has_call || hazard.has_unsafe_write() {
                self.plan.reload_after.insert(stmt_id);
            }
        }
    }

    fn verify_prop_write_stmt(
        &mut self,
        stmt_id: usize,
        rhs: &Expr,
        rhs_strict: bool,
        state: &mut FlowNumState,
    ) {
        let hazard = self.check_indices_in_expr(rhs, state);
        if !hazard.is_ok() || (hazard.has_any() && self.cond_depth == 0) {
            self.ok = false;
            return;
        }
        if hazard.has_any() {
            self.plan.spill_before.insert(stmt_id);
        }
        let rhs_num = is_numeric_counter_expr(
            rhs,
            self.obj,
            self.prop,
            &state.cur_num,
            &state.strict_num,
            self.local_names,
        );
        if !rhs_strict && !self.fresh_unaliased {
            if self.cond_depth > 0 {
                // Maintain the clean-or-numeric invariant: spilling immediately after
                // a non-strictly-numeric cold write (e.g. `a.pos = c`) restores
                // `$lp === obj.prop`.
                self.plan.spill_after.insert(stmt_id);
            } else if self.has_cond_calls || !rhs_num {
                self.ok = false;
                return;
            }
        }
        self.kill_written_in_expr(rhs, state);
    }

    fn verify_if_stmt(
        &mut self,
        stmt_id: usize,
        cond: &Expr,
        tb: &[Stmt],
        eb: Option<&[Stmt]>,
        state: &mut FlowNumState,
    ) {
        let has_call = expr_has_disallowed_counter_call(cond, self.local_names);
        let hazard = self.check_indices_in_expr(cond, state);
        if !hazard.is_ok() || ((has_call || hazard.has_any()) && self.cond_depth == 0) {
            self.ok = false;
            return;
        }
        self.record_call_and_hazard_spills(stmt_id, has_call, hazard, true);
        self.kill_written_in_expr(cond, state);
        let mut t_state = state.clone();
        let mut e_state = state.clone();
        self.cond_depth += 1;
        self.verify_stmts(tb, &mut t_state);
        let t_term = Self::stmts_definitely_terminate(tb);
        let e_term = if let Some(eb_stmts) = eb {
            self.verify_stmts(eb_stmts, &mut e_state);
            Self::stmts_definitely_terminate(eb_stmts)
        } else {
            false
        };
        self.cond_depth -= 1;
        match (t_term, e_term) {
            (true, false) => *state = e_state,
            (false, true) => *state = t_state,
            _ => state.intersect_from(&t_state, &e_state),
        }
    }

    fn verify_loop_stmt(&mut self, cond: Option<&Expr>, body: &[Stmt], state: &mut FlowNumState) {
        let mut written = HashSet::new();
        if let Some(c) = cond {
            collect_written_idents_expr(c, &mut written);
        }
        visit_local_writes_stmts(body, |ident, _, _| {
            written.insert(ident.to_owned());
        });
        if self.promoted_local.is_some_and(|pl| written.contains(pl)) {
            self.ok = false;
            return;
        }
        for w in &written {
            state.remove(w);
        }
        if let Some(c) = cond {
            if self.check_indices_in_expr(c, state).has_any() {
                self.ok = false;
                return;
            }
        }
        let mut b_state = state.clone();
        self.verify_stmts(body, &mut b_state);
        for w in &written {
            state.remove(w);
        }
    }

    fn verify_stmt(&mut self, stmt: &Stmt, stmt_id: usize, state: &mut FlowNumState) {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs))
                if self.promoted_local == Some(dst.as_str()) =>
            {
                let rhs_strict = is_strictly_numeric_expr(rhs, &state.strict_num, self.local_names);
                self.verify_prop_write_stmt(stmt_id, rhs, rhs_strict, state);
                if self.ok {
                    self.update_local_numericness(dst, rhs, state);
                }
            }
            Stmt::ExprStmt(Expr::CompoundAssign(
                op @ (jsast::CompoundOp::Add | jsast::CompoundOp::Sub),
                AssignTarget::Ident(dst),
                rhs,
            )) if self.promoted_local == Some(dst.as_str()) => {
                let is_strict = *op == jsast::CompoundOp::Sub;
                self.verify_prop_write_stmt(stmt_id, rhs, is_strict, state);
                if self.ok {
                    if is_strict {
                        state.strict_num.insert(dst.clone());
                    } else {
                        state.strict_num.remove(dst);
                    }
                    state.cur_num.insert(dst.clone());
                }
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                let has_call = expr_has_disallowed_counter_call(rhs, self.local_names);
                let hazard = self.check_indices_in_expr(rhs, state);
                if !hazard.is_ok() || ((has_call || hazard.has_any()) && self.cond_depth == 0) {
                    self.ok = false;
                    return;
                }
                self.record_call_and_hazard_spills(stmt_id, has_call, hazard, false);
                self.update_local_numericness(dst, rhs, state);
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop }, rhs))
                if matches!(object.as_ref(), Expr::Ident(id) if id == self.obj)
                    && prop.as_str() == self.prop =>
            {
                if self
                    .promoted_local
                    .is_some_and(|pl| matches!(rhs.as_ref(), Expr::Ident(id) if id == pl))
                {
                    return;
                }
                let rhs_strict = is_strictly_numeric_expr(rhs, &state.strict_num, self.local_names);
                self.verify_prop_write_stmt(stmt_id, rhs, rhs_strict, state);
            }
            Stmt::ExprStmt(Expr::CompoundAssign(
                op @ (jsast::CompoundOp::Add | jsast::CompoundOp::Sub),
                AssignTarget::Member { object, prop },
                rhs,
            )) if matches!(object.as_ref(), Expr::Ident(id) if id == self.obj)
                && prop.as_str() == self.prop =>
            {
                let is_strict = *op == jsast::CompoundOp::Sub;
                self.verify_prop_write_stmt(stmt_id, rhs, is_strict, state);
            }
            Stmt::ExprStmt(e)
            | Stmt::Throw(e)
            | Stmt::Const(_, e)
            | Stmt::Let(_, Some(e))
            | Stmt::Return(Some(e)) => {
                let is_exit = matches!(stmt, Stmt::Return(_) | Stmt::Throw(_));
                let has_call = expr_has_disallowed_counter_call(e, self.local_names);
                let hazard = self.check_indices_in_expr(e, state);
                if !hazard.is_ok() || ((has_call || hazard.has_any()) && self.cond_depth == 0) {
                    self.ok = false;
                    return;
                }
                if !is_exit {
                    self.record_call_and_hazard_spills(stmt_id, has_call, hazard, false);
                }
                if let Stmt::Let(dst, _) | Stmt::Const(dst, _) = stmt {
                    if self.promoted_local == Some(dst.as_str()) {
                        self.ok = false;
                        return;
                    }
                    self.update_local_numericness(dst, e, state);
                } else {
                    self.kill_written_in_expr(e, state);
                }
            }
            Stmt::Lets(decls) => {
                for (dst, init) in decls {
                    if self.promoted_local == Some(dst.as_str()) {
                        self.ok = false;
                        return;
                    }
                    if let Some(e) = init {
                        if self.check_indices_in_expr(e, state).has_any() {
                            self.ok = false;
                            return;
                        }
                        self.update_local_numericness(dst, e, state);
                    } else {
                        state.remove(dst);
                    }
                }
            }
            Stmt::If(c, tb, eb) => {
                self.verify_if_stmt(stmt_id, c, tb, eb.as_deref(), state);
            }
            Stmt::While(c, b) => self.verify_loop_stmt(Some(c), b, state),
            Stmt::LoopForever(b) => self.verify_loop_stmt(None, b, state),
            Stmt::Block(b) => self.verify_stmts(b, state),
            Stmt::Labeled(_, inner) => {
                let mut written = HashSet::new();
                visit_local_writes_stmts(std::slice::from_ref(inner.as_ref()), |ident, _, _| {
                    written.insert(ident.to_owned());
                });
                self.verify_stmts(std::slice::from_ref(inner.as_ref()), state);
                // A labeled block may exit early via `break lbl`, so conservatively evict any
                // variable written inside it unless it survived the whole block cleanly.
                for w in &written {
                    if self.promoted_local != Some(w.as_str()) {
                        state.remove(w);
                    }
                }
            }
            Stmt::Switch(d, cases) => {
                if self.check_indices_in_expr(d, state).has_any() {
                    self.ok = false;
                    return;
                }
                self.kill_written_in_expr(d, state);
                let mut written = HashSet::new();
                for c in cases {
                    for t in c.tests() {
                        if self.check_indices_in_expr(t, state).has_any() {
                            self.ok = false;
                            return;
                        }
                    }
                    visit_local_writes_stmts(c.body(), |ident, _, _| {
                        written.insert(ident.to_owned());
                    });
                    let mut c_state = state.clone();
                    self.cond_depth += 1;
                    self.verify_stmts(c.body(), &mut c_state);
                    self.cond_depth -= 1;
                }
                for w in &written {
                    if self.promoted_local != Some(w.as_str()) {
                        state.remove(w);
                    }
                }
            }
            Stmt::Let(dst, None) => {
                if self.promoted_local == Some(dst.as_str()) {
                    self.ok = false;
                    return;
                }
                state.remove(dst);
            }
            Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
            Stmt::FunctionDecl { .. } | Stmt::TryCatch { .. } => {
                self.ok = false;
            }
        }
    }

    fn verify_stmts(&mut self, stmts: &[Stmt], state: &mut FlowNumState) {
        for stmt in stmts {
            if !self.ok {
                return;
            }
            let stmt_id = self.next_stmt_id;
            self.next_stmt_id += 1;
            self.verify_stmt(stmt, stmt_id, state);
        }
    }
}

struct CandidateFlowInput<'a> {
    cond_opt: Option<&'a Expr>,
    body: &'a [Stmt],
    obj: &'a str,
    prop: &'a str,
    promoted_local: Option<&'a str>,
    local_names: &'a HashSet<String>,
    has_cond_calls: bool,
    fresh_unaliased: bool,
    in_try_depth: u32,
    initial_state: FlowNumState,
}

fn verify_candidate_flow(input: CandidateFlowInput<'_>) -> Option<CounterSpillPlan> {
    let mut verifier = CandidateFlowVerifier {
        obj: input.obj,
        prop: input.prop,
        promoted_local: input.promoted_local,
        local_names: input.local_names,
        has_cond_calls: input.has_cond_calls,
        fresh_unaliased: input.fresh_unaliased,
        in_try_depth: input.in_try_depth,
        next_stmt_id: 0,
        cond_depth: 0,
        ok: true,
        plan: CounterSpillPlan::default(),
    };
    let mut state = input.initial_state;
    if let Some(c) = input.cond_opt {
        if verifier.check_indices_in_expr(c, &state).has_any() {
            return None;
        }
    }
    verifier.verify_stmts(input.body, &mut state);
    verifier.ok.then_some(verifier.plan)
}

fn expr_has_panic_call(expr: &Expr) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, s: &Stmt) {
            if !self.hit && !matches!(s, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, _) = e {
                if is_panic_callee(callee) {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    let mut s = Scan { hit: false };
    s.visit_expr(expr);
    s.hit
}

fn stmt_has_panic_call(stmt: &Stmt) -> bool {
    struct Scan {
        hit: bool,
    }
    impl Visit for Scan {
        fn visit_stmt(&mut self, s: &Stmt) {
            if !self.hit && !matches!(s, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &Expr) {
            if self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, _) = e {
                if is_panic_callee(callee) {
                    self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    let mut s = Scan { hit: false };
    s.visit_stmt(stmt);
    s.hit
}

fn rewrite_promoted_counters_in_expr(
    expr: &mut Expr,
    promoted: &BTreeMap<(String, String), PromotedCounter>,
) {
    struct Repl<'a> {
        promoted: &'a BTreeMap<(String, String), PromotedCounter>,
    }
    impl VisitMut for Repl<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Member { object, prop } = target {
                if let Expr::Ident(id) = object.as_ref() {
                    if let Some(pc) = self.promoted.get(&(id.clone(), prop.as_str().to_owned())) {
                        *target = AssignTarget::ident(pc.local.clone());
                        return;
                    }
                }
            }
            jsast::walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Member(obj, prop) = expr {
                if let Expr::Ident(id) = obj.as_ref() {
                    if let Some(pc) = self.promoted.get(&(id.clone(), prop.clone())) {
                        *expr = jsast::id(&pc.local);
                        return;
                    }
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    Repl { promoted }.visit_expr_mut(expr);
}

fn rewrite_promoted_counters_in_stmts(
    stmts: &mut Vec<Stmt>,
    promoted: &BTreeMap<(String, String), PromotedCounter>,
    inner_labels: &mut Vec<String>,
    in_try_depth: u32,
    next_stmt_id: &mut usize,
) {
    let make_writeback = |(obj, prop): &(String, String), local: &str| -> Stmt {
        jsast::assign_stmt(
            AssignTarget::Member {
                object: Box::new(jsast::id(obj)),
                prop: jsast::PropName::from_str_checked(prop)
                    .expect("validated safe scalar counter prop"),
            },
            jsast::id(local),
        )
    };
    let make_reload = |(obj, prop): &(String, String), local: &str| -> Stmt {
        jsast::assign_stmt(
            AssignTarget::ident(local),
            jsast::member(jsast::id(obj), prop.clone()),
        )
    };

    let old = std::mem::take(stmts);
    stmts.reserve(old.len());
    for mut stmt in old {
        let stmt_id = *next_stmt_id;
        *next_stmt_id += 1;
        let is_control_exit = match &stmt {
            Stmt::Return(_) => true,
            Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) => !inner_labels.contains(lbl),
            _ => false,
        };
        let is_throw_or_panic = match &stmt {
            Stmt::Throw(_) => true,
            Stmt::ExprStmt(_) | Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) => {
                stmt_has_panic_call(&stmt)
            }
            _ => false,
        };
        let spill_before_stmts: Vec<Stmt> = promoted
            .iter()
            .filter(|(_, pc)| {
                let throw_wb = is_throw_or_panic && (!pc.fresh_unaliased || in_try_depth > 0);
                is_control_exit
                    || throw_wb
                    || pc.plan.spill_before.contains(&stmt_id)
                    || pc.plan.if_cond_spill_reload.contains(&stmt_id)
            })
            .map(|(k, pc)| make_writeback(k, &pc.local))
            .collect();
        let if_cond_reloads: Vec<Stmt> = promoted
            .iter()
            .filter(|(_, pc)| pc.plan.if_cond_spill_reload.contains(&stmt_id))
            .map(|(k, pc)| make_reload(k, &pc.local))
            .collect();
        let spill_after_stmts: Vec<Stmt> = promoted
            .iter()
            .filter(|(_, pc)| pc.plan.spill_after.contains(&stmt_id))
            .map(|(k, pc)| make_writeback(k, &pc.local))
            .collect();
        let reload_after_stmts: Vec<Stmt> = promoted
            .iter()
            .filter(|(_, pc)| pc.plan.reload_after.contains(&stmt_id))
            .map(|(k, pc)| make_reload(k, &pc.local))
            .collect();
        match &mut stmt {
            Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Const(_, e) => {
                rewrite_promoted_counters_in_expr(e, promoted);
            }
            Stmt::Let(_, Some(e)) | Stmt::Return(Some(e)) => {
                rewrite_promoted_counters_in_expr(e, promoted);
            }
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        rewrite_promoted_counters_in_expr(e, promoted);
                    }
                }
            }
            Stmt::If(c, tb, eb) => {
                rewrite_promoted_counters_in_expr(c, promoted);
                rewrite_promoted_counters_in_stmts(
                    tb,
                    promoted,
                    inner_labels,
                    in_try_depth,
                    next_stmt_id,
                );
                if let Some(e) = eb {
                    rewrite_promoted_counters_in_stmts(
                        e,
                        promoted,
                        inner_labels,
                        in_try_depth,
                        next_stmt_id,
                    );
                }
                if !if_cond_reloads.is_empty() {
                    tb.splice(0..0, if_cond_reloads.clone());
                    if let Some(e) = eb {
                        e.splice(0..0, if_cond_reloads);
                    } else {
                        *eb = Some(if_cond_reloads);
                    }
                }
            }
            Stmt::While(c, b) => {
                rewrite_promoted_counters_in_expr(c, promoted);
                rewrite_promoted_counters_in_stmts(
                    b,
                    promoted,
                    inner_labels,
                    in_try_depth,
                    next_stmt_id,
                );
            }
            Stmt::LoopForever(b) | Stmt::Block(b) => {
                rewrite_promoted_counters_in_stmts(
                    b,
                    promoted,
                    inner_labels,
                    in_try_depth,
                    next_stmt_id,
                );
            }
            Stmt::Labeled(lbl, inner) => {
                inner_labels.push(lbl.clone());
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                rewrite_promoted_counters_in_stmts(
                    &mut tmp,
                    promoted,
                    inner_labels,
                    in_try_depth,
                    next_stmt_id,
                );
                inner_labels.pop();
                if tmp.len() == 1 {
                    **inner = tmp.pop().expect("single inner");
                } else {
                    **inner = Stmt::Block(tmp);
                }
            }
            Stmt::Switch(d, cases) => {
                rewrite_promoted_counters_in_expr(d, promoted);
                for case in cases {
                    for t in case.tests_mut() {
                        rewrite_promoted_counters_in_expr(t, promoted);
                    }
                    rewrite_promoted_counters_in_stmts(
                        case.body_mut(),
                        promoted,
                        inner_labels,
                        in_try_depth,
                        next_stmt_id,
                    );
                }
            }
            _ => {}
        }
        stmts.extend(spill_before_stmts);
        stmts.push(stmt);
        stmts.extend(spill_after_stmts);
        stmts.extend(reload_after_stmts);
    }
}

fn collect_entry_non_null_in_loop(cond: Option<&Expr>, body: &[Stmt], out: &mut HashSet<String>) {
    if let Some(c) = cond {
        UncondPropVisitor {
            bases: out,
            nested: None,
        }
        .visit_expr(c);
        return;
    }
    for stmt in body {
        match stmt {
            Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(e) | Stmt::Const(_, e) | Stmt::Let(_, Some(e)) => {
                UncondPropVisitor {
                    bases: out,
                    nested: None,
                }
                .visit_expr(e);
                if expr_has_non_panic_call(e) {
                    break;
                }
            }
            Stmt::If(c, _, _) => {
                UncondPropVisitor {
                    bases: out,
                    nested: None,
                }
                .visit_expr(c);
                break;
            }
            _ => break,
        }
    }
}

/// Returns `(pre_len, post_len, promoted_keys)` after promoting scalar counters on `stmts[idx]`.
fn try_promote_scalar_counters_at(
    stmts: &mut Vec<Stmt>,
    idx: usize,
    pre_facts: &PreLoopFacts,
    bracketed_promoted: &HashSet<(String, String)>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    closure_or_shadowed: &HashSet<String>,
) -> (usize, usize, Vec<(String, String)>) {
    let (self_label, cond_opt, body_ref) = match &stmts[idx] {
        Stmt::While(c, b) => (None, Some(c), b),
        Stmt::LoopForever(b) => (None, None, b),
        Stmt::Labeled(lbl, inner) => match inner.as_ref() {
            Stmt::While(c, b) => (Some(lbl.clone()), Some(c), b),
            Stmt::LoopForever(b) => (Some(lbl.clone()), None, b),
            _ => return (0, 0, Vec::new()),
        },
        _ => return (0, 0, Vec::new()),
    };
    if body_ref.is_empty() {
        return (0, 0, Vec::new());
    }
    let mut scan = CounterLoopScan {
        local_names,
        flags: CounterScanFlags::default(),
        cond_depth: 0,
        escaped_idents: HashSet::new(),
        cond_call_arg_idents: HashSet::new(),
        standalone_writes: BTreeMap::new(),
        ident_prop_reads: BTreeMap::new(),
        non_spill_reads: HashSet::new(),
        spill_read_locals: BTreeMap::new(),
        all_prop_bases: BTreeMap::new(),
        bad_props: HashSet::new(),
        props_read_after_call: HashSet::new(),
    };
    if let Some(c) = cond_opt {
        if expr_has_non_panic_call(c) || expr_has_panic_call(c) {
            return (0, 0, Vec::new());
        }
        scan.scan_top_expr(c, false);
    }
    for s in body_ref {
        scan.scan_stmt(s);
    }
    if scan.aborted() || scan.standalone_writes.is_empty() {
        return (0, 0, Vec::new());
    }

    let mut assigned_in_loop: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body_ref, |ident, _, _| {
        assigned_in_loop.insert(ident.to_owned());
    });
    let mut entry_non_null = pre_facts.non_null.clone();
    collect_entry_non_null_in_loop(cond_opt, body_ref, &mut entry_non_null);

    let loop_strict_num =
        compute_loop_carried_strict_num(cond_opt, body_ref, &pre_facts.strict_num, local_names);
    let loop_safe_prefix: HashSet<String> = pre_facts
        .safe_prefix_num
        .iter()
        .filter(|id| !assigned_in_loop.contains(*id))
        .cloned()
        .collect();
    let loop_safe_suffix: HashSet<String> = pre_facts
        .safe_suffix_num
        .iter()
        .filter(|id| !assigned_in_loop.contains(*id))
        .cloned()
        .collect();
    let base_flow_state = FlowNumState {
        cur_num: loop_strict_num.clone(),
        strict_num: loop_strict_num,
        safe_prefix: loop_safe_prefix.clone(),
        safe_suffix: loop_safe_suffix.clone(),
        cur_safe_prefix: loop_safe_prefix,
        cur_safe_suffix: loop_safe_suffix,
    };

    let mut to_promote: Vec<((String, String), bool, CounterSpillPlan)> = Vec::new();
    for ((obj, prop), write_rhss) in &scan.standalone_writes {
        if to_promote.len() >= 4 {
            break;
        }
        let key = (obj.clone(), prop.clone());
        if pre_facts.already_promoted.contains(&key) || bracketed_promoted.contains(&key) {
            continue;
        }
        if !local_names.contains(obj)
            || closure_or_shadowed.contains(obj)
            || assigned_in_loop.contains(obj)
            || scan.escaped_idents.contains(obj)
            || !entry_non_null.contains(obj)
            || !is_safe_scalar_counter_prop(prop)
            || scan.bad_props.contains(&key)
            || scan.props_read_after_call.contains(prop)
        {
            continue;
        }
        // Reject pure spill/reload artifacts from an earlier counter promotion pass (every write
        // is `obj.prop = $lp_*`, or every write is `obj.prop = v` and every read is `v = obj.prop`
        // for the same local `v` with zero non-spill reads).
        let all_writes_from_lp = write_rhss
            .iter()
            .all(|rhs| matches!(rhs, Expr::Ident(id) if id.starts_with("$lp_")));
        if all_writes_from_lp {
            continue;
        }
        if !scan.non_spill_reads.contains(&key) {
            let single_write_local = match write_rhss.first() {
                Some(Expr::Ident(first_id))
                    if write_rhss
                        .iter()
                        .all(|rhs| matches!(rhs, Expr::Ident(id) if id == first_id)) =>
                {
                    Some(first_id.as_str())
                }
                _ => None,
            };
            if let Some(v) = single_write_local {
                let reads_only_reload_v = scan
                    .spill_read_locals
                    .get(&key)
                    .is_none_or(|dsts| dsts.iter().all(|d| d == v));
                if reads_only_reload_v {
                    continue;
                }
            }
        }
        let reads = scan.ident_prop_reads.get(&key).copied().unwrap_or(0);
        if reads + write_rhss.len() < 2 {
            continue;
        }
        // Fail closed if ANY other receiver accesses `.prop` or `["prop"]`.
        let only_this_base = scan
            .all_prop_bases
            .get(prop)
            .is_some_and(|bases| bases.len() == 1 && bases[0].as_deref() == Some(obj.as_str()));
        if !only_this_base {
            continue;
        }
        let fresh_unaliased =
            pre_facts.fresh_plain_objs.contains(obj) && !scan.cond_call_arg_idents.contains(obj);
        let Some(candidate_plan) = verify_candidate_flow(CandidateFlowInput {
            cond_opt,
            body: body_ref,
            obj,
            prop,
            promoted_local: None,
            local_names,
            has_cond_calls: scan.has_cond_calls(),
            fresh_unaliased,
            in_try_depth: pre_facts.in_try_depth,
            initial_state: base_flow_state.clone(),
        }) else {
            continue;
        };
        to_promote.push((key, fresh_unaliased, candidate_plan));
    }

    if to_promote.is_empty() {
        return (0, 0, Vec::new());
    }

    drop(scan);
    let mut promoted: BTreeMap<(String, String), PromotedCounter> = BTreeMap::new();
    let mut promoted_keys: Vec<(String, String)> = Vec::with_capacity(to_promote.len());
    for (key, fresh_unaliased, plan) in to_promote {
        let local = alloc_fresh_local(local_names, extra_decls, "$lp_");
        promoted_keys.push(key.clone());
        promoted.insert(
            key,
            PromotedCounter {
                local,
                fresh_unaliased,
                plan,
            },
        );
    }

    let mut inner_labels = Vec::new();
    if let Some(lbl) = self_label {
        inner_labels.push(lbl);
    }
    let mut next_stmt_id = 0usize;
    match &mut stmts[idx] {
        Stmt::While(c, b) => {
            rewrite_promoted_counters_in_expr(c, &promoted);
            rewrite_promoted_counters_in_stmts(
                b,
                &promoted,
                &mut inner_labels,
                pre_facts.in_try_depth,
                &mut next_stmt_id,
            );
        }
        Stmt::LoopForever(b) => {
            rewrite_promoted_counters_in_stmts(
                b,
                &promoted,
                &mut inner_labels,
                pre_facts.in_try_depth,
                &mut next_stmt_id,
            );
        }
        Stmt::Labeled(_, inner) => match inner.as_mut() {
            Stmt::While(c, b) => {
                rewrite_promoted_counters_in_expr(c, &promoted);
                rewrite_promoted_counters_in_stmts(
                    b,
                    &promoted,
                    &mut inner_labels,
                    pre_facts.in_try_depth,
                    &mut next_stmt_id,
                );
            }
            Stmt::LoopForever(b) => {
                rewrite_promoted_counters_in_stmts(
                    b,
                    &promoted,
                    &mut inner_labels,
                    pre_facts.in_try_depth,
                    &mut next_stmt_id,
                );
            }
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }

    let pre_loads: Vec<Stmt> = promoted
        .iter()
        .map(|((obj, prop), pc)| {
            jsast::assign_stmt(
                AssignTarget::ident(&pc.local),
                jsast::member(jsast::id(obj), prop.clone()),
            )
        })
        .collect();
    let post_stores: Vec<Stmt> = promoted
        .iter()
        .map(|((obj, prop), pc)| {
            jsast::assign_stmt(
                AssignTarget::Member {
                    object: Box::new(jsast::id(obj)),
                    prop: jsast::PropName::from_str_checked(prop)
                        .expect("validated safe scalar counter prop"),
                },
                jsast::id(&pc.local),
            )
        })
        .collect();
    let pre_len = pre_loads.len();
    let post_len = post_stores.len();
    stmts.splice(idx..idx, pre_loads);
    let after_loop = idx + pre_len + 1;
    stmts.splice(after_loop..after_loop, post_stores);
    (pre_len, post_len, promoted_keys)
}

fn is_counter_writeback_stmt(stmt: &Stmt, obj: &str, prop: &str, local: &str) -> bool {
    matches!(
        stmt,
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop: p }, rhs))
            if matches!(object.as_ref(), Expr::Ident(o) if o == obj)
                && p.as_str() == prop
                && matches!(rhs.as_ref(), Expr::Ident(r) if r == local)
    )
}

fn is_any_simple_prop_writeback(stmt: &Stmt) -> Option<(&str, &str, &str)> {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Member { object, prop }, rhs)) = stmt else {
        return None;
    };
    let (Expr::Ident(o), Expr::Ident(r)) = (object.as_ref(), rhs.as_ref()) else {
        return None;
    };
    Some((o.as_str(), prop.as_str(), r.as_str()))
}

fn stmt_is_loop_bypass_exit(stmt: &Stmt, inner_labels: &[String], require_throw_wb: bool) -> bool {
    match stmt {
        Stmt::Return(_) => true,
        Stmt::Break(Some(lbl)) | Stmt::Continue(Some(lbl)) => !inner_labels.contains(lbl),
        Stmt::Throw(_) => require_throw_wb,
        Stmt::ExprStmt(_) | Stmt::Let(..) | Stmt::Lets(..) | Stmt::Const(..) => {
            require_throw_wb && stmt_has_panic_call(stmt)
        }
        _ => false,
    }
}

fn is_exit_guarding_spill(
    stmts: &[Stmt],
    idx: usize,
    inner_labels: &[String],
    obj: &str,
    prop: &str,
    local: &str,
) -> bool {
    for next in &stmts[idx + 1..] {
        if is_meta_stmt(next) {
            continue;
        }
        if let Some((o2, p2, l2)) = is_any_simple_prop_writeback(next) {
            if o2 != local && l2 != obj && !(o2 == obj && p2 == prop) {
                continue;
            }
        }
        return stmt_is_loop_bypass_exit(next, inner_labels, true);
    }
    false
}

fn has_immediately_preceding_writeback(
    stmts: &[Stmt],
    idx: usize,
    obj: &str,
    prop: &str,
    local: &str,
) -> bool {
    for prev in stmts[..idx].iter().rev() {
        if is_meta_stmt(prev) {
            continue;
        }
        if is_counter_writeback_stmt(prev, obj, prop, local) {
            return true;
        }
        if let Some((o2, p2, l2)) = is_any_simple_prop_writeback(prev) {
            if o2 != local && l2 != obj && !(o2 == obj && p2 == prop) {
                continue;
            }
        }
        return false;
    }
    false
}

/// Checks that every loop-bypassing exit inside `stmts` already has an immediately preceding
/// `obj.prop = local` writeback (fail closed if any exit could rely on an earlier interior spill)
/// and counts how many non-exit `obj.prop = local` spills are prunable.
fn audit_bracketed_spills_in_stmts(
    stmts: &[Stmt],
    obj: &str,
    prop: &str,
    local: &str,
    inner_labels: &mut Vec<String>,
    require_throw_wb: bool,
    prunable_count: &mut usize,
) -> bool {
    for (idx, stmt) in stmts.iter().enumerate() {
        if is_counter_writeback_stmt(stmt, obj, prop, local) {
            if !is_exit_guarding_spill(stmts, idx, inner_labels, obj, prop, local) {
                *prunable_count += 1;
            }
            continue;
        }
        if stmt_is_loop_bypass_exit(stmt, inner_labels, require_throw_wb)
            && !has_immediately_preceding_writeback(stmts, idx, obj, prop, local)
        {
            return false;
        }
        match stmt {
            Stmt::If(_, tb, eb) => {
                if !audit_bracketed_spills_in_stmts(
                    tb,
                    obj,
                    prop,
                    local,
                    inner_labels,
                    require_throw_wb,
                    prunable_count,
                ) {
                    return false;
                }
                if let Some(e) = eb {
                    if !audit_bracketed_spills_in_stmts(
                        e,
                        obj,
                        prop,
                        local,
                        inner_labels,
                        require_throw_wb,
                        prunable_count,
                    ) {
                        return false;
                    }
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                if !audit_bracketed_spills_in_stmts(
                    b,
                    obj,
                    prop,
                    local,
                    inner_labels,
                    require_throw_wb,
                    prunable_count,
                ) {
                    return false;
                }
            }
            Stmt::Labeled(lbl, inner) => {
                inner_labels.push(lbl.clone());
                let ok = audit_bracketed_spills_in_stmts(
                    std::slice::from_ref(inner.as_ref()),
                    obj,
                    prop,
                    local,
                    inner_labels,
                    require_throw_wb,
                    prunable_count,
                );
                inner_labels.pop();
                if !ok {
                    return false;
                }
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    if !audit_bracketed_spills_in_stmts(
                        c.body(),
                        obj,
                        prop,
                        local,
                        inner_labels,
                        require_throw_wb,
                        prunable_count,
                    ) {
                        return false;
                    }
                }
            }
            _ => {}
        }
    }
    true
}

fn remove_redundant_spills_in_stmts(
    stmts: &mut Vec<Stmt>,
    targets: &[(String, String, String)],
    inner_labels: &mut Vec<String>,
) -> bool {
    let mut changed = false;
    let mut keep = vec![true; stmts.len()];
    for idx in 0..stmts.len() {
        for (obj, prop, local) in targets {
            if is_counter_writeback_stmt(&stmts[idx], obj, prop, local)
                && !is_exit_guarding_spill(stmts, idx, inner_labels, obj, prop, local)
            {
                keep[idx] = false;
                changed = true;
                break;
            }
        }
    }
    if changed {
        let mut k = 0usize;
        stmts.retain(|_| {
            let k_keep = keep[k];
            k += 1;
            k_keep
        });
    }
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::If(_, tb, eb) => {
                changed |= remove_redundant_spills_in_stmts(tb, targets, inner_labels);
                if let Some(e) = eb {
                    changed |= remove_redundant_spills_in_stmts(e, targets, inner_labels);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                changed |= remove_redundant_spills_in_stmts(b, targets, inner_labels);
            }
            Stmt::Labeled(lbl, inner) => {
                inner_labels.push(lbl.clone());
                let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                changed |= remove_redundant_spills_in_stmts(&mut tmp, targets, inner_labels);
                inner_labels.pop();
                if tmp.len() == 1 {
                    **inner = tmp.pop().expect("single inner");
                } else {
                    **inner = Stmt::Block(tmp);
                }
            }
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |=
                        remove_redundant_spills_in_stmts(c.body_mut(), targets, inner_labels);
                }
            }
            _ => {}
        }
    }
    changed
}

/// Prunes now-redundant mid-loop `obj.prop = local` spills inside a loop already bracketed by
/// `local = obj.prop; <loop> obj.prop = local;` (for example, when post-LICM nullable slot
/// elision removed the only unsafe dynamic index `g.$b[g.$o]` that had forced an interior spill).
///
/// Fails closed if the loop contains any disallowed call, any read of `obj.prop`, any other
/// access to `.prop`, any escape/write of `obj`, any uncovered exit, or any remaining
/// [`CandidateFlowVerifier`] hazard.
fn prune_redundant_bracketed_counter_spills_at(
    loop_stmt: &mut Stmt,
    bindings: &[(String, String, String)],
    pre_facts: &PreLoopFacts,
    local_names: &HashSet<String>,
    closure_or_shadowed: &HashSet<String>,
) -> bool {
    if bindings.is_empty() {
        return false;
    }
    let (self_label, cond_opt, body_ref) = match &*loop_stmt {
        Stmt::While(c, b) => (None, Some(c), b),
        Stmt::LoopForever(b) => (None, None, b),
        Stmt::Labeled(lbl, inner) => match inner.as_ref() {
            Stmt::While(c, b) => (Some(lbl.clone()), Some(c), b),
            Stmt::LoopForever(b) => (Some(lbl.clone()), None, b),
            _ => return false,
        },
        _ => return false,
    };
    if body_ref.is_empty() {
        return false;
    }
    let mut scan = CounterLoopScan {
        local_names,
        flags: CounterScanFlags::default(),
        cond_depth: 0,
        escaped_idents: HashSet::new(),
        cond_call_arg_idents: HashSet::new(),
        standalone_writes: BTreeMap::new(),
        ident_prop_reads: BTreeMap::new(),
        non_spill_reads: HashSet::new(),
        spill_read_locals: BTreeMap::new(),
        all_prop_bases: BTreeMap::new(),
        bad_props: HashSet::new(),
        props_read_after_call: HashSet::new(),
    };
    if let Some(c) = cond_opt {
        if expr_has_non_panic_call(c) || expr_has_panic_call(c) {
            return false;
        }
        scan.scan_top_expr(c, false);
    }
    for s in body_ref {
        scan.scan_stmt(s);
    }
    if scan.aborted() || scan.has_cond_calls() || scan.standalone_writes.is_empty() {
        return false;
    }

    let mut assigned_in_loop: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body_ref, |ident, _, _| {
        assigned_in_loop.insert(ident.to_owned());
    });
    let loop_strict_num =
        compute_loop_carried_strict_num(cond_opt, body_ref, &pre_facts.strict_num, local_names);
    let loop_safe_prefix: HashSet<String> = pre_facts
        .safe_prefix_num
        .iter()
        .filter(|id| !assigned_in_loop.contains(*id))
        .cloned()
        .collect();
    let loop_safe_suffix: HashSet<String> = pre_facts
        .safe_suffix_num
        .iter()
        .filter(|id| !assigned_in_loop.contains(*id))
        .cloned()
        .collect();
    let base_flow_state = FlowNumState {
        cur_num: loop_strict_num.clone(),
        strict_num: loop_strict_num,
        safe_prefix: loop_safe_prefix.clone(),
        safe_suffix: loop_safe_suffix.clone(),
        cur_safe_prefix: loop_safe_prefix,
        cur_safe_suffix: loop_safe_suffix,
    };

    let mut to_prune: Vec<(String, String, String)> = Vec::new();
    for (obj, prop, local) in bindings {
        if obj == local
            || !local_names.contains(obj)
            || !local_names.contains(local)
            || closure_or_shadowed.contains(obj)
            || closure_or_shadowed.contains(local)
            || assigned_in_loop.contains(obj)
            || scan.escaped_idents.contains(obj)
            || !is_safe_scalar_counter_prop(prop)
        {
            continue;
        }
        let key = (obj.clone(), prop.clone());
        if scan.bad_props.contains(&key)
            || scan.ident_prop_reads.get(&key).copied().unwrap_or(0) != 0
        {
            continue;
        }
        let Some(write_rhss) = scan.standalone_writes.get(&key) else {
            continue;
        };
        if write_rhss.is_empty()
            || !write_rhss
                .iter()
                .all(|rhs| matches!(rhs, Expr::Ident(id) if id == local))
        {
            continue;
        }
        let only_this_base = scan
            .all_prop_bases
            .get(prop)
            .is_some_and(|bases| bases.len() == 1 && bases[0].as_deref() == Some(obj.as_str()));
        if !only_this_base {
            continue;
        }
        let fresh_unaliased =
            pre_facts.fresh_plain_objs.contains(obj) && !scan.cond_call_arg_idents.contains(obj);
        let require_throw_wb = !fresh_unaliased || pre_facts.in_try_depth > 0;
        let mut inner_labels = Vec::new();
        if let Some(lbl) = &self_label {
            inner_labels.push(lbl.clone());
        }
        let mut prunable_count = 0usize;
        if !audit_bracketed_spills_in_stmts(
            body_ref,
            obj,
            prop,
            local,
            &mut inner_labels,
            require_throw_wb,
            &mut prunable_count,
        ) || prunable_count == 0
        {
            continue;
        }
        let mut init_state = base_flow_state.clone();
        init_state.cur_num.insert(local.clone());
        let Some(plan) = verify_candidate_flow(CandidateFlowInput {
            cond_opt,
            body: body_ref,
            obj,
            prop,
            promoted_local: Some(local.as_str()),
            local_names,
            has_cond_calls: false,
            fresh_unaliased,
            in_try_depth: pre_facts.in_try_depth,
            initial_state: init_state,
        }) else {
            continue;
        };
        if plan.spill_before.is_empty()
            && plan.spill_after.is_empty()
            && plan.reload_after.is_empty()
            && plan.if_cond_spill_reload.is_empty()
        {
            to_prune.push((obj.clone(), prop.clone(), local.clone()));
        }
    }

    if to_prune.is_empty() {
        return false;
    }

    drop(scan);
    let mut inner_labels = Vec::new();
    if let Some(lbl) = self_label {
        inner_labels.push(lbl);
    }
    match loop_stmt {
        Stmt::While(_, b) | Stmt::LoopForever(b) => {
            remove_redundant_spills_in_stmts(b, &to_prune, &mut inner_labels)
        }
        Stmt::Labeled(_, inner) => match inner.as_mut() {
            Stmt::While(_, b) | Stmt::LoopForever(b) => {
                remove_redundant_spills_in_stmts(b, &to_prune, &mut inner_labels)
            }
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

struct LoopBodyPromoteMeta {
    bracketed: HashSet<(String, String)>,
    promoted_here: Vec<(String, String)>,
    post_len_after_loop: usize,
}

enum CounterPassMode<'a> {
    PromoteAndPrune {
        local_names: &'a mut HashSet<String>,
        extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    },
    PruneSpillsOnly {
        local_names: &'a HashSet<String>,
    },
}

impl CounterPassMode<'_> {
    #[inline]
    fn local_names(&self) -> &HashSet<String> {
        match self {
            Self::PromoteAndPrune { local_names, .. } => local_names,
            Self::PruneSpillsOnly { local_names } => local_names,
        }
    }
}

/// Bottom-up effect summary collected across loop-containing `If` subtrees so enclosing `PreLoopFacts`
/// updates run once per statement in O(N) instead of O(D^2) on chained `if / else if`.
struct SubtreeEffects {
    written: HashSet<String>,
    surviving_fresh: HashSet<String>,
}

struct CounterFlow<'a> {
    facts: &'a mut PreLoopFacts,
    effects_out: Option<&'a mut SubtreeEffects>,
    need_facts_after: bool,
}

struct LoopBodyCtx {
    body_block_id: usize,
    loop_changed: bool,
    is_labeled: bool,
}

struct CounterPromoteCx<'a> {
    mode: CounterPassMode<'a>,
    closure_or_shadowed: &'a HashSet<String>,
    changed: bool,
}

impl CounterPromoteCx<'_> {
    fn step_loop_free_stmt(
        &self,
        stmt: &Stmt,
        facts: &mut PreLoopFacts,
        effects_out: &mut Option<&mut SubtreeEffects>,
    ) {
        let local_names = self.mode.local_names();
        match stmt {
            Stmt::FunctionDecl { .. } => {
                if let Some(eff) = effects_out.as_deref_mut() {
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut eff.written,
                        WriteScanMode::ALL,
                    );
                }
            }
            Stmt::Block(b) => {
                self.step_loop_free_stmts(b, facts, effects_out);
            }
            Stmt::If(c, tb, eb) => {
                UncondPropVisitor {
                    bases: &mut facts.non_null,
                    nested: None,
                }
                .visit_expr(c);
                prune_escaped_plain_objs_expr(c, &mut facts.fresh_plain_objs);
                prune_escaped_plain_objs_stmts(tb, &mut facts.fresh_plain_objs);
                if let Some(e) = eb {
                    prune_escaped_plain_objs_stmts(e, &mut facts.fresh_plain_objs);
                }
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_expr(c, &mut eff.surviving_fresh);
                    prune_escaped_plain_objs_stmts(tb, &mut eff.surviving_fresh);
                    if let Some(e) = eb {
                        prune_escaped_plain_objs_stmts(e, &mut eff.surviving_fresh);
                    }
                }
                let mut written = HashSet::new();
                collect_written_idents_expr(c, &mut written);
                collect_written_idents_stmts_with(tb, &mut written, WriteScanMode::ALL);
                if let Some(e) = eb {
                    collect_written_idents_stmts_with(e, &mut written, WriteScanMode::ALL);
                }
                for w in &written {
                    facts.kill_ident(w);
                }
                if let Some(eff) = effects_out.as_deref_mut() {
                    eff.written.extend(written);
                }
            }
            Stmt::Switch(..) | Stmt::TryCatch { .. } | Stmt::Labeled(..) => {
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_stmts(
                        std::slice::from_ref(stmt),
                        &mut eff.surviving_fresh,
                    );
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut eff.written,
                        WriteScanMode::ALL,
                    );
                }
                facts.clear_flow();
            }
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                record_pre_loop_binding(dst, rhs, facts, local_names, self.closure_or_shadowed);
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_expr(rhs, &mut eff.surviving_fresh);
                    eff.written.insert(dst.clone());
                    collect_written_idents_expr(rhs, &mut eff.written);
                }
            }
            Stmt::Const(dst, rhs) => {
                record_pre_loop_binding(dst, rhs, facts, local_names, self.closure_or_shadowed);
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_expr(rhs, &mut eff.surviving_fresh);
                    eff.written.insert(dst.clone());
                    collect_written_idents_expr(rhs, &mut eff.written);
                }
            }
            Stmt::ExprStmt(e) => {
                UncondPropVisitor {
                    bases: &mut facts.non_null,
                    nested: None,
                }
                .visit_expr(e);
                prune_escaped_plain_objs_expr(e, &mut facts.fresh_plain_objs);
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_expr(e, &mut eff.surviving_fresh);
                }
                let mut written = HashSet::new();
                collect_written_idents_expr(e, &mut written);
                for w in &written {
                    facts.kill_ident(w);
                }
                if let Some(eff) = effects_out.as_deref_mut() {
                    eff.written.extend(written);
                }
            }
            Stmt::Let(n, init) => {
                if let Some(e) = init {
                    record_pre_loop_binding(n, e, facts, local_names, self.closure_or_shadowed);
                    if let Some(eff) = effects_out.as_deref_mut() {
                        prune_escaped_plain_objs_expr(e, &mut eff.surviving_fresh);
                        eff.written.insert(n.clone());
                        collect_written_idents_expr(e, &mut eff.written);
                    }
                } else {
                    facts.kill_ident(n);
                    if let Some(eff) = effects_out.as_deref_mut() {
                        eff.written.insert(n.clone());
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(e) = init {
                        record_pre_loop_binding(n, e, facts, local_names, self.closure_or_shadowed);
                        if let Some(eff) = effects_out.as_deref_mut() {
                            prune_escaped_plain_objs_expr(e, &mut eff.surviving_fresh);
                            eff.written.insert(n.clone());
                            collect_written_idents_expr(e, &mut eff.written);
                        }
                    } else {
                        facts.kill_ident(n);
                        if let Some(eff) = effects_out.as_deref_mut() {
                            eff.written.insert(n.clone());
                        }
                    }
                }
            }
            _ => {
                if let Some(eff) = effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_stmts(
                        std::slice::from_ref(stmt),
                        &mut eff.surviving_fresh,
                    );
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(stmt),
                        &mut eff.written,
                        WriteScanMode::ALL,
                    );
                }
            }
        }
    }

    fn step_loop_free_stmts(
        &self,
        stmts: &[Stmt],
        facts: &mut PreLoopFacts,
        effects_out: &mut Option<&mut SubtreeEffects>,
    ) {
        for stmt in stmts {
            self.step_loop_free_stmt(stmt, facts, effects_out);
        }
    }

    fn promote_or_prune_loop_at(
        &mut self,
        stmts: &mut Vec<Stmt>,
        i: &mut usize,
        facts: &PreLoopFacts,
    ) -> (bool, LoopBodyPromoteMeta) {
        let bracketed = collect_bracketed_promoted_bindings(stmts, *i);
        let mut loop_changed = prune_redundant_bracketed_counter_spills_at(
            &mut stmts[*i],
            &bracketed.bindings,
            facts,
            self.mode.local_names(),
            self.closure_or_shadowed,
        );
        let (pre_len, post_len, promoted_keys) = match &mut self.mode {
            CounterPassMode::PromoteAndPrune {
                local_names,
                extra_decls,
            } => try_promote_scalar_counters_at(
                stmts,
                *i,
                facts,
                &bracketed.pairs,
                local_names,
                extra_decls,
                self.closure_or_shadowed,
            ),
            CounterPassMode::PruneSpillsOnly { .. } => (0, 0, Vec::new()),
        };
        if pre_len + post_len > 0 {
            loop_changed = true;
            *i += pre_len;
        }
        self.changed |= loop_changed;
        (
            loop_changed,
            LoopBodyPromoteMeta {
                bracketed: bracketed.pairs,
                promoted_here: promoted_keys,
                post_len_after_loop: post_len,
            },
        )
    }

    fn visit_loop_body(
        &mut self,
        cond: Option<&Expr>,
        body: &mut Vec<Stmt>,
        tree: &LoopTree,
        ctx: LoopBodyCtx,
        meta: LoopBodyPromoteMeta,
        mut flow: CounterFlow<'_>,
    ) {
        let body_has_loop = tree.block_has(ctx.body_block_id, LoopTreeFlags::HAS_LOOP);
        let need_facts_scan = body_has_loop
            || (flow.need_facts_after && meta.post_len_after_loop == 0 && !ctx.is_labeled)
            || flow.effects_out.is_some();

        if !need_facts_scan {
            if meta.post_len_after_loop > 0 || ctx.is_labeled {
                flow.facts.clear_flow();
            }
            return;
        }

        let mut written = HashSet::new();
        if let Some(c) = cond {
            collect_written_idents_expr(c, &mut written);
        }
        collect_written_idents_stmts_with(body, &mut written, WriteScanMode::ALL);

        if let Some(eff) = flow.effects_out.as_deref_mut() {
            if let Some(c) = cond {
                prune_escaped_plain_objs_expr(c, &mut eff.surviving_fresh);
            }
            prune_escaped_plain_objs_stmts(body, &mut eff.surviving_fresh);
            eff.written.extend(written.iter().cloned());
        }

        if !body_has_loop {
            if meta.post_len_after_loop > 0 || ctx.is_labeled {
                flow.facts.clear_flow();
            } else if flow.need_facts_after {
                if let Some(c) = cond {
                    prune_escaped_plain_objs_expr(c, &mut flow.facts.fresh_plain_objs);
                }
                prune_escaped_plain_objs_stmts(body, &mut flow.facts.fresh_plain_objs);
                for w in &written {
                    flow.facts.kill_ident(w);
                }
            }
            return;
        }

        let mut inner_facts = flow.facts.clone();
        inner_facts.already_promoted.extend(meta.bracketed);
        inner_facts.already_promoted.extend(meta.promoted_here);
        let update_outer_facts =
            flow.need_facts_after && meta.post_len_after_loop == 0 && !ctx.is_labeled;
        if let Some(c) = cond {
            UncondPropVisitor {
                bases: &mut inner_facts.non_null,
                nested: None,
            }
            .visit_expr(c);
            prune_escaped_plain_objs_expr(c, &mut inner_facts.fresh_plain_objs);
            if update_outer_facts {
                prune_escaped_plain_objs_expr(c, &mut flow.facts.fresh_plain_objs);
            }
        }
        prune_escaped_plain_objs_stmts(body, &mut inner_facts.fresh_plain_objs);
        if update_outer_facts {
            prune_escaped_plain_objs_stmts(body, &mut flow.facts.fresh_plain_objs);
        }
        for w in &written {
            inner_facts.kill_ident(w);
            if update_outer_facts {
                flow.facts.kill_ident(w);
            }
        }

        let inner_flow = CounterFlow {
            facts: &mut inner_facts,
            effects_out: None,
            need_facts_after: false,
        };
        if ctx.loop_changed {
            let (inner_tree, inner_root) = LoopTree::build(body, false);
            self.visit_block(body, &inner_tree, inner_root, inner_flow);
        } else {
            self.visit_block(body, tree, ctx.body_block_id, inner_flow);
        }
        if meta.post_len_after_loop > 0 || ctx.is_labeled {
            flow.facts.clear_flow();
        }
    }

    fn visit_if_stmt(
        &mut self,
        c: &Expr,
        branches: (&mut Vec<Stmt>, &mut Option<Vec<Stmt>>),
        tree: &LoopTree,
        children: &StmtTreeChildren,
        mut flow: CounterFlow<'_>,
    ) {
        let (tb, eb) = branches;
        let (t_id, e_id_opt) = match *children {
            StmtTreeChildren::One(tid) => (tid, None),
            StmtTreeChildren::Two(tid, eid) => (tid, Some(eid)),
            _ => unreachable!(),
        };
        let t_has_loop = tree.block_has(t_id, LoopTreeFlags::HAS_LOOP);
        let e_has_loop = e_id_opt.is_some_and(|eid| tree.block_has(eid, LoopTreeFlags::HAS_LOOP));

        UncondPropVisitor {
            bases: &mut flow.facts.non_null,
            nested: None,
        }
        .visit_expr(c);
        prune_escaped_plain_objs_expr(c, &mut flow.facts.fresh_plain_objs);
        if let Some(eff) = flow.effects_out.as_deref_mut() {
            prune_escaped_plain_objs_expr(c, &mut eff.surviving_fresh);
        }
        let mut cond_written = HashSet::new();
        collect_written_idents_expr(c, &mut cond_written);
        for w in &cond_written {
            flow.facts.kill_ident(w);
        }
        if let Some(eff) = flow.effects_out.as_deref_mut() {
            eff.written.extend(cond_written);
        }

        let mut local_eff = if flow.need_facts_after {
            let mut surviving_fresh = flow.facts.fresh_plain_objs.clone();
            if let Some(outer) = flow.effects_out.as_deref() {
                surviving_fresh.extend(outer.surviving_fresh.iter().cloned());
            }
            Some(SubtreeEffects {
                written: HashSet::new(),
                surviving_fresh,
            })
        } else {
            None
        };

        {
            let mut child_eff = local_eff.as_mut().or(flow.effects_out.as_deref_mut());
            if t_has_loop {
                if e_has_loop || flow.need_facts_after {
                    let mut then_facts = flow.facts.clone();
                    self.visit_block(
                        tb,
                        tree,
                        t_id,
                        CounterFlow {
                            facts: &mut then_facts,
                            effects_out: child_eff.as_deref_mut(),
                            need_facts_after: false,
                        },
                    );
                } else {
                    self.visit_block(
                        tb,
                        tree,
                        t_id,
                        CounterFlow {
                            facts: &mut *flow.facts,
                            effects_out: child_eff.as_deref_mut(),
                            need_facts_after: false,
                        },
                    );
                }
            } else if let Some(eff) = child_eff.as_deref_mut() {
                prune_escaped_plain_objs_stmts(tb, &mut eff.surviving_fresh);
                collect_written_idents_stmts_with(tb, &mut eff.written, WriteScanMode::ALL);
            }

            if let (Some(e), Some(e_id)) = (eb.as_mut(), e_id_opt) {
                if e_has_loop {
                    if flow.need_facts_after {
                        let mut else_facts = flow.facts.clone();
                        self.visit_block(
                            e,
                            tree,
                            e_id,
                            CounterFlow {
                                facts: &mut else_facts,
                                effects_out: child_eff.as_deref_mut(),
                                need_facts_after: false,
                            },
                        );
                    } else {
                        self.visit_block(
                            e,
                            tree,
                            e_id,
                            CounterFlow {
                                facts: &mut *flow.facts,
                                effects_out: child_eff.as_deref_mut(),
                                need_facts_after: false,
                            },
                        );
                    }
                } else if let Some(eff) = child_eff {
                    prune_escaped_plain_objs_stmts(e, &mut eff.surviving_fresh);
                    collect_written_idents_stmts_with(e, &mut eff.written, WriteScanMode::ALL);
                }
            }
        }

        if let Some(eff) = local_eff {
            flow.facts
                .fresh_plain_objs
                .retain(|k| eff.surviving_fresh.contains(k));
            for w in &eff.written {
                flow.facts.kill_ident(w);
            }
            if let Some(outer) = flow.effects_out {
                outer
                    .surviving_fresh
                    .retain(|k| eff.surviving_fresh.contains(k));
                outer.written.extend(eff.written);
            }
        }
    }

    fn visit_loop_stmt(
        &mut self,
        stmts: &mut Vec<Stmt>,
        i: &mut usize,
        tree: &LoopTree,
        children: &StmtTreeChildren,
        flow: CounterFlow<'_>,
    ) -> usize {
        let (loop_changed, loop_meta) = self.promote_or_prune_loop_at(stmts, i, flow.facts);
        let post_len_after_loop = loop_meta.post_len_after_loop;
        match &mut stmts[*i] {
            Stmt::While(c, b) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                self.visit_loop_body(
                    Some(&*c),
                    b,
                    tree,
                    LoopBodyCtx {
                        body_block_id: b_id,
                        loop_changed,
                        is_labeled: false,
                    },
                    loop_meta,
                    flow,
                );
            }
            Stmt::LoopForever(b) => {
                let StmtTreeChildren::One(b_id) = *children else {
                    unreachable!()
                };
                self.visit_loop_body(
                    None,
                    b,
                    tree,
                    LoopBodyCtx {
                        body_block_id: b_id,
                        loop_changed,
                        is_labeled: false,
                    },
                    loop_meta,
                    flow,
                );
            }
            Stmt::Labeled(_, inner) => {
                let StmtTreeChildren::One(inner_block_id) = *children else {
                    unreachable!()
                };
                let StmtTreeChildren::One(b_id) = tree.block(inner_block_id).stmts[0].children
                else {
                    unreachable!()
                };
                let ctx = LoopBodyCtx {
                    body_block_id: b_id,
                    loop_changed,
                    is_labeled: true,
                };
                match inner.as_mut() {
                    Stmt::While(c, b) => {
                        self.visit_loop_body(Some(&*c), b, tree, ctx, loop_meta, flow);
                    }
                    Stmt::LoopForever(b) => {
                        self.visit_loop_body(None, b, tree, ctx, loop_meta, flow);
                    }
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        }
        post_len_after_loop
    }

    fn visit_switch_stmt(
        &mut self,
        d: &Expr,
        cases: &mut [jsast::SwitchCase],
        tree: &LoopTree,
        case_ids: &[usize],
        mut flow: CounterFlow<'_>,
    ) {
        if let Some(eff) = flow.effects_out.as_deref_mut() {
            prune_escaped_plain_objs_expr(d, &mut eff.surviving_fresh);
            collect_written_idents_expr(d, &mut eff.written);
        }
        for (case, &cid) in cases.iter_mut().zip(case_ids) {
            if let Some(eff) = flow.effects_out.as_deref_mut() {
                for t in case.tests() {
                    prune_escaped_plain_objs_expr(t, &mut eff.surviving_fresh);
                    collect_written_idents_expr(t, &mut eff.written);
                }
            }
            if tree.block_has(cid, LoopTreeFlags::HAS_LOOP) {
                let mut case_facts = PreLoopFacts {
                    already_promoted: flow.facts.already_promoted.clone(),
                    in_try_depth: flow.facts.in_try_depth,
                    ..PreLoopFacts::default()
                };
                self.visit_block(
                    case.body_mut(),
                    tree,
                    cid,
                    CounterFlow {
                        facts: &mut case_facts,
                        effects_out: flow.effects_out.as_deref_mut(),
                        need_facts_after: false,
                    },
                );
            } else if let Some(eff) = flow.effects_out.as_deref_mut() {
                prune_escaped_plain_objs_stmts(case.body(), &mut eff.surviving_fresh);
                collect_written_idents_stmts_with(
                    case.body(),
                    &mut eff.written,
                    WriteScanMode::ALL,
                );
            }
        }
        flow.facts.clear_flow();
    }

    fn visit_try_catch_stmt(
        &mut self,
        body: &mut Vec<Stmt>,
        binding: &str,
        handler: &mut Vec<Stmt>,
        tree: &LoopTree,
        children: (usize, usize),
        mut flow: CounterFlow<'_>,
    ) {
        let (b_id, h_id) = children;
        if let Some(eff) = flow.effects_out.as_deref_mut() {
            eff.written.insert(binding.to_owned());
        }
        if tree.block_has(b_id, LoopTreeFlags::HAS_LOOP) {
            let mut b_facts = flow.facts.clone();
            b_facts.in_try_depth = b_facts.in_try_depth.saturating_add(1);
            self.visit_block(
                body,
                tree,
                b_id,
                CounterFlow {
                    facts: &mut b_facts,
                    effects_out: flow.effects_out.as_deref_mut(),
                    need_facts_after: false,
                },
            );
        } else if let Some(eff) = flow.effects_out.as_deref_mut() {
            prune_escaped_plain_objs_stmts(body, &mut eff.surviving_fresh);
            collect_written_idents_stmts_with(body, &mut eff.written, WriteScanMode::ALL);
        }
        if tree.block_has(h_id, LoopTreeFlags::HAS_LOOP) {
            let mut h_facts = PreLoopFacts {
                already_promoted: flow.facts.already_promoted.clone(),
                in_try_depth: flow.facts.in_try_depth,
                ..PreLoopFacts::default()
            };
            self.visit_block(
                handler,
                tree,
                h_id,
                CounterFlow {
                    facts: &mut h_facts,
                    effects_out: flow.effects_out.as_deref_mut(),
                    need_facts_after: false,
                },
            );
        } else if let Some(eff) = flow.effects_out.as_deref_mut() {
            prune_escaped_plain_objs_stmts(handler, &mut eff.surviving_fresh);
            collect_written_idents_stmts_with(handler, &mut eff.written, WriteScanMode::ALL);
        }
        flow.facts.clear_flow();
    }

    fn visit_block(
        &mut self,
        stmts: &mut Vec<Stmt>,
        tree: &LoopTree,
        block_id: usize,
        mut flow: CounterFlow<'_>,
    ) {
        let Some(last_loop_orig) = tree.last_stmt_with(block_id, LoopTreeFlags::HAS_LOOP) else {
            if flow.need_facts_after {
                self.step_loop_free_stmts(stmts, flow.facts, &mut flow.effects_out);
            } else if let Some(eff) = flow.effects_out {
                prune_escaped_plain_objs_stmts(stmts, &mut eff.surviving_fresh);
                collect_written_idents_stmts_with(stmts, &mut eff.written, WriteScanMode::ALL);
            }
            return;
        };

        let mut i = 0usize;
        let mut orig_idx = 0usize;
        while orig_idx <= last_loop_orig {
            let need_after_i = orig_idx < last_loop_orig || flow.need_facts_after;
            let node = &tree.block(block_id).stmts[orig_idx];
            if !node.flags.has(LoopTreeFlags::HAS_LOOP) {
                if need_after_i {
                    self.step_loop_free_stmt(&stmts[i], flow.facts, &mut flow.effects_out);
                } else if let Some(eff) = flow.effects_out.as_deref_mut() {
                    prune_escaped_plain_objs_stmts(
                        std::slice::from_ref(&stmts[i]),
                        &mut eff.surviving_fresh,
                    );
                    collect_written_idents_stmts_with(
                        std::slice::from_ref(&stmts[i]),
                        &mut eff.written,
                        WriteScanMode::ALL,
                    );
                }
                i += 1;
                orig_idx += 1;
                continue;
            }

            if stmts[i].as_loop().is_some() {
                let post_len = self.visit_loop_stmt(
                    stmts,
                    &mut i,
                    tree,
                    &node.children,
                    CounterFlow {
                        facts: &mut *flow.facts,
                        effects_out: flow.effects_out.as_deref_mut(),
                        need_facts_after: need_after_i,
                    },
                );
                i += 1 + post_len;
                orig_idx += 1;
                continue;
            }

            let child_flow = CounterFlow {
                facts: &mut *flow.facts,
                effects_out: flow.effects_out.as_deref_mut(),
                need_facts_after: need_after_i,
            };
            match &mut stmts[i] {
                Stmt::Block(b) => {
                    let StmtTreeChildren::One(b_id) = node.children else {
                        unreachable!()
                    };
                    self.visit_block(b, tree, b_id, child_flow);
                }
                Stmt::If(c, tb, eb) => {
                    self.visit_if_stmt(c, (tb, eb), tree, &node.children, child_flow);
                }
                Stmt::Labeled(_, inner) => {
                    let StmtTreeChildren::One(inner_block_id) = node.children else {
                        unreachable!()
                    };
                    let mut inner_facts = child_flow.facts.clone();
                    let mut tmp = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                    self.visit_block(
                        &mut tmp,
                        tree,
                        inner_block_id,
                        CounterFlow {
                            facts: &mut inner_facts,
                            effects_out: child_flow.effects_out,
                            need_facts_after: false,
                        },
                    );
                    **inner = if tmp.len() == 1 {
                        tmp.pop().expect("single inner")
                    } else {
                        Stmt::Block(tmp)
                    };
                    child_flow.facts.clear_flow();
                }
                Stmt::Switch(d, cases) => {
                    let StmtTreeChildren::Many(case_ids) = &node.children else {
                        unreachable!()
                    };
                    self.visit_switch_stmt(d, cases, tree, case_ids, child_flow);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    let StmtTreeChildren::Two(b_id, h_id) = node.children else {
                        unreachable!()
                    };
                    self.visit_try_catch_stmt(
                        body,
                        binding,
                        handler,
                        tree,
                        (b_id, h_id),
                        child_flow,
                    );
                }
                _ => {}
            }
            i += 1;
            orig_idx += 1;
        }

        if i < stmts.len() {
            if flow.need_facts_after {
                self.step_loop_free_stmts(&stmts[i..], flow.facts, &mut flow.effects_out);
            } else if let Some(eff) = flow.effects_out {
                prune_escaped_plain_objs_stmts(&stmts[i..], &mut eff.surviving_fresh);
                collect_written_idents_stmts_with(
                    &stmts[i..],
                    &mut eff.written,
                    WriteScanMode::ALL,
                );
            }
        }
    }
}

fn has_any_bracketed_loop(stmts: &[Stmt]) -> bool {
    for (i, stmt) in stmts.iter().enumerate() {
        if stmt.as_loop().is_some()
            && !collect_bracketed_promoted_bindings(stmts, i)
                .bindings
                .is_empty()
        {
            return true;
        }
        let found = match stmt {
            Stmt::FunctionDecl { .. } => false,
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => has_any_bracketed_loop(b),
            Stmt::If(_, tb, eb) => {
                has_any_bracketed_loop(tb) || eb.as_deref().is_some_and(has_any_bracketed_loop)
            }
            Stmt::Labeled(_, inner) => has_any_bracketed_loop(std::slice::from_ref(inner.as_ref())),
            Stmt::Switch(_, cases) => cases.iter().any(|c| has_any_bracketed_loop(c.body())),
            Stmt::TryCatch { body, handler, .. } => {
                has_any_bracketed_loop(body) || has_any_bracketed_loop(handler)
            }
            _ => false,
        };
        if found {
            return true;
        }
    }
    false
}

/// Targeted post-slot-elision pass that ONLY prunes now-redundant mid-loop `obj.prop = local`
/// spills inside loops already bracketed by `local = obj.prop; <loop> obj.prop = local;`.
pub(super) fn prune_redundant_bracketed_counter_spills(
    stmts: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if !has_any_bracketed_loop(stmts) {
        return false;
    }
    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return false;
    }
    let closure_or_shadowed: HashSet<String> = rw
        .usage
        .into_iter()
        .filter(|(_, u)| u.in_closure || u.shadowed)
        .map(|(n, _)| n)
        .collect();
    let (tree, root) = LoopTree::build(stmts, false);
    let mut facts = PreLoopFacts::default();
    let mut cx = CounterPromoteCx {
        mode: CounterPassMode::PruneSpillsOnly { local_names },
        closure_or_shadowed: &closure_or_shadowed,
        changed: false,
    };
    cx.visit_block(
        stmts,
        &tree,
        root,
        CounterFlow {
            facts: &mut facts,
            effects_out: None,
            need_facts_after: false,
        },
    );
    cx.changed
}

/// Promotes call-free loop struct-field scalar counters (`a.pos = a.pos + 1 | 0`) to a JS local
/// variable `$lp_N` with writeback on every loop exit (normal loop exit, `return`, `throw`,
/// panic calls, and outer-targeting labeled `break`/`continue`), failing closed on any aliasing
/// property/index access, escaping receiver, non-pure call, or potentially nullish entry receiver.
pub(super) fn promote_loop_scalar_counters(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    cached_rw: &mut Option<LocalRwSummary>,
) -> bool {
    let rw = get_or_scan_rw(cached_rw, stmts, local_names);
    if rw.has_raw {
        return false;
    }
    let closure_or_shadowed: HashSet<String> = rw
        .usage
        .iter()
        .filter(|(_, u)| u.in_closure || u.shadowed)
        .map(|(n, _)| n.clone())
        .collect();
    let (tree, root) = LoopTree::build(stmts, false);
    let mut facts = PreLoopFacts::default();
    let mut cx = CounterPromoteCx {
        mode: CounterPassMode::PromoteAndPrune {
            local_names,
            extra_decls,
        },
        closure_or_shadowed: &closure_or_shadowed,
        changed: false,
    };
    cx.visit_block(
        stmts,
        &tree,
        root,
        CounterFlow {
            facts: &mut facts,
            effects_out: None,
            need_facts_after: false,
        },
    );
    cx.changed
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

    #[test]
    fn disjoint_soa_column_hoist_lifts_readonly_columns_across_other_column_writes() {
        let mut local_names: HashSet<String> = ["d", "i", "n", "dx", "dy"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
        let d_b = || jsast::member(jsast::id("d"), mires_jsast::ptr::BUF);
        let d_o = || jsast::member(jsast::id("d"), mires_jsast::ptr::OFF);

        // `while (i < n) { dx = d.$b.f1[d.$o]; dy = d.$b.f2[d.$o]; d.$b.f3[d.$o] = d.$b.f3[d.$o] + dx; d.$b.f4[d.$o] = d.$b.f4[d.$o] + dy; i = (i + 1) >>> 0; }`
        let mut stmts = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("dx"),
                    jsast::index(jsast::member(d_b(), "f1"), d_o()),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("dy"),
                    jsast::index(jsast::member(d_b(), "f2"), d_o()),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(d_b(), "f3"), d_o()),
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::member(d_b(), "f3"), d_o()),
                        jsast::id("dx"),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(d_b(), "f4"), d_o()),
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::member(d_b(), "f4"), d_o()),
                        jsast::id("dy"),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        jsast::num(0.0),
                    ),
                ),
            ],
        )];

        let changed = super::super::hoist_loop_invariant_props(
            &mut stmts,
            &mut local_names,
            &mut extra_decls,
            &HashSet::new(),
            None,
        );
        assert!(changed, "disjoint SoA column hoisting must fire");
        let js = stmts
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            js.contains("$hb_0 = d.$b")
                && js.contains("$ho_0 = d.$o")
                && js.contains("$hv_0 = $hc_0[$ho_0]")
                && js.contains("$hv_1 = $hc_1[$ho_0]")
                && js.contains("byteOffset")
                && js.contains("dx = $hv_0;")
                && js.contains("dy = $hv_1;")
                && js.contains("$hc_2[$ho_0] = $hc_2[$ho_0] + dx;"),
            "expected guarded disjoint SoA column + scalar hoisting:\n{js}"
        );
        // Same-column write (`d.$b.f3[d.$o]`) MUST NOT be hoisted as a scalar `$hv_*`.
        assert!(
            !js.contains("$hv_2"),
            "written columns f3/f4 must never be hoisted as invariant scalars:\n{js}"
        );

        // Running hoisting a second time (mirrors `function::finish`'s second `post_opt` pass)
        // MUST NOT re-specialize the untouched `else` fallback loop into `else if (ArrayBuffer.isView...)`.
        let changed_again = super::super::hoist_loop_invariant_props(
            &mut stmts,
            &mut local_names,
            &mut extra_decls,
            &HashSet::new(),
            None,
        );
        let js_second = stmts
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !changed_again && !js_second.contains("else if"),
            "second pass must not re-specialize generated else fallback loop:\n{js_second}"
        );
    }

    #[test]
    fn disjoint_soa_column_hoist_skips_single_column_loop_without_disjoint_reads() {
        let mut local_names: HashSet<String> =
            ["d", "i", "n"].into_iter().map(str::to_owned).collect();
        let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
        let d_b = || jsast::member(jsast::id("d"), mires_jsast::ptr::BUF);

        // Single written column (`d.$b.f1[i] = d.$b.f1[i] + 1`) with zero disjoint readonly reads
        // must NOT wrap the loop in an `ArrayBuffer.isView` guard.
        let mut stmts = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(d_b(), "f1"), jsast::id("i")),
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::member(d_b(), "f1"), jsast::id("i")),
                        jsast::num(1.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let _ = super::super::hoist_loop_invariant_props(
            &mut stmts,
            &mut local_names,
            &mut extra_decls,
            &HashSet::new(),
            None,
        );
        let js = stmts
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !js.contains("ArrayBuffer.isView"),
            "single-column loop without disjoint reads must not emit ArrayBuffer.isView guard:\n{js}"
        );
    }

    #[test]
    fn zero_offset_slice_base_skips_short_or_call_loops_and_hoists_nested_or_dense_inner_loops() {
        let run_hoist = |stmts: &mut Vec<Stmt>| -> String {
            let mut local_names: HashSet<String> = ["buf", "off", "i", "j", "n", "m", "acc", "b"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
            let flat_pairs = vec![("buf".to_owned(), "off".to_owned())];
            let slice_facts = super::super::ImmutableSliceFacts {
                descriptors: HashSet::new(),
                readonly_descriptors: HashSet::new(),
                readonly_flat_pairs: flat_pairs,
            };
            let _ = super::super::hoist_loop_invariant_props_with_facts(
                stmts,
                &mut local_names,
                &mut extra_decls,
                &slice_facts,
                None,
            );
            stmts
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n")
        };

        let idx_read = |delta: f64| {
            let off_plus_i = jsast::binary(BinOp::Add, jsast::id("off"), jsast::id("i"));
            let key = if delta == 0.0 {
                off_plus_i
            } else {
                jsast::binary(BinOp::Add, off_plus_i, jsast::num(delta))
            };
            jsast::index(jsast::id("buf"), key)
        };
        let off_plus = |k: Expr| {
            jsast::index(
                jsast::id("buf"),
                jsast::binary(BinOp::Add, jsast::id("off"), k),
            )
        };

        // 1. Negative: short leaf byte scanner (only 2 unconditional reads) must NOT allocate `.subarray(off)`.
        let mut short_leaf = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::assign_stmt(AssignTarget::ident("b"), idx_read(0.0)),
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("acc"),
                        off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let short_js = run_hoist(&mut short_leaf);
        assert!(
            !short_js.contains("subarray") && !short_js.contains("$hz_"),
            "short 2-read leaf loop must keep direct buf[off + i] without subarray allocation:\n{short_js}"
        );

        // 2. Negative: 1 unconditional read + 3 branch-guarded lookahead reads (HTML/link scanner) must NOT allocate `.subarray(off)`.
        let mut guarded_scanner = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::assign_stmt(AssignTarget::ident("b"), off_plus(jsast::id("i"))),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("b"), jsast::num(60.0)),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("acc"),
                        jsast::binary(
                            BinOp::Add,
                            off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
                            jsast::binary(
                                BinOp::Add,
                                off_plus(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("i"),
                                    jsast::num(2.0),
                                )),
                                off_plus(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("i"),
                                    jsast::num(3.0),
                                )),
                            ),
                        ),
                    )],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let guarded_js = run_hoist(&mut guarded_scanner);
        assert!(
            !guarded_js.contains("subarray") && !guarded_js.contains("$hz_"),
            "branch-guarded lookahead scanner must not allocate subarray:\n{guarded_js}"
        );

        // 3. Negative: leaf loop with a non-panic function call (even with 4 reads) must NOT allocate `.subarray(off)`.
        let mut call_leaf = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::expr_stmt(jsast::call(
                    jsast::id("helper"),
                    vec![
                        off_plus(jsast::id("i")),
                        off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
                        off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(2.0))),
                        off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(3.0))),
                    ],
                )),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let call_js = run_hoist(&mut call_leaf);
        assert!(
            !call_js.contains("subarray") && !call_js.contains("$hz_"),
            "call-bearing leaf loop must not allocate subarray:\n{call_js}"
        );

        // 4. Positive: call-free dense leaf loop with 4 unconditional reads (4x unrolled byte load) DOES hoist `$hz_0`.
        let mut dense_leaf = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(
                            BinOp::Add,
                            off_plus(jsast::id("i")),
                            off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0))),
                        ),
                        jsast::binary(
                            BinOp::Add,
                            off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(2.0))),
                            off_plus(jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(3.0))),
                        ),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(4.0)),
                ),
            ],
        )];
        let dense_js = run_hoist(&mut dense_leaf);
        assert!(
            dense_js.contains("$hz_0") && dense_js.contains("subarray"),
            "dense 4-read call-free leaf loop must hoist zero-offset base:\n{dense_js}"
        );

        // 5. Positive: outer loop wrapping a call-free inner loop with >= 2 reads (fflate/diff match loop) hoists `$hz_0` ONCE before the outer loop.
        let mut nested = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("j"), jsast::id("m")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("acc"),
                            jsast::binary(
                                BinOp::Add,
                                off_plus(jsast::id("i")),
                                off_plus(jsast::id("j")),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("j"),
                            jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let nested_js = run_hoist(&mut nested);
        assert!(
            nested_js.contains("$hz_0") && nested_js.starts_with("$hz_0 = "),
            "nested call-free inner loop must hoist zero-offset base once before outer loop:\n{nested_js}"
        );

        // 6. Negative: nested loop that writes to `buf[...]` must NEVER hoist `$hz_`.
        let mut written_nested = vec![jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            vec![
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("j"), jsast::id("m")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("buf"), jsast::id("j")),
                            jsast::binary(
                                BinOp::Add,
                                off_plus(jsast::id("i")),
                                off_plus(jsast::id("j")),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("j"),
                            jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        )];
        let written_js = run_hoist(&mut written_nested);
        assert!(
            !written_js.contains("$hz_"),
            "written buffer must never hoist zero-offset base:\n{written_js}"
        );
    }

    #[test]
    fn promote_loop_scalar_counters_promotes_call_free_pos_and_fails_closed() {
        let run_full_hoist = |decl: &mut Stmt| {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
            let mut extra = Vec::new();
            crate::lower::js::loop_opt::hoist_loop_invariant_props(
                body,
                &mut locals,
                &mut extra,
                &HashSet::new(),
                None,
            );
            if !extra.is_empty() {
                if let Some(Stmt::Lets(existing)) = body.first_mut() {
                    existing.extend(extra);
                } else {
                    body.insert(0, jsast::lets(extra));
                }
            }
        };

        // 1. Positive: call-free `skip_space`-style loop (`while (a.pos < n)` reading `buf[a.pos]`
        //    and updating `a.pos = a.pos + 1 | 0`, with both early `return` and `break` exits).
        let orig = Stmt::FunctionDecl {
            name: "skip_space".to_owned(),
            params: vec!["a".to_owned(), "buf".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("ch".to_owned(), None)]),
                Stmt::While(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::member(jsast::id("a"), "pos"),
                        jsast::id("n"),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("ch"),
                            jsast::index(jsast::id("buf"), jsast::member(jsast::id("a"), "pos")),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id("ch"), jsast::num(32.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::member(jsast::id("a"), "pos"),
                                jsast::i32_wrap(jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("a"), "pos"),
                                    jsast::num(1.0),
                                )),
                            )],
                            Some(vec![Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("ch"), jsast::num(0.0)),
                                vec![Stmt::Return(Some(jsast::num(-1.0)))],
                                Some(vec![Stmt::Break(None)]),
                            )]),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::member(jsast::id("a"), "pos"))),
            ],
        };
        let mut opt = orig.clone();
        run_full_hoist(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("$lp_0 = a.pos") && opt_js.contains("a.pos = $lp_0"),
            "call-free loop scalar counter must promote `a.pos` to `$lp_0` with writebacks:\n{opt_js}"
        );
        let orig_js =
            jsast::stmt_to_string(&orig).replace("function skip_space", "function orig_skip_space");
        let script = format!(
            r#"
{orig_js}
{opt_js}
for (const [arr, start] of [
  [[32, 32, 65, 66], 0],
  [[32, 32, 0, 66], 0],
  [[32, 32, 32], 0],
  [[65], 0],
  [[], 0],
]) {{
  const a1 = {{ pos: start }};
  const a2 = {{ pos: start }};
  const r1 = orig_skip_space(a1, arr, arr.length);
  const r2 = skip_space(a2, arr, arr.length);
  if (r1 !== r2 || a1.pos !== a2.pos) throw new Error(`mismatch: ${{r1}}/${{a1.pos}} vs ${{r2}}/${{a2.pos}}`);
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
            "Node scalar counter promotion parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Negative: potentially null `a` on a 0-trip loop (`while (i < n)` without derefing `a`)
        //    MUST fail closed.
        let mut null_risk = Stmt::FunctionDecl {
            name: "maybe_null".to_owned(),
            params: vec!["a".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("i".to_owned(), Some(jsast::num(0.0)))]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("a"), "pos"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("a"), "pos"),
                                jsast::num(1.0),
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
            ],
        };
        run_full_hoist(&mut null_risk);
        assert!(
            !jsast::stmt_to_string(&null_risk).contains("$lp_"),
            "0-trip loop with unverified non-null receiver must fail closed"
        );

        // 3. Negative: aliasing `b.pos` read in same loop MUST fail closed.
        let mut aliased = Stmt::FunctionDecl {
            name: "aliased_pos".to_owned(),
            params: vec!["a".to_owned(), "b".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("s".to_owned(), Some(jsast::num(0.0)))]),
                Stmt::While(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::member(jsast::id("a"), "pos"),
                        jsast::id("n"),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("s"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::id("s"),
                                jsast::member(jsast::id("b"), "pos"),
                            )),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("a"), "pos"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("a"), "pos"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("s"))),
            ],
        };
        run_full_hoist(&mut aliased);
        assert!(
            !jsast::stmt_to_string(&aliased).contains("$lp_"),
            "loop reading aliasing `b.pos` must fail closed"
        );

        // 4. Negative: loop with non-pure call MUST fail closed.
        let mut with_call = Stmt::FunctionDecl {
            name: "with_call".to_owned(),
            params: vec!["a".to_owned(), "n".to_owned()],
            body: vec![Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::member(jsast::id("a"), "pos"),
                    jsast::id("n"),
                ),
                vec![
                    jsast::expr_stmt(jsast::call(jsast::id("side_effect"), vec![])),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("a"), "pos"),
                        jsast::i32_wrap(jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("a"), "pos"),
                            jsast::num(1.0),
                        )),
                    ),
                ],
            )],
        };
        run_full_hoist(&mut with_call);
        assert!(
            !jsast::stmt_to_string(&with_call).contains("$lp_"),
            "loop with non-pure call must fail closed"
        );
    }

    #[test]
    fn promote_loop_scalar_counters_spills_reloads_around_conditional_calls_in_node() {
        let run_full_hoist = |decl: &mut Stmt| {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
            let mut extra = Vec::new();
            crate::lower::js::loop_opt::hoist_loop_invariant_props(
                body,
                &mut locals,
                &mut extra,
                &HashSet::new(),
                None,
            );
            if !extra.is_empty() {
                if let Some(Stmt::Lets(existing)) = body.first_mut() {
                    existing.extend(extra);
                } else {
                    body.insert(0, jsast::lets(extra));
                }
            }
        };

        // 1. Positive: `read_word1`/`skip_space`-style loop where hot ASCII iterations read
        //    `l.$b[l.$o + b]` and increment `a.pos = a.pos + 1 >>> 0`, while cold conditional
        //    branches call `read_escape(a)` (which mutates `a.pos` or throws!), test
        //    `if (check_extra(a))`, and execute `c = skip_line(a); a.pos = c;`!
        let orig = Stmt::FunctionDecl {
            name: "scan_tok".to_owned(),
            params: vec!["a".to_owned(), "l".to_owned(), "v".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("b".to_owned(), None),
                    ("d".to_owned(), None),
                    ("c".to_owned(), None),
                    ("sum".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::member(jsast::id("a"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Lt, jsast::id("b"), jsast::id("v")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("d"),
                                jsast::index(
                                    jsast::member(jsast::id("l"), "$b"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("l"), "$o"),
                                        jsast::id("b"),
                                    ),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(92.0)),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("d"),
                                        jsast::call(jsast::id("read_escape"), vec![jsast::id("a")]),
                                    ),
                                    Stmt::If(
                                        jsast::call(
                                            jsast::id("check_extra"),
                                            vec![jsast::id("a"), jsast::id("d")],
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("sum"),
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("sum"),
                                                    jsast::id("d"),
                                                ),
                                            ),
                                            Stmt::Continue(None),
                                        ],
                                        None,
                                    ),
                                    Stmt::Return(Some(jsast::num(-1.0))),
                                ],
                                Some(vec![Stmt::If(
                                    jsast::binary(
                                        BinOp::StrictEq,
                                        jsast::id("d"),
                                        jsast::num(47.0),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            AssignTarget::ident("c"),
                                            jsast::call(
                                                jsast::id("skip_line"),
                                                vec![jsast::id("a")],
                                            ),
                                        ),
                                        jsast::assign_stmt(
                                            AssignTarget::member(jsast::id("a"), "pos"),
                                            jsast::id("c"),
                                        ),
                                        Stmt::Continue(None),
                                    ],
                                    None,
                                )]),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("sum"),
                                jsast::binary(BinOp::Add, jsast::id("sum"), jsast::id("d")),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("a"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("a"), "pos"),
                                        jsast::num(1.0),
                                    ),
                                    jsast::num(0.0),
                                ),
                            ),
                        ],
                        Some(vec![Stmt::Break(None)]),
                    ),
                ]),
                Stmt::Return(Some(jsast::id("sum"))),
            ],
        };
        let mut opt = orig.clone();
        run_full_hoist(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("$lp_0 = a.pos") && opt_js.contains("a.pos = $lp_0"),
            "expected conditional-call loop to promote `a.pos` to `$lp_0` with cold spill/reload:\n{opt_js}"
        );
        // Hot path increment must operate strictly on `$lp_0`, not `a.pos`.
        assert!(
            opt_js.contains("$lp_0 = $lp_0 + 1 >>> 0"),
            "expected hot increment to use `$lp_0` directly:\n{opt_js}"
        );

        let orig_js =
            jsast::stmt_to_string(&orig).replace("function scan_tok", "function orig_scan_tok");
        let script = format!(
            r#"
let sawPos = [];
function read_escape(a) {{
  sawPos.push(a.pos);
  if (a.throwAt === a.pos) throw new Error("boom:" + a.pos);
  a.pos = a.pos + 2;
  return 1000 + a.pos;
}}
function check_extra(a, d) {{
  if (d === 1005) {{ a.pos += 1; return true; }}
  return d !== 1002;
}}
function skip_line(a) {{
  return a.pos + 3;
}}
{orig_js}
{opt_js}
function runCase(bytes, throwAt) {{
  const l = {{ $b: new Uint8Array(bytes), $o: 0, $l: bytes.length }};
  const a1 = {{ pos: 0, throwAt }}, a2 = {{ pos: 0, throwAt }};
  sawPos = [];
  let r1, e1 = null;
  try {{ r1 = orig_scan_tok(a1, l, bytes.length); }} catch (e) {{ e1 = e.message; }}
  const s1 = sawPos.slice();
  sawPos = [];
  let r2, e2 = null;
  try {{ r2 = scan_tok(a2, l, bytes.length); }} catch (e) {{ e2 = e.message; }}
  const s2 = sawPos.slice();
  if (r1 !== r2 || e1 !== e2 || a1.pos !== a2.pos || JSON.stringify(s1) !== JSON.stringify(s2)) {{
    throw new Error(`mismatch: r=${{r1}}/${{r2}} e=${{e1}}/${{e2}} pos=${{a1.pos}}/${{a2.pos}} saw=${{s1}}/${{s2}}`);
  }}
}}
// Pure ASCII hot path
runCase([65, 66, 67, 68], -1);
// Cold escape that mutates a.pos inside read_escape AND inside check_extra(a)
runCase([65, 66, 67, 92, 1, 2, 68], -1);
// Cold escape returning false from check_extra -> early return
runCase([92, 1, 65], -1);
// Cold escape throwing an exception -> a.pos MUST already be spilled!
runCase([65, 66, 92, 1, 2], 2);
// Cold line comment setting a.pos = c (non-strictly-numeric write)
runCase([65, 47, 1, 2, 66, 67], -1);
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node conditional-call scalar counter spill/reload parity failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // 2. Negative: expression reading `a.pos` AFTER a conditional call in the same expression
        //    (`x = foo(a) + a.pos`) must fail closed so it cannot observe stale `$lp_0`.
        let mut read_after_call = Stmt::FunctionDecl {
            name: "read_after".to_owned(),
            params: vec!["a".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("x".to_owned(), Some(jsast::num(0.0)))]),
                Stmt::While(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::member(jsast::id("a"), "pos"),
                        jsast::id("n"),
                    ),
                    vec![
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(jsast::id("a"), "pos"),
                                jsast::num(2.0),
                            ),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::call(jsast::id("mutate"), vec![jsast::id("a")]),
                                    jsast::member(jsast::id("a"), "pos"),
                                ),
                            )],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("a"), "pos"),
                            jsast::i32_wrap(jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("a"), "pos"),
                                jsast::num(1.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("x"))),
            ],
        };
        run_full_hoist(&mut read_after_call);
        assert!(
            !jsast::stmt_to_string(&read_after_call).contains("$lp_"),
            "reading `a.pos` after a conditional call in the same expression must fail closed:\n{}",
            jsast::stmt_to_string(&read_after_call)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-scenario Node parity test covering counter dedup, disjoint arrays, try/catch, and escape"
    )]
    fn promote_loop_scalar_counters_no_double_promotion_and_disjoint_fresh_array_access_in_node() {
        let run_full_hoist = |decl: &mut Stmt| {
            let Stmt::FunctionDecl { params, body, .. } = decl else {
                panic!("expected FunctionDecl");
            };
            let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
            let mut extra = Vec::new();
            crate::lower::js::loop_opt::hoist_loop_invariant_props(
                body,
                &mut locals,
                &mut extra,
                &HashSet::new(),
                None,
            );
            if !extra.is_empty() {
                if let Some(Stmt::Lets(existing)) = body.first_mut() {
                    existing.extend(extra);
                } else {
                    body.insert(0, jsast::lets(extra));
                }
            }
        };

        // 1. Positive (`filter_map::fold` shape): fresh unaliased iterator object `e = { ptr, pos: 0, end }`
        //    with bounds-check throw (`panic_bounds_check`), disjoint array reads/writes (`l.$b[l.$o + h]`,
        //    `stamps[I] = stamp`, `out.buf[v] = h`), and a cold grow call (`grow_vec(out)`).
        //    Running `hoist_loop_invariant_props` 3× MUST promote `e.pos` to AT MOST ONE `$lp_0`,
        //    emit ZERO `e.pos` spills/reloads inside the loop body, and preserve exact Node parity.
        let orig_fm = Stmt::FunctionDecl {
            name: "filter_map_fold".to_owned(),
            params: vec![
                "q".to_owned(),
                "l".to_owned(),
                "stamps".to_owned(),
                "stamp".to_owned(),
                "out".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("p".to_owned(), None),
                    ("h".to_owned(), None),
                    ("a".to_owned(), None),
                    ("b".to_owned(), None),
                    ("i".to_owned(), None),
                    ("s".to_owned(), None),
                    ("v".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::object_of(vec![
                        ("ptr", jsast::id("q")),
                        ("pos", jsast::num(0.0)),
                        ("end", jsast::member(jsast::id("q"), "$l")),
                    ]),
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("p"),
                        jsast::member(jsast::id("e"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::id("p"),
                            jsast::member(jsast::id("e"), "end"),
                        ),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("e"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("p"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("h"),
                                jsast::index(
                                    jsast::member(jsast::member(jsast::id("e"), "ptr"), "$b"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::member(jsast::id("e"), "ptr"), "$o"),
                                        jsast::id("p"),
                                    ),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("a"),
                                jsast::member(jsast::id("l"), "$l"),
                            ),
                            Stmt::If(
                                jsast::unary(
                                    UnOp::Not,
                                    jsast::binary(BinOp::Lt, jsast::id("h"), jsast::id("a")),
                                ),
                                vec![Stmt::Throw(jsast::call(
                                    jsast::id("core$panicking$panic_bounds_check"),
                                    vec![jsast::id("h"), jsast::id("a")],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("b"),
                                jsast::index(
                                    jsast::member(jsast::id("l"), "$b"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("l"), "$o"),
                                        jsast::id("h"),
                                    ),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::Gt, jsast::id("b"), jsast::num(0.0)),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("i"),
                                        jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("h")),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("s"),
                                        jsast::index(jsast::id("stamps"), jsast::id("i")),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::index(jsast::id("stamps"), jsast::id("i")),
                                        jsast::id("stamp"),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("s"),
                                            jsast::id("stamp"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("v"),
                                                jsast::member(jsast::id("out"), "len"),
                                            ),
                                            Stmt::If(
                                                jsast::binary(
                                                    BinOp::StrictEq,
                                                    jsast::id("v"),
                                                    jsast::member(
                                                        jsast::member(jsast::id("out"), "buf"),
                                                        "length",
                                                    ),
                                                ),
                                                vec![jsast::expr_stmt(jsast::call(
                                                    jsast::id("grow_vec"),
                                                    vec![jsast::id("out")],
                                                ))],
                                                None,
                                            ),
                                            jsast::assign_stmt(
                                                AssignTarget::index(
                                                    jsast::member(jsast::id("out"), "buf"),
                                                    jsast::id("v"),
                                                ),
                                                jsast::id("h"),
                                            ),
                                            jsast::assign_stmt(
                                                AssignTarget::member(jsast::id("out"), "len"),
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("v"),
                                                    jsast::num(1.0),
                                                ),
                                            ),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                            Stmt::Continue(None),
                        ],
                        None,
                    ),
                    Stmt::Break(None),
                ]),
                Stmt::Return(Some(jsast::member(jsast::id("e"), "pos"))),
            ],
        };
        let mut opt_fm = orig_fm.clone();
        for _ in 0..3 {
            run_full_hoist(&mut opt_fm);
        }
        let opt_fm_js = jsast::stmt_to_string(&opt_fm);
        assert!(
            opt_fm_js.contains("$lp_0 = e.pos") && opt_fm_js.contains("e.pos = $lp_0"),
            "fresh iterator loop must promote e.pos to $lp_0:\n{opt_fm_js}"
        );
        assert!(
            !opt_fm_js.contains("$lp_1"),
            "repeated hoist passes must NEVER double-promote e.pos:\n{opt_fm_js}"
        );
        // Exactly ONE pre-load (`$lp_0 = e.pos`), ONE post-store (`e.pos = $lp_0`), and ONE final
        // `return e.pos` — ZERO `e.pos` accesses inside the loop body!
        assert_eq!(
            opt_fm_js.matches("e.pos").count(),
            3,
            "fresh unaliased loop must have ZERO per-iteration e.pos spills/reloads:\n{opt_fm_js}"
        );

        // 2. Positive (repeat idempotence with cold call on non-fresh param `a`): running
        //    `hoist_loop_invariant_props` 3× MUST NOT promote `a.pos` a second time even though
        //    cold spills (`a.pos = $lp_0`) and reloads (`$lp_0 = a.pos`) live inside the loop.
        let orig_param = Stmt::FunctionDecl {
            name: "param_loop".to_owned(),
            params: vec![
                "a".to_owned(),
                "arr".to_owned(),
                "stamps".to_owned(),
                "n".to_owned(),
            ],
            body: vec![
                jsast::lets(vec![
                    ("k".to_owned(), None),
                    ("h".to_owned(), None),
                    ("i".to_owned(), None),
                    ("idx".to_owned(), Some(jsast::num(0.0))),
                    ("sum".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("k"),
                        jsast::member(jsast::id("a"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("n")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("a"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("h"),
                                jsast::index(jsast::id("arr"), jsast::id("idx")),
                            ),
                            Stmt::If(
                                jsast::unary(
                                    UnOp::Not,
                                    jsast::binary(
                                        BinOp::Lt,
                                        jsast::id("h"),
                                        jsast::member(jsast::id("stamps"), "length"),
                                    ),
                                ),
                                vec![Stmt::Throw(jsast::call(
                                    jsast::id("core$panicking$panic_bounds_check"),
                                    vec![
                                        jsast::id("h"),
                                        jsast::member(jsast::id("stamps"), "length"),
                                    ],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("i"),
                                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("h")),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("stamps"), jsast::id("i")),
                                jsast::num(1.0),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("h"), jsast::num(99.0)),
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id("cold_mut"),
                                    vec![jsast::id("a")],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("sum"),
                                jsast::binary(BinOp::Add, jsast::id("sum"), jsast::id("h")),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("idx"),
                                jsast::i32_wrap(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("idx"),
                                    jsast::num(1.0),
                                )),
                            ),
                        ],
                        Some(vec![Stmt::Break(None)]),
                    ),
                ]),
                Stmt::Return(Some(jsast::id("sum"))),
            ],
        };
        let mut opt_param = orig_param.clone();
        for _ in 0..3 {
            run_full_hoist(&mut opt_param);
        }
        let opt_param_js = jsast::stmt_to_string(&opt_param);
        assert!(
            opt_param_js.contains("$lp_0 = a.pos") && !opt_param_js.contains("$lp_1"),
            "param loop must promote a.pos ONCE and never double-promote on repeat passes:\n{opt_param_js}"
        );
        // `stamps[i] = 1` (`i = 0 + h`) and `arr[idx]` (`idx` loop-carried strict num) must NOT
        // spill/reload `a.pos`; only the cold `throw` branch, `cold_mut`, and post-loop write back!
        assert_eq!(
            opt_param_js.matches("a.pos = $lp_0").count(),
            3,
            "expected writebacks ONLY in cold throw branch, cold_mut, and post-loop:\n{opt_param_js}"
        );

        // 3. Fail-closed `try/catch`: fresh `e = { pos: 0 }` inside `try { ... if (bad) throw ...;
        //    if (call) may_throw(); } catch (err) { return e.pos; }` MUST spill `e.pos = $lp_0`
        //    before `throw` and before `may_throw()` so `catch` observes the exact updated `e.pos`!
        let orig_try = Stmt::FunctionDecl {
            name: "try_fresh".to_owned(),
            params: vec!["arr".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![("e".to_owned(), None), ("x".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::object_of(vec![("pos", jsast::num(0.0))]),
                ),
                Stmt::TryCatch {
                    body: vec![Stmt::While(
                        jsast::binary(
                            BinOp::Lt,
                            jsast::member(jsast::id("e"), "pos"),
                            jsast::id("n"),
                        ),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::index(
                                    jsast::id("arr"),
                                    jsast::member(jsast::id("e"), "pos"),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("e"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("e"), "pos"),
                                        jsast::num(1.0),
                                    ),
                                    jsast::num(0.0),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("x"), jsast::num(-1.0)),
                                vec![Stmt::Throw(jsast::string("neg"))],
                                None,
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("x"), jsast::num(-2.0)),
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id("may_throw"),
                                    vec![],
                                ))],
                                None,
                            ),
                        ],
                    )],
                    binding: "err".to_owned(),
                    handler: vec![Stmt::Return(Some(jsast::member(jsast::id("e"), "pos")))],
                },
                Stmt::Return(Some(jsast::num(-99.0))),
            ],
        };
        let mut opt_try = orig_try.clone();
        run_full_hoist(&mut opt_try);
        let opt_try_js = jsast::stmt_to_string(&opt_try);
        assert!(
            opt_try_js.contains("$lp_0 = e.pos"),
            "try/catch loop must still promote e.pos:\n{opt_try_js}"
        );

        // 4. Fail-closed escape: fresh `e = { pos: 0 }` passed to a conditional call `leak_mut(e)`
        //    MUST NOT be treated as `fresh_unaliased`, so a subsequent call `mut_via_alias()` MUST
        //    spill & reload `e.pos`!
        let orig_escape = Stmt::FunctionDecl {
            name: "escaped_fresh".to_owned(),
            params: vec!["n".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("sum".to_owned(), Some(jsast::num(0.0))),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::object_of(vec![("pos", jsast::num(0.0))]),
                ),
                Stmt::While(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::member(jsast::id("e"), "pos"),
                        jsast::id("n"),
                    ),
                    vec![
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(jsast::id("e"), "pos"),
                                jsast::num(1.0),
                            ),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id("leak_mut"),
                                vec![jsast::id("e")],
                            ))],
                            None,
                        ),
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(jsast::id("e"), "pos"),
                                jsast::num(3.0),
                            ),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id("mut_via_alias"),
                                vec![],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("sum"),
                            jsast::binary(
                                BinOp::Add,
                                jsast::id("sum"),
                                jsast::member(jsast::id("e"), "pos"),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("e"), "pos"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("e"), "pos"),
                                    jsast::num(1.0),
                                ),
                                jsast::num(0.0),
                            ),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("sum"))),
            ],
        };
        let mut opt_escape = orig_escape.clone();
        for _ in 0..2 {
            run_full_hoist(&mut opt_escape);
        }
        let opt_escape_js = jsast::stmt_to_string(&opt_escape);
        assert!(
            !opt_escape_js.contains("$lp_1"),
            "escaped_fresh must not double-promote:\n{opt_escape_js}"
        );

        let orig_fm_js = jsast::stmt_to_string(&orig_fm)
            .replace("function filter_map_fold", "function orig_filter_map_fold");
        let orig_param_js = jsast::stmt_to_string(&orig_param)
            .replace("function param_loop", "function orig_param_loop");
        let orig_try_js = jsast::stmt_to_string(&orig_try)
            .replace("function try_fresh", "function orig_try_fresh");
        let orig_escape_js = jsast::stmt_to_string(&orig_escape)
            .replace("function escaped_fresh", "function orig_escaped_fresh");

        let script = format!(
            r#"
function core$panicking$panic_bounds_check(i, l) {{ return new Error("oob:" + i + "/" + l); }}
function grow_vec(v) {{ v.buf.push(0, 0); }}
function cold_mut(a) {{ a.pos += 2; }}
function may_throw() {{ throw new Error("called_throw"); }}
let leaked = null;
function leak_mut(o) {{ leaked = o; o.pos += 1; }}
function mut_via_alias() {{ if (leaked) leaked.pos += 2; }}

{orig_fm_js}
{opt_fm_js}
{orig_param_js}
{opt_param_js}
{orig_try_js}
{opt_try_js}
{orig_escape_js}
{opt_escape_js}

// 1. filter_map_fold parity (normal + duplicate stamps + grow + OOB throw)
for (const [idxs, vals] of [
  [[0, 2, 1, 2, 3], [10, 0, 20, 30]],
  [[0, 5], [10, 20]],
]) {{
  const q = {{ $b: idxs, $o: 0, $l: idxs.length }};
  const l = {{ $b: vals, $o: 0, $l: vals.length }};
  const s1 = new Uint32Array(vals.length), s2 = new Uint32Array(vals.length);
  const o1 = {{ buf: [0], len: 0 }}, o2 = {{ buf: [0], len: 0 }};
  let r1 = null, e1 = null, r2 = null, e2 = null;
  try {{ r1 = orig_filter_map_fold(q, l, s1, 7, o1); }} catch (e) {{ e1 = e.message; }}
  try {{ r2 = filter_map_fold(q, l, s2, 7, o2); }} catch (e) {{ e2 = e.message; }}
  if (r1 !== r2 || e1 !== e2 || o1.len !== o2.len || JSON.stringify(o1.buf.slice(0, o1.len)) !== JSON.stringify(o2.buf.slice(0, o2.len))) {{
    throw new Error(`fm mismatch: ${{r1}}/${{r2}} ${{e1}}/${{e2}}`);
  }}
}}

// 2. param_loop parity (normal + cold_mut + OOB throw checked by caller!)
for (const arr of [[0, 1, 2, 3], [0, 99, 1, 2, 3], [0, 1, 100]]) {{
  const a1 = {{ pos: 0 }}, a2 = {{ pos: 0 }};
  const st1 = new Uint32Array(100), st2 = new Uint32Array(100);
  let r1 = null, e1 = null, r2 = null, e2 = null;
  try {{ r1 = orig_param_loop(a1, arr, st1, arr.length); }} catch (e) {{ e1 = e.message; }}
  try {{ r2 = param_loop(a2, arr, st2, arr.length); }} catch (e) {{ e2 = e.message; }}
  if (r1 !== r2 || e1 !== e2 || a1.pos !== a2.pos) {{
    throw new Error(`param mismatch: r=${{r1}}/${{r2}} e=${{e1}}/${{e2}} pos=${{a1.pos}}/${{a2.pos}}`);
  }}
}}

// 3. try_fresh parity (catch MUST observe exact e.pos on both throw and throwing call!)
for (const arr of [[1, 2, -1, 4], [1, -2, 3], [1, 2, 3]]) {{
  const r1 = orig_try_fresh(arr, arr.length);
  const r2 = try_fresh(arr, arr.length);
  if (r1 !== r2) throw new Error(`try_fresh mismatch: ${{r1}} vs ${{r2}}`);
}}

// 4. escaped_fresh parity (alias mutation via leaked reference MUST be observed!)
leaked = null;
const er1 = orig_escaped_fresh(8);
leaked = null;
const er2 = escaped_fresh(8);
if (er1 !== er2) throw new Error(`escaped_fresh mismatch: ${{er1}} vs ${{er2}}`);
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node counter promotion regression test failed:\n{}\n--- JS ---\n{opt_fm_js}\n{opt_param_js}\n{opt_try_js}\n{opt_escape_js}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fuse::try_fold post_opt + hoist + counter promotion Node parity test covering normal break, labeled break a, 0-trip null ptr, unfused offset temp, and fail-closed negatives"
    )]
    fn fuse_try_fold_hoists_bounds_ptr_slice_and_promotes_pos_with_labeled_break_in_node() {
        let elem_idx = || {
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                jsast::id("f"),
            )
        };
        let slot_deref_h = || {
            jsast::index(
                jsast::member(jsast::id("h"), mires_jsast::ptr::BUF),
                jsast::member(jsast::id("h"), mires_jsast::ptr::OFF),
            )
        };

        // 1. Positive: exact Wave 7A `fuse$impl_11_try_fold` loop shape run through full
        //    `run_speed_post_opts` (Task 1a elides `h` + Task 1b hoists `g.end`/`g.ptr`,
        //    iter-0-guards `$hp_1.$b`/`$hp_1.$o`, and promotes `g.pos` to `$lp_0` with
        //    writebacks ONLY on `break a` and post-loop `break`).
        let orig = Stmt::FunctionDecl {
            name: "fuse_try_fold".to_owned(),
            params: vec!["i".to_owned(), "sn".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("f".to_owned(), None),
                    ("g".to_owned(), None),
                    ("h".to_owned(), None),
                    ("j".to_owned(), None),
                    ("p".to_owned(), None),
                    ("s".to_owned(), None),
                    ("t".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("g"),
                            jsast::member(jsast::id("i"), "iter"),
                        ),
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("f"),
                                jsast::member(jsast::id("g"), "pos"),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::id("f"),
                                    jsast::member(jsast::id("g"), "end"),
                                ),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("g"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("e"),
                                jsast::member(jsast::id("g"), "ptr"),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("t"),
                                jsast::index(
                                    jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                                    elem_idx(),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("t"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("h"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("h"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("f"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("e"),
                                        jsast::object_of(vec![
                                            (
                                                mires_jsast::ptr::BUF,
                                                jsast::member(
                                                    jsast::id("e"),
                                                    mires_jsast::ptr::BUF,
                                                ),
                                            ),
                                            (mires_jsast::ptr::OFF, elem_idx()),
                                        ]),
                                    ),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("s"),
                                        jsast::member(slot_deref_h(), "$v"),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("p"),
                                        jsast::index(jsast::id("s"), jsast::string("dom")),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("p"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("j"),
                                                jsast::id("p"),
                                            ),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        };

        let mut opt = orig.clone();
        crate::lower::js::post_opt::run_speed_post_opts(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            !opt_js.contains("$b:")
                && opt_js.contains("$hp_0 = g.end")
                && opt_js.contains("$hp_1 = g.ptr")
                && opt_js.contains("$hb_0 = $hp_1.$b")
                && opt_js.contains("$ho_0 = $hp_1.$o")
                && opt_js.contains("$lp_0 = g.pos"),
            "expected full fuse_try_fold elision + bound/ptr/slice hoist + g.pos promotion:\n{opt_js}"
        );
        assert_eq!(
            opt_js.matches("g.pos = $lp_0").count(),
            2,
            "g.pos must be written back ONLY on labeled `break a` and post-loop exit (zero inner-loop spills):\n{opt_js}"
        );

        // 2. Positive: unfused offset temp `off = $ho_0 + f; t = $hb_0[off];` still promotes `g.pos`.
        let unfused = Stmt::FunctionDecl {
            name: "unfused_off".to_owned(),
            params: vec!["g".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("f".to_owned(), None),
                    ("e".to_owned(), None),
                    ("off".to_owned(), None),
                    ("t".to_owned(), None),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("f"),
                        jsast::member(jsast::id("g"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("f"),
                            jsast::member(jsast::id("g"), "end"),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("g"), "pos"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("e"),
                        jsast::member(jsast::id("g"), "ptr"),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("off"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                            jsast::id("f"),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("t"),
                        jsast::index(
                            jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                            jsast::id("off"),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("acc"),
                        jsast::binary(BinOp::Add, jsast::id("acc"), jsast::id("t")),
                    ),
                ]),
                Stmt::Return(Some(jsast::id("acc"))),
            ],
        };
        let mut unfused_opt = unfused.clone();
        let Stmt::FunctionDecl { params, body, .. } = &mut unfused_opt else {
            unreachable!();
        };
        let (mut locals, _) = crate::lower::js::ast_util::collect_fn_locals(params, body);
        let mut extra = Vec::new();
        super::super::hoist_loop_invariant_props(
            body,
            &mut locals,
            &mut extra,
            &HashSet::new(),
            None,
        );
        if !extra.is_empty() {
            if let Some(Stmt::Lets(existing)) = body.first_mut() {
                existing.extend(extra);
            }
        }
        let unfused_js = jsast::stmt_to_string(&unfused_opt);
        assert!(
            unfused_js.contains("$lp_0 = g.pos") && unfused_js.contains("g.pos = $lp_0"),
            "unfused `off = e.$o + f; t = e.$b[off]` must still promote `g.pos`:\n{unfused_js}"
        );

        // 3. Negative (fail-closed): escaping `g` inside loop prevents `g.pos` promotion.
        let mut neg_esc = Stmt::FunctionDecl {
            name: "esc_g".to_owned(),
            params: vec!["g".to_owned()],
            body: vec![
                jsast::lets(vec![("f".to_owned(), None), ("out".to_owned(), None)]),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("f"),
                        jsast::member(jsast::id("g"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("f"),
                            jsast::member(jsast::id("g"), "end"),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("g"), "pos"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("f"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("out"), jsast::id("g")),
                ]),
                Stmt::Return(Some(jsast::id("out"))),
            ],
        };
        crate::lower::js::post_opt::run_speed_post_opts(&mut neg_esc);
        let neg_esc_js = jsast::stmt_to_string(&neg_esc);
        assert!(
            !neg_esc_js.contains("$lp_"),
            "escaping `g` must fail closed and NOT promote `g.pos`:\n{neg_esc_js}"
        );

        // Node execution parity for `fuse_try_fold` (0-trip null ptr, exhaustion `break`,
        // early `break a` at idx 0 / middle / last, non-zero slice `$o`) and `unfused_off`.
        let orig_js = jsast::stmt_to_string(&orig)
            .replace("function fuse_try_fold", "function orig_fuse_try_fold");
        let orig_unfused_js = jsast::stmt_to_string(&unfused)
            .replace("function unfused_off", "function orig_unfused_off");
        let script = format!(
            r#"
{orig_js}
{opt_js}
{orig_unfused_js}
{unfused_js}
const SN = {{ sent: 1 }};
const mkNode = (dom) => ({{ $v: {{ dom }} }});
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [mkNode("d0")], $o: 0 }}, 0, 1],
  [{{ $b: [null, mkNode(SN), mkNode("d2"), mkNode("d3")], $o: 0 }}, 0, 4],
  [{{ $b: [null, mkNode(SN), null], $o: 0 }}, 0, 3],
  [{{ $b: [mkNode("pad"), null, mkNode(SN), mkNode("d3")], $o: 1 }}, 0, 3],
  [{{ $b: [mkNode("a"), mkNode("b"), mkNode("c")], $o: 0 }}, 2, 3],
]) {{
  const i1 = {{ iter: {{ pos, end, ptr }} }};
  const i2 = {{ iter: {{ pos, end, ptr }} }};
  const r1 = orig_fuse_try_fold(i1, SN);
  const r2 = fuse_try_fold(i2, SN);
  if (r1 !== r2 || i1.iter.pos !== i2.iter.pos) {{
    throw new Error(`fuse_try_fold mismatch: r=${{r1}}/${{r2}} pos=${{i1.iter.pos}}/${{i2.iter.pos}}`);
  }}
}}
const u1 = {{ pos: 1, end: 4, ptr: {{ $b: [10, 20, 30, 40, 50], $o: 1 }} }};
const u2 = {{ pos: 1, end: 4, ptr: {{ $b: [10, 20, 30, 40, 50], $o: 1 }} }};
if (orig_unfused_off(u1) !== unfused_off(u2) || u1.pos !== u2.pos) {{
  throw new Error(`unfused_off mismatch: pos=${{u1.pos}}/${{u2.pos}}`);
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
            "Node fuse_try_fold parity failed:\n{}\n--- JS ---\n{opt_js}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Wave 9A fuse::try_fold with source-map Stmt::Loc annotations, stay-branch if/else header, labeled break/continue/return/throw, and fail-closed negatives"
    )]
    fn loc_annotated_fuse_try_fold_scalarizes_pos_and_hoists_invariants_in_node() {
        let loc = |line: u32| jsast::loc("fuse.rs", line, 1);

        // 1. Positive: exact Wave 9A intrusive-Rc `fuse::try_fold` shape with `Stmt::Loc`
        //    interleaved before every statement (as emitted whenever source maps are active).
        let orig = Stmt::FunctionDecl {
            name: "fuse_try_fold_loc".to_owned(),
            params: vec!["f".to_owned(), "sn".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("e".to_owned(), None),
                    ("g".to_owned(), None),
                    ("i".to_owned(), None),
                    ("n".to_owned(), None),
                    ("o".to_owned(), None),
                    ("p".to_owned(), None),
                    ("s".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        loc(1),
                        jsast::assign_stmt(
                            AssignTarget::ident("e"),
                            jsast::member(jsast::id("f"), "iter"),
                        ),
                        loc(2),
                        Stmt::LoopForever(vec![
                            loc(3),
                            jsast::assign_stmt(
                                AssignTarget::ident("i"),
                                jsast::member(jsast::id("e"), "pos"),
                            ),
                            loc(4),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::id("i"),
                                    jsast::member(jsast::id("e"), "end"),
                                ),
                                vec![loc(5), Stmt::Break(None)],
                                None,
                            ),
                            loc(6),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("e"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            loc(7),
                            jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::member(jsast::id("e"), "ptr"),
                            ),
                            loc(8),
                            jsast::assign_stmt(
                                AssignTarget::ident("o"),
                                jsast::index(
                                    jsast::member(jsast::id("p"), mires_jsast::ptr::BUF),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("p"), mires_jsast::ptr::OFF),
                                        jsast::id("i"),
                                    ),
                                ),
                            ),
                            loc(9),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("o"), Expr::Null),
                                vec![
                                    loc(10),
                                    jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("o")),
                                    loc(11),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("n"),
                                        jsast::index(jsast::id("s"), jsast::string("dom")),
                                    ),
                                    loc(12),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("n"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            loc(13),
                                            jsast::assign_stmt(
                                                AssignTarget::ident("g"),
                                                jsast::id("n"),
                                            ),
                                            loc(14),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        loc(15),
                        jsast::assign_stmt(AssignTarget::ident("g"), jsast::id("sn")),
                    ])),
                ),
                loc(16),
                Stmt::Return(Some(jsast::id("g"))),
            ],
        };

        let mut opt = orig.clone();
        crate::lower::js::post_opt::run_speed_post_opts(&mut opt);
        let opt_js = jsast::stmt_to_string(&opt);
        assert!(
            opt_js.contains("$hp_0 = e.end")
                && opt_js.contains("$hp_1 = e.ptr")
                && opt_js.contains("$hb_0 = $hp_1.$b")
                && opt_js.contains("$ho_0 = $hp_1.$o")
                && opt_js.contains("$lp_0 = e.pos"),
            "Loc-annotated fuse::try_fold must hoist e.end/e.ptr/$b/$o and promote e.pos:\n{opt_js}"
        );
        // Zero `e.end`, `e.ptr`, `p.$b`, `p.$o` reads remain inside the `for (;;)` loop body,
        // and `e.pos = $lp_0` appears ONLY on `break a` and post-loop exit.
        let loop_slice = opt_js.split("for (;;) {").nth(1).expect("loop in opt_js");
        assert!(
            !loop_slice.contains("e.end")
                && !loop_slice.contains("e.ptr")
                && !loop_slice.contains(".$b")
                && !loop_slice.contains(".$o"),
            "hot loop must have zero invariant field/slice reloads:\n{opt_js}"
        );
        assert_eq!(
            opt_js.matches("e.pos = $lp_0").count(),
            2,
            "e.pos must write back ONLY on labeled `break a` and post-loop exit:\n{opt_js}"
        );

        // 2. Positive: Loc-annotated leading-assign stay header
        //    `i = e.pos; if (i !== e.end) { ... } else { break; }` also hoists & promotes cleanly.
        let stay_orig = Stmt::FunctionDecl {
            name: "stay_header_loc".to_owned(),
            params: vec!["e".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("i".to_owned(), None),
                    ("p".to_owned(), None),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::LoopForever(vec![
                    loc(1),
                    jsast::assign_stmt(
                        AssignTarget::ident("i"),
                        jsast::member(jsast::id("e"), "pos"),
                    ),
                    loc(2),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::id("i"),
                            jsast::member(jsast::id("e"), "end"),
                        ),
                        vec![
                            loc(3),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("e"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            loc(4),
                            jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::member(jsast::id("e"), "ptr"),
                            ),
                            loc(5),
                            jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::id("acc"),
                                    jsast::index(
                                        jsast::member(jsast::id("p"), mires_jsast::ptr::BUF),
                                        jsast::binary(
                                            BinOp::Add,
                                            jsast::member(jsast::id("p"), mires_jsast::ptr::OFF),
                                            jsast::id("i"),
                                        ),
                                    ),
                                ),
                            ),
                        ],
                        Some(vec![loc(6), Stmt::Break(None)]),
                    ),
                ]),
                Stmt::Return(Some(jsast::id("acc"))),
            ],
        };
        let mut stay_opt = stay_orig.clone();
        crate::lower::js::post_opt::run_speed_post_opts(&mut stay_opt);
        let stay_opt_js = jsast::stmt_to_string(&stay_opt);
        assert!(
            stay_opt_js.contains("$hp_0 = e.end")
                && stay_opt_js.contains("$hp_1 = e.ptr")
                && stay_opt_js.contains("$hb_0 = $hp_1.$b")
                && stay_opt_js.contains("$ho_0 = $hp_1.$o")
                && stay_opt_js.contains("$lp_0 = e.pos"),
            "Loc-annotated stay-branch header must hoist all invariants and promote e.pos:\n{stay_opt_js}"
        );

        // 3. Fail-closed negatives: dynamic bracket write `obj[k] = 1` blocks BOTH field/slice
        //    hoisting and `e.pos` promotion; root reassignment `e = next` blocks both; alias
        //    `x = e; x.pos` blocks `e.pos` promotion.
        let mut dyn_write = Stmt::FunctionDecl {
            name: "dyn_write_neg".to_owned(),
            params: vec!["e".to_owned(), "obj".to_owned(), "k".to_owned()],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None), ("p".to_owned(), None)]),
                Stmt::LoopForever(vec![
                    loc(1),
                    jsast::assign_stmt(
                        AssignTarget::ident("i"),
                        jsast::member(jsast::id("e"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("i"),
                            jsast::member(jsast::id("e"), "end"),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("e"), "pos"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("obj"), jsast::id("k")),
                        jsast::id("i"),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("p"),
                        jsast::member(jsast::id("e"), "ptr"),
                    ),
                    jsast::expr_stmt(jsast::index(
                        jsast::member(jsast::id("p"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("p"), mires_jsast::ptr::OFF),
                            jsast::id("i"),
                        ),
                    )),
                ]),
            ],
        };
        crate::lower::js::post_opt::run_speed_post_opts(&mut dyn_write);
        let dyn_js = jsast::stmt_to_string(&dyn_write);
        assert!(
            !dyn_js.contains("$hp_") && !dyn_js.contains("$hb_") && !dyn_js.contains("$lp_"),
            "dynamic bracket write obj[k] = i must fail closed:\n{dyn_js}"
        );

        let mut root_reassigned = Stmt::FunctionDecl {
            name: "root_mut_neg".to_owned(),
            params: vec!["e".to_owned(), "other".to_owned()],
            body: vec![
                jsast::lets(vec![("i".to_owned(), None)]),
                Stmt::LoopForever(vec![
                    loc(1),
                    jsast::assign_stmt(
                        AssignTarget::ident("i"),
                        jsast::member(jsast::id("e"), "pos"),
                    ),
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::id("i"),
                            jsast::member(jsast::id("e"), "end"),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::member(jsast::id("e"), "pos"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("e"), jsast::id("other")),
                ]),
            ],
        };
        crate::lower::js::post_opt::run_speed_post_opts(&mut root_reassigned);
        let root_js = jsast::stmt_to_string(&root_reassigned);
        assert!(
            !root_js.contains("$hp_") && !root_js.contains("$lp_"),
            "mutating root identifier e inside loop must fail closed:\n{root_js}"
        );

        let orig_js = jsast::stmt_to_string(&orig).replace(
            "function fuse_try_fold_loc",
            "function orig_fuse_try_fold_loc",
        );
        let stay_orig_js = jsast::stmt_to_string(&stay_orig)
            .replace("function stay_header_loc", "function orig_stay_header_loc");
        let script = format!(
            r#"
{orig_js}
{opt_js}
{stay_orig_js}
{stay_opt_js}
const SN = {{ sent: 1 }};
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [{{ dom: "d0" }}], $o: 0 }}, 0, 1],
  [{{ $b: [null, {{ dom: SN }}, {{ dom: "d2" }}, {{ dom: "d3" }}], $o: 0 }}, 0, 4],
  [{{ $b: [null, {{ dom: SN }}, null], $o: 0 }}, 0, 3],
  [{{ $b: [{{ dom: "pad" }}, null, {{ dom: SN }}, {{ dom: "d3" }}], $o: 1 }}, 0, 3],
]) {{
  const f1 = {{ iter: {{ pos, end, ptr }} }};
  const f2 = {{ iter: {{ pos, end, ptr }} }};
  const r1 = orig_fuse_try_fold_loc(f1, SN);
  const r2 = fuse_try_fold_loc(f2, SN);
  if (r1 !== r2 || f1.iter.pos !== f2.iter.pos) {{
    throw new Error(`fuse_loc mismatch: r=${{r1}}/${{r2}} pos=${{f1.iter.pos}}/${{f2.iter.pos}}`);
  }}
}}
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [10, 20, 30, 40], $o: 1 }}, 0, 3],
  [{{ $b: [5, 6, 7], $o: 0 }}, 1, 3],
]) {{
  const e1 = {{ pos, end, ptr }};
  const e2 = {{ pos, end, ptr }};
  const r1 = orig_stay_header_loc(e1);
  const r2 = stay_header_loc(e2);
  if (r1 !== r2 || e1.pos !== e2.pos) {{
    throw new Error(`stay_loc mismatch: r=${{r1}}/${{r2}} pos=${{e1.pos}}/${{e2.pos}}`);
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
            "Node Loc-annotated fuse_try_fold parity failed:\n{}\n--- JS ---\n{opt_js}\n{stay_opt_js}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn fuse_try_fold_pre_licm_copy_prop_and_redundant_spill_pruning() {
        // 1. End-to-end Wave 9B `fuse::try_fold` with pattern-binding copy `s = g; w = s.$b[s.$o]`:
        //    pre-LICM copy-prop + slot_deref eliminates `g` BEFORE `hoist_props`, so `hoist_props`
        //    never even inserts a mid-loop `f.pos = $lp_0` spill!
        let orig_pre_licm = Stmt::FunctionDecl {
            name: "fuse_end_to_end".to_owned(),
            params: vec!["h".to_owned(), "sn".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("f".to_owned(), None),
                    ("l".to_owned(), None),
                    ("p".to_owned(), None),
                    ("x".to_owned(), None),
                    ("g".to_owned(), None),
                    ("s".to_owned(), None),
                    ("w".to_owned(), None),
                    ("t".to_owned(), None),
                    ("j".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("f"),
                            jsast::member(jsast::id("h"), "iter"),
                        ),
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("l"),
                                jsast::member(jsast::id("f"), "pos"),
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::id("l"),
                                    jsast::member(jsast::id("f"), "end"),
                                ),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("f"), "pos"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("p"),
                                jsast::member(jsast::id("f"), "ptr"),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::index(
                                    jsast::member(jsast::id("p"), mires_jsast::ptr::BUF),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("p"), mires_jsast::ptr::OFF),
                                        jsast::id("l"),
                                    ),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("g"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("l"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("p"),
                                        jsast::object_of(vec![
                                            (
                                                mires_jsast::ptr::BUF,
                                                jsast::member(
                                                    jsast::id("p"),
                                                    mires_jsast::ptr::BUF,
                                                ),
                                            ),
                                            (
                                                mires_jsast::ptr::OFF,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::member(
                                                        jsast::id("p"),
                                                        mires_jsast::ptr::OFF,
                                                    ),
                                                    jsast::id("l"),
                                                ),
                                            ),
                                        ]),
                                    ),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("g")),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("w"),
                                        jsast::index(
                                            jsast::member(jsast::id("s"), mires_jsast::ptr::BUF),
                                            jsast::member(jsast::id("s"), mires_jsast::ptr::OFF),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("t"),
                                        jsast::index(jsast::id("w"), jsast::string("dom")),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("t"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("j"),
                                                jsast::id("t"),
                                            ),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        };
        let mut opt_pre_licm = orig_pre_licm.clone();
        crate::lower::js::post_opt::run_speed_post_opts(&mut opt_pre_licm);
        let opt_pre_licm_js = jsast::stmt_to_string(&opt_pre_licm);
        let pos_writes_e2e = opt_pre_licm_js.matches("f.pos = $lp_0").count();
        assert!(
            !opt_pre_licm_js.contains("$b:")
                && opt_pre_licm_js.contains("$lp_0 = f.pos")
                && opt_pre_licm_js.contains("$hb_0 = $hp_1.$b")
                && opt_pre_licm_js.contains("if (x !== null)")
                && (opt_pre_licm_js.contains("t = x.dom")
                    || opt_pre_licm_js.contains("t = x[\"dom\"]"))
                && pos_writes_e2e == 2,
            "expected zero slot allocs, propagated x.dom, and exactly 2 f.pos writebacks (break a + post-loop):\n{opt_pre_licm_js}"
        );

        let orig_e2e_js = jsast::stmt_to_string(&orig_pre_licm)
            .replace("function fuse_end_to_end", "function orig_fuse_end_to_end");
        let script = format!(
            r#"
{orig_e2e_js}
{opt_pre_licm_js}
const SN = {{ sent: 1 }};
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [{{ dom: "d0" }}], $o: 0 }}, 0, 1],
  [{{ $b: [null, {{ dom: SN }}, {{ dom: "d2" }}, {{ dom: "d3" }}], $o: 0 }}, 0, 4],
  [{{ $b: [null, {{ dom: SN }}, null], $o: 0 }}, 0, 3],
  [{{ $b: [{{ dom: "pad" }}, null, {{ dom: SN }}, {{ dom: "d3" }}], $o: 1 }}, 0, 3],
]) {{
  const h1 = {{ iter: {{ pos, end, ptr }} }};
  const h2 = {{ iter: {{ pos, end, ptr }} }};
  const r1 = orig_fuse_end_to_end(h1, SN);
  const r2 = fuse_end_to_end(h2, SN);
  if (r1 !== r2 || h1.iter.pos !== h2.iter.pos) {{
    throw new Error(`e2e mismatch: r=${{r1}}/${{r2}} pos=${{h1.iter.pos}}/${{h2.iter.pos}}`);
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
            "Node parity failed for fuse end-to-end:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn prune_redundant_bracketed_counter_spills_and_fails_closed() {
        // 1. Direct post-LICM redundant spill pruning: already-promoted loop with baked-in
        //    mid-loop `f.pos = d` right before `w = g.$b[g.$o]`. Step 3b eliminates `g` and
        //    post-slot `hoist_props` prunes the mid-loop `f.pos = d`, keeping ONLY `break a` and
        //    post-loop writebacks!
        let orig_post_licm = Stmt::FunctionDecl {
            name: "fuse_post_licm_prune".to_owned(),
            params: vec!["h".to_owned(), "sn".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("f".to_owned(), None),
                    ("o".to_owned(), None),
                    ("i".to_owned(), None),
                    ("m".to_owned(), None),
                    ("n".to_owned(), None),
                    ("d".to_owned(), None),
                    ("l".to_owned(), None),
                    ("x".to_owned(), None),
                    ("g".to_owned(), None),
                    ("w".to_owned(), None),
                    ("t".to_owned(), None),
                    ("j".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("f"),
                            jsast::member(jsast::id("h"), "iter"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("o"),
                            jsast::member(jsast::id("f"), "end"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::member(jsast::id("f"), "ptr"),
                        ),
                        Stmt::If(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(jsast::id("f"), "pos"),
                                jsast::id("o"),
                            ),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("m"),
                                    jsast::member(jsast::id("i"), mires_jsast::ptr::BUF),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("n"),
                                    jsast::member(jsast::id("i"), mires_jsast::ptr::OFF),
                                ),
                            ],
                            None,
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("d"),
                            jsast::member(jsast::id("f"), "pos"),
                        ),
                        Stmt::LoopForever(vec![
                            jsast::assign_stmt(AssignTarget::ident("l"), jsast::id("d")),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("o")),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("d"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("d"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::index(
                                    jsast::id("m"),
                                    jsast::binary(BinOp::Add, jsast::id("n"), jsast::id("l")),
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Null),
                                vec![jsast::assign_stmt(AssignTarget::ident("g"), Expr::Null)],
                                Some(vec![jsast::assign_stmt(
                                    AssignTarget::ident("g"),
                                    jsast::cond(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::id("l"),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id("i"),
                                        jsast::object_of(vec![
                                            (mires_jsast::ptr::BUF, jsast::id("m")),
                                            (
                                                mires_jsast::ptr::OFF,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("n"),
                                                    jsast::id("l"),
                                                ),
                                            ),
                                        ]),
                                    ),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("g"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::member(jsast::id("f"), "pos"),
                                        jsast::id("d"),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("w"),
                                        jsast::index(
                                            jsast::member(jsast::id("g"), mires_jsast::ptr::BUF),
                                            jsast::member(jsast::id("g"), mires_jsast::ptr::OFF),
                                        ),
                                    ),
                                    jsast::assign_stmt(
                                        AssignTarget::ident("t"),
                                        jsast::index(jsast::id("w"), jsast::string("dom")),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::StrictNe,
                                            jsast::id("t"),
                                            jsast::id("sn"),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                AssignTarget::ident("j"),
                                                jsast::id("t"),
                                            ),
                                            jsast::assign_stmt(
                                                AssignTarget::member(jsast::id("f"), "pos"),
                                                jsast::id("d"),
                                            ),
                                            Stmt::Break(Some("a".to_owned())),
                                        ],
                                        None,
                                    ),
                                ],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("f"), "pos"),
                            jsast::id("d"),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("j"), jsast::id("sn")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("j"))),
            ],
        };
        let mut opt_post_licm = orig_post_licm.clone();
        crate::lower::js::post_opt::run_speed_post_opts(&mut opt_post_licm);
        let opt_post_licm_js = jsast::stmt_to_string(&opt_post_licm);
        let pos_writes_post = opt_post_licm_js.matches("f.pos = d").count();
        assert!(
            !opt_post_licm_js.contains("$b:")
                && opt_post_licm_js.contains("if (x !== null)")
                && pos_writes_post == 2,
            "expected post-LICM slot elision + redundant mid-loop spill pruning (exactly 2 f.pos = d):\n{opt_post_licm_js}"
        );

        let orig_post_js = jsast::stmt_to_string(&orig_post_licm).replace(
            "function fuse_post_licm_prune",
            "function orig_fuse_post_licm_prune",
        );
        let script = format!(
            r#"
{orig_post_js}
{opt_post_licm_js}
const SN = {{ sent: 1 }};
for (const [ptr, pos, end] of [
  [null, 0, 0],
  [{{ $b: [{{ dom: "d0" }}], $o: 0 }}, 0, 1],
  [{{ $b: [null, {{ dom: SN }}, {{ dom: "d2" }}, {{ dom: "d3" }}], $o: 0 }}, 0, 4],
  [{{ $b: [null, {{ dom: SN }}, null], $o: 0 }}, 0, 3],
  [{{ $b: [{{ dom: "pad" }}, null, {{ dom: SN }}, {{ dom: "d3" }}], $o: 1 }}, 0, 3],
]) {{
  const h1 = {{ iter: {{ pos, end, ptr }} }};
  const h2 = {{ iter: {{ pos, end, ptr }} }};
  const r1 = orig_fuse_post_licm_prune(h1, SN);
  const r2 = fuse_post_licm_prune(h2, SN);
  if (r1 !== r2 || h1.iter.pos !== h2.iter.pos) {{
    throw new Error(`post_licm mismatch: r=${{r1}}/${{r2}} pos=${{h1.iter.pos}}/${{h2.iter.pos}}`);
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
            "Node parity failed for post-LICM spill pruning:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn prune_redundant_bracketed_counter_spills_fails_closed() {
        // 1. Unsafe dynamic index `other[k]` remains -> MUST keep mid-loop `f.pos = d`.
        let mut neg_unsafe_idx = Stmt::FunctionDecl {
            name: "prune_neg_unsafe_idx".to_owned(),
            params: vec!["f".to_owned(), "other".to_owned(), "k".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("d".to_owned(), None),
                    ("o".to_owned(), Some(jsast::member(jsast::id("f"), "end"))),
                    ("w".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("d"),
                    jsast::member(jsast::id("f"), "pos"),
                ),
                Stmt::LoopForever(vec![
                    Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("o")),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("d"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("d"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::StrictNe, jsast::id("other"), Expr::Null),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("f"), "pos"),
                                jsast::id("d"),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("w"),
                                jsast::index(jsast::id("other"), jsast::id("k")),
                            ),
                        ],
                        None,
                    ),
                ]),
                jsast::assign_stmt(AssignTarget::member(jsast::id("f"), "pos"), jsast::id("d")),
                Stmt::Return(Some(jsast::id("w"))),
            ],
        };
        crate::lower::js::post_opt::run_speed_post_opts(&mut neg_unsafe_idx);
        let neg_unsafe_js = jsast::stmt_to_string(&neg_unsafe_idx);
        assert_eq!(
            neg_unsafe_js.matches("f.pos = d").count(),
            2,
            "unsafe dynamic index `other[k]` MUST preserve mid-loop `f.pos = d`:\n{neg_unsafe_js}"
        );

        //    (3b) Uncovered `break a;` relying on an earlier interior spill -> MUST keep it.
        let mut neg_uncovered_exit = Stmt::FunctionDecl {
            name: "prune_neg_uncovered".to_owned(),
            params: vec!["f".to_owned(), "arr".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("d".to_owned(), None),
                    ("o".to_owned(), Some(jsast::member(jsast::id("f"), "end"))),
                    ("x".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("d"),
                            jsast::member(jsast::id("f"), "pos"),
                        ),
                        Stmt::LoopForever(vec![
                            Stmt::If(
                                jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("o")),
                                vec![Stmt::Break(None)],
                                None,
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("d"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("d"), jsast::num(1.0)),
                                    jsast::num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::member(jsast::id("f"), "pos"),
                                jsast::id("d"),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("x"),
                                jsast::index(jsast::id("arr"), jsast::id("d")),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("x"), Expr::Null),
                                vec![Stmt::Break(Some("a".to_owned()))],
                                None,
                            ),
                        ]),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("f"), "pos"),
                            jsast::id("d"),
                        ),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("x"))),
            ],
        };
        crate::lower::js::post_opt::run_speed_post_opts(&mut neg_uncovered_exit);
        let neg_uncovered_js = jsast::stmt_to_string(&neg_uncovered_exit);
        assert_eq!(
            neg_uncovered_js.matches("f.pos = d").count(),
            2,
            "uncovered `break a` MUST fail closed and preserve earlier `f.pos = d`:\n{neg_uncovered_js}"
        );
    }
}
