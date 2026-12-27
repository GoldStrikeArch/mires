//! Loop-invariant field-property and slice-property candidate analysis and hoisting.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use crate::item::JsName;
use crate::lower::js::ast_util::{
    alloc_fresh_local, collect_written_idents_expr, collect_written_idents_stmts_with,
    is_panic_callee, rt_shim_call, rt_shim_member, stmts_definitely_diverge, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    expr_has_non_panic_call, expr_is_proven_int32_or_u32, extract_iter0_then_body_mut,
    is_nv_buf_realloc_helper, is_pure_char_callee, is_pure_math_callee_ext,
    is_readonly_shim_helper, loop_guaranteed_iter0_body, prop_name_written,
    stmts_have_non_panic_call, DYNAMIC_PROP_WRITE_WILDCARD,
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
    invariant_resolve_fn_addrs: Vec<String>,
    pub(super) flags: ScannedLoopFlags,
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
                    true,
                    initial_scan.analysis.has_non_panic || initial_scan.analysis.has_mutating_call,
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
            inner_st.fresh_unaliased_objs = initial_scan.analysis.loop_fresh_objs.clone();
            inner_st.fresh_unaliased_bufs = initial_scan.analysis.loop_fresh_bufs.clone();
            inner_st.invalidate_effects(written, prop_w, has_call);
            hoist_props_in_block(lp.body, cx, &mut inner_st);
        }

        scan_loop(stmts, i, cx.local_names, cx.readonly_callees, state)
    } else {
        // Try guarded loop specialization (`tail_place_dynamic_untracked` + vtable PIC or
        // `Map.prototype.get` / `Set.prototype.has` loops) before bailing out on mutating calls.
        if initial_scan.analysis.has_mutating_call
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
    if cx.local_names.contains("ArrayBuffer") || cx.local_names.contains("Array") {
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
    if disjoint_elem_reads.is_empty() && total_col_uses < 2 {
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
}
