//! Single-arm speculative loop statement sinking.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use mires_jsast::jsast::{self, AssignTarget, Expr, Stmt, TryVisit, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::ast_util::{
    any_local_expr_in_stmts, collect_written_idents_expr, collect_written_idents_stmts_with,
    expr_has_call, expr_mentions_any_local_ident, rt_shim_call, LocalRwSummary, LocalRwUsage,
    WriteScanMode,
};
use crate::lower::js::loop_opt::util::{expr_has_non_panic_call, stmts_have_non_panic_call};

use super::get_or_scan_rw;

// =================================================================================================
// Single-Arm Loop Statement Sinking
// =================================================================================================

pub(super) fn flatten_seq_expr_into(expr: Expr, out: &mut Vec<Stmt>) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                flatten_seq_expr_into(item, out);
            }
        }
        other => out.push(Stmt::ExprStmt(other)),
    }
}

pub(super) fn split_seq_stmts_in_block(block: &mut Vec<Stmt>) -> bool {
    let mut changed = false;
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
            changed = true;
            i += n;
            continue;
        }
        match &mut block[i] {
            Stmt::If(_, a, b) => {
                changed |= split_seq_stmts_in_block(a);
                if let Some(eb) = b {
                    changed |= split_seq_stmts_in_block(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                changed |= split_seq_stmts_in_block(b);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    changed |= split_seq_stmts_in_block(b);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= split_seq_stmts_in_block(c.body_mut());
                }
            }
            _ => {}
        }
        i += 1;
    }
    changed
}

/// Checks if `expr` is completely pure and non-throwing to sink into a branch (assuming no
/// referenced local or object property is mutated across the intervening statements).
pub(super) fn is_sinkable_pure_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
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
        Expr::Array(items) => items
            .iter()
            .all(|it| it.as_value().is_some_and(is_sinkable_pure_rhs)),
        // Member read on a pure base (`u.$b`, `C.$o`, `e.$l`) is pure when the base is non-null
        // (verified by caller or same-block def).
        Expr::Member(obj, prop) => {
            matches!(
                prop.as_str(),
                mires_jsast::ptr::BUF
                    | mires_jsast::ptr::OFF
                    | mires_jsast::ptr::LEN
                    | "buf"
                    | "len"
                    | "length"
            ) && is_sinkable_pure_rhs(obj)
        }
        _ => false,
    }
}

pub(super) fn expr_reads_any_member_or_index(expr: &Expr) -> bool {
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

/// Returns `true` when `expr` reads any non-local identifier (module-scope globals such as
/// `$__mires_i64_hi`, flat-ABI spill registers `$r1..$rN`, or mutable `static` bindings) that
/// an intervening function call could overwrite.
pub(super) fn expr_reads_non_local_ident(expr: &Expr, local_names: &HashSet<String>) -> bool {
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
    any_local_expr_in_stmts(stmts, |e| {
        matches!(e, Expr::Call(..) | Expr::New(..) | Expr::Raw(_))
    })
}

struct PropWriteScan;

impl TryVisit for PropWriteScan {
    type Break = ();
    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return ControlFlow::Continue(());
        }
        jsast::try_walk_stmt(self, stmt)
    }
    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        if matches!(expr, Expr::Arrow(..)) {
            return ControlFlow::Continue(());
        }
        if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
            if !matches!(lhs, AssignTarget::Ident(_)) {
                return ControlFlow::Break(());
            }
        }
        jsast::try_walk_expr(self, expr)
    }
}

fn expr_has_any_prop_write(expr: &Expr) -> bool {
    PropWriteScan.visit_expr(expr).is_break()
}

fn stmt_has_any_prop_write(stmt: &Stmt) -> bool {
    PropWriteScan.visit_stmt(stmt).is_break()
}

#[derive(Clone, Copy, Default)]
struct LoopSinkFeatures(u8);

impl LoopSinkFeatures {
    const SEQ: u8 = 1 << 0;
    const IF_ELSE: u8 = 1 << 1;
    const PURE_ASSIGN: u8 = 1 << 2;
    const ALL: u8 = Self::SEQ | Self::IF_ELSE | Self::PURE_ASSIGN;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }
    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
    #[inline]
    const fn is_empty(self) -> bool {
        self.0 == 0
    }
    #[inline]
    const fn all_set(self) -> bool {
        self.0 == Self::ALL
    }
}

fn scan_loop_sink_features(stmts: &[Stmt], local_names: &HashSet<String>) -> LoopSinkFeatures {
    struct Scanner<'a> {
        local_names: &'a HashSet<String>,
        in_loop: bool,
        out: LoopSinkFeatures,
    }
    impl Visit for Scanner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.out.all_set() || matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if !self.in_loop {
                if let Some(lp) = stmt.as_loop() {
                    self.in_loop = true;
                    self.visit_stmts(lp.body);
                    self.in_loop = false;
                    return;
                }
                jsast::walk_stmt(self, stmt);
                return;
            }
            match stmt {
                Stmt::ExprStmt(Expr::Seq(_)) => {
                    self.out.set(LoopSinkFeatures::SEQ);
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
                    if !self.out.has(LoopSinkFeatures::PURE_ASSIGN)
                        && self.local_names.contains(dst)
                        && is_sinkable_pure_rhs(rhs)
                        && !expr_reads_any_member_or_index(rhs)
                    {
                        self.out.set(LoopSinkFeatures::PURE_ASSIGN);
                    }
                }
                Stmt::If(_, a, b) => {
                    if b.is_some() {
                        self.out.set(LoopSinkFeatures::IF_ELSE);
                    }
                    self.visit_stmts(a);
                    if let Some(eb) = b {
                        self.visit_stmts(eb);
                    }
                }
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    self.visit_stmts(b);
                }
                Stmt::Labeled(_, inner) => {
                    self.visit_stmt(inner);
                }
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        self.visit_stmts(c.body());
                    }
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                _ => {}
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut scanner = Scanner {
        local_names,
        in_loop: false,
        out: LoopSinkFeatures::default(),
    };
    scanner.visit_stmts(stmts);
    scanner.out
}

/// Tallies local identifier reads in `stmts` (matching [`ast_util::count_ident_reads_stmts`]),
/// borrowing keys directly from `local_names` to avoid `String` allocations.
fn tally_local_reads_stmts<'a>(
    stmts: &[Stmt],
    local_names: &'a HashSet<String>,
    out: &mut HashMap<&'a str, usize>,
) {
    struct Tally<'a, 'b> {
        local_names: &'a HashSet<String>,
        out: &'b mut HashMap<&'a str, usize>,
    }
    impl Visit for Tally<'_, '_> {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(id) => {
                    if let Some(key) = self.local_names.get(id.as_str()) {
                        *self.out.entry(key.as_str()).or_insert(0) += 1;
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    jsast::walk_assign_target(self, lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        if let Some(key) = self.local_names.get(id.as_str()) {
                            *self.out.entry(key.as_str()).or_insert(0) += 1;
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
    Tally { local_names, out }.visit_stmts(stmts);
}

struct LocalReadCollector<'a, 'b> {
    local_names: &'a HashSet<String>,
    out: &'b mut HashSet<&'a str>,
}

impl Visit for LocalReadCollector<'_, '_> {
    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(id) => {
                if let Some(key) = self.local_names.get(id.as_str()) {
                    self.out.insert(key.as_str());
                }
            }
            Expr::Assign(lhs, rhs) => {
                jsast::walk_assign_target(self, lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(id) = lhs {
                    if let Some(key) = self.local_names.get(id.as_str()) {
                        self.out.insert(key.as_str());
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

fn collect_local_reads_expr<'a>(
    expr: &Expr,
    local_names: &'a HashSet<String>,
    out: &mut HashSet<&'a str>,
) {
    LocalReadCollector { local_names, out }.visit_expr(expr);
}

fn collect_local_reads_stmt<'a>(
    stmt: &Stmt,
    local_names: &'a HashSet<String>,
    out: &mut HashSet<&'a str>,
) {
    LocalReadCollector { local_names, out }.visit_stmt(stmt);
}

#[derive(Clone, Copy, Default)]
struct BetweenFlags(u8);

impl BetweenFlags {
    const HAS_ANY_CALL: u8 = 1 << 0;
    const HAS_NON_PANIC_CALL: u8 = 1 << 1;
    const HAS_PROP_WRITE: u8 = 1 << 2;
    const HAS_SLICE_SFP: u8 = 1 << 3;
    const HAS_BYTE_SLICE_REF: u8 = 1 << 4;
    const HAS_OTHER_SLICE_CALL: u8 = 1 << 5;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }
    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Incrementally maintained summary of `cond` plus all kept statements strictly between candidate
/// `k` and the target `if`/`else` statement `i`, replacing O(B) per-candidate cloning and rescans.
struct BetweenState<'a> {
    reads: HashSet<&'a str>,
    written: HashSet<String>,
    flags: BetweenFlags,
}

impl<'a> BetweenState<'a> {
    fn from_cond(cond: &Expr, local_names: &'a HashSet<String>) -> Self {
        let mut reads = HashSet::new();
        collect_local_reads_expr(cond, local_names, &mut reads);
        let mut written = HashSet::new();
        collect_written_idents_expr(cond, &mut written);
        let mut flags = BetweenFlags::default();
        if expr_has_call(cond) {
            flags.set(BetweenFlags::HAS_ANY_CALL);
        }
        if expr_has_non_panic_call(cond) {
            flags.set(BetweenFlags::HAS_NON_PANIC_CALL);
        }
        if expr_has_any_prop_write(cond) {
            flags.set(BetweenFlags::HAS_PROP_WRITE);
        }
        Self {
            reads,
            written,
            flags,
        }
    }

    fn record_kept_stmt(&mut self, stmt: &Stmt, local_names: &'a HashSet<String>) {
        collect_local_reads_stmt(stmt, local_names, &mut self.reads);
        collect_written_idents_stmts_with(
            std::slice::from_ref(stmt),
            &mut self.written,
            WriteScanMode::ALL,
        );
        if !self.flags.has(BetweenFlags::HAS_ANY_CALL)
            && stmts_have_any_call(std::slice::from_ref(stmt))
        {
            self.flags.set(BetweenFlags::HAS_ANY_CALL);
        }
        if !self.flags.has(BetweenFlags::HAS_NON_PANIC_CALL)
            && stmts_have_non_panic_call(std::slice::from_ref(stmt))
        {
            self.flags.set(BetweenFlags::HAS_NON_PANIC_CALL);
        }
        if !self.flags.has(BetweenFlags::HAS_PROP_WRITE) && stmt_has_any_prop_write(stmt) {
            self.flags.set(BetweenFlags::HAS_PROP_WRITE);
        }
        // Track slice-helper call domination (skipped once a non-slice call already poisoned it).
        if !self.flags.has(BetweenFlags::HAS_OTHER_SLICE_CALL) {
            struct SliceCallScan<'b>(&'b mut BetweenFlags);
            impl Visit for SliceCallScan<'_> {
                fn visit_stmt(&mut self, stmt: &Stmt) {
                    if !self.0.has(BetweenFlags::HAS_OTHER_SLICE_CALL)
                        && !matches!(stmt, Stmt::FunctionDecl { .. })
                    {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                fn visit_expr(&mut self, expr: &Expr) {
                    if self.0.has(BetweenFlags::HAS_OTHER_SLICE_CALL)
                        || matches!(expr, Expr::Arrow(..))
                    {
                        return;
                    }
                    if let Expr::Call(..) = expr {
                        match rt_shim_call(expr) {
                            Some((ShimHelper::SliceFromParts | ShimHelper::Sfp, _)) => {
                                self.0.set(BetweenFlags::HAS_SLICE_SFP);
                            }
                            Some((ShimHelper::ByteSliceRef, _)) => {
                                self.0.set(BetweenFlags::HAS_BYTE_SLICE_REF);
                            }
                            _ => {
                                self.0.set(BetweenFlags::HAS_OTHER_SLICE_CALL);
                                return;
                            }
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
            }
            SliceCallScan(&mut self.flags).visit_stmt(stmt);
        }
    }

    /// Checks whether a speculative `__rt.slice_from_parts`/`__rt.sfp`/`__rt.byte_slice_ref` call
    /// is dominated in side-effects by another call of the same kind in kept statements between
    /// `k` and `i`.
    fn dominates_speculative_slice_call(&self, rhs: &Expr) -> bool {
        if self.flags.has(BetweenFlags::HAS_OTHER_SLICE_CALL) {
            return false;
        }
        let Some((helper, args)) = rt_shim_call(rhs) else {
            return false;
        };
        let has_matching = match helper {
            ShimHelper::SliceFromParts | ShimHelper::Sfp => {
                self.flags.has(BetweenFlags::HAS_SLICE_SFP)
            }
            ShimHelper::ByteSliceRef => self.flags.has(BetweenFlags::HAS_BYTE_SLICE_REF),
            _ => return false,
        };
        has_matching
            && args
                .iter()
                .all(|a| a.as_value().is_some_and(is_sinkable_pure_rhs))
    }
}

fn is_candidate_sink_assign(
    stmt: &Stmt,
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = stmt else {
        return false;
    };
    if !local_names.contains(dst)
        || !usage
            .get(dst)
            .is_some_and(|u| u.reads > 0 && !u.in_closure && !u.shadowed)
    {
        return false;
    }
    is_sinkable_pure_rhs(rhs)
        || matches!(
            rt_shim_call(rhs),
            Some((
                ShimHelper::SliceFromParts | ShimHelper::Sfp | ShimHelper::ByteSliceRef,
                _
            ))
        )
}

/// Sinks dead-on-hot-path speculative pure definitions and slice wrapper allocations (`split_at`,
/// `split_first`) inside loop bodies into the single `if`/`else` arm that actually consumes them,
/// and prunes newly-dead zero-read pure local assignments.
pub(super) fn sink_speculative_loop_stmts(
    stmts: &mut [Stmt],
    local_names: &HashSet<String>,
    cached_rw: &mut Option<LocalRwSummary>,
) -> bool {
    let features = scan_loop_sink_features(stmts, local_names);
    if features.is_empty() {
        return false;
    }

    // First ensure `Expr::Seq` statements inside loops are split so `A = ..., B = ...;` can sink
    // `A` independently of `B`.
    let mut seq_changed = false;
    if features.has(LoopSinkFeatures::SEQ) {
        struct SeqSplit<'a>(&'a mut bool);
        impl VisitMut for SeqSplit<'_> {
            fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                if matches!(s, Stmt::FunctionDecl { .. }) {
                    return;
                }
                if let Some(lp) = s.as_loop_mut() {
                    *self.0 |= split_seq_stmts_in_block(lp.body);
                    return;
                }
                jsast::walk_stmt_mut(self, s);
            }
            fn visit_expr_mut(&mut self, _: &mut Expr) {}
        }
        SeqSplit(&mut seq_changed).visit_stmts_mut(stmts);
        if seq_changed {
            *cached_rw = None;
        }
    }

    let rw = get_or_scan_rw(cached_rw, stmts, local_names);
    if rw.has_raw {
        return seq_changed;
    }

    let mut sunk_any = false;
    if features.has(LoopSinkFeatures::IF_ELSE) {
        struct LoopSinker<'a> {
            local_names: &'a HashSet<String>,
            usage: &'a HashMap<String, LocalRwUsage>,
            sunk_any: &'a mut bool,
        }
        impl VisitMut for LoopSinker<'_> {
            fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
                if matches!(stmt, Stmt::FunctionDecl { .. }) {
                    return;
                }
                if let Some(lp) = stmt.as_loop_mut() {
                    *self.sunk_any |= sink_in_loop_block(lp.body, self.local_names, self.usage);
                    return;
                }
                jsast::walk_stmt_mut(self, stmt);
            }
            fn visit_expr_mut(&mut self, _: &mut Expr) {}
        }
        LoopSinker {
            local_names,
            usage: &rw.usage,
            sunk_any: &mut sunk_any,
        }
        .visit_stmts_mut(stmts);
        if sunk_any {
            *cached_rw = None;
        }
    }

    // Final dead-pure-local sweep inside loops (cleaning up object literals like `h`, `v`, `B`
    // whose field reads were scalarized above and now have 0 remaining reads).
    if !sunk_any && !seq_changed && !features.has(LoopSinkFeatures::PURE_ASSIGN) {
        return false;
    }
    let final_rw = get_or_scan_rw(cached_rw, stmts, local_names);
    if final_rw.has_raw {
        return seq_changed || sunk_any;
    }
    let final_usage = &final_rw.usage;

    let has_dead_local = final_usage
        .iter()
        .any(|(k, u)| local_names.contains(k) && u.reads == 0 && !u.in_closure && !u.shadowed);
    if !has_dead_local {
        return seq_changed || sunk_any;
    }

    let mut pruned_any = false;
    struct DeadPureSweep<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, LocalRwUsage>,
        pruned_any: &'a mut bool,
    }
    impl DeadPureSweep<'_> {
        fn prune_block(&mut self, block: &mut Vec<Stmt>) {
            let before = block.len();
            block.retain(|s| {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = s {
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
                true
            });
            if block.len() != before {
                *self.pruned_any = true;
            }
            for s in block.iter_mut() {
                match s {
                    Stmt::If(_, a, b) => {
                        self.prune_block(a);
                        if let Some(eb) = b {
                            self.prune_block(eb);
                        }
                    }
                    Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                        self.prune_block(b);
                    }
                    Stmt::Labeled(_, inner) => match inner.as_mut() {
                        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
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
        usage: final_usage,
        pruned_any: &mut pruned_any,
    }
    .visit_stmts_mut(stmts);
    if pruned_any {
        *cached_rw = None;
    }
    seq_changed || sunk_any || pruned_any
}

/// Computes which statements in `prefix = &block[..i]` can sink into `then` or `else` of
/// `block[i] = Stmt::If(cond, then_b, Some(else_b))`, returning `(sunk_then_rev, sunk_else_rev,
/// removed_indices_desc)` without cloning any AST nodes.
fn plan_sinks_before_if_else(
    prefix: &[Stmt],
    first_cand: usize,
    cond_ref: &Expr,
    then_ref: &[Stmt],
    else_ref: &[Stmt],
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut then_reads: HashMap<&str, usize> = HashMap::new();
    let mut else_reads: HashMap<&str, usize> = HashMap::new();
    tally_local_reads_stmts(then_ref, local_names, &mut then_reads);
    tally_local_reads_stmts(else_ref, local_names, &mut else_reads);

    let mut between = BetweenState::from_cond(cond_ref, local_names);
    let mut sunk_then_rev: Vec<usize> = Vec::new();
    let mut sunk_else_rev: Vec<usize> = Vec::new();
    let mut removed_indices: Vec<usize> = Vec::new();

    let mut k = prefix.len();
    while k > first_cand {
        k -= 1;
        let sink_decision = (|| -> Option<bool> {
            let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = &prefix[k] else {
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
            // arm (`then` OR `else`) and NOT in `cond` or `kept_between`.
            let reads_then = then_reads.get(dst.as_str()).copied().unwrap_or(0);
            let reads_else = else_reads.get(dst.as_str()).copied().unwrap_or(0);
            let target_is_then = if reads_then == u.reads && reads_else == 0 {
                true
            } else if reads_else == u.reads && reads_then == 0 {
                false
            } else {
                return None;
            };
            if between.reads.contains(dst.as_str()) {
                return None;
            }
            let pure = is_sinkable_pure_rhs(rhs);
            let dom_slice = !pure && between.dominates_speculative_slice_call(rhs);
            if !pure && !dom_slice {
                return None;
            }
            // Ensure neither `dst` itself (WAW hazard: e.g. `had_errors = false` sunk past
            // an inner loop setting `had_errors = true`) nor any operand read by `rhs` is
            // overwritten in `between` or `cond`.
            if between.written.contains(dst) || expr_mentions_any_local_ident(rhs, &between.written)
            {
                return None;
            }
            if expr_reads_non_local_ident(rhs, local_names)
                && between.flags.has(BetweenFlags::HAS_ANY_CALL)
            {
                return None;
            }
            if expr_reads_any_member_or_index(rhs)
                && (between.flags.has(BetweenFlags::HAS_PROP_WRITE)
                    || between.flags.has(BetweenFlags::HAS_NON_PANIC_CALL))
            {
                return None;
            }
            Some(target_is_then)
        })();

        if let Some(target_is_then) = sink_decision {
            if target_is_then {
                tally_local_reads_stmts(
                    std::slice::from_ref(&prefix[k]),
                    local_names,
                    &mut then_reads,
                );
                sunk_then_rev.push(k);
            } else {
                tally_local_reads_stmts(
                    std::slice::from_ref(&prefix[k]),
                    local_names,
                    &mut else_reads,
                );
                sunk_else_rev.push(k);
            }
            removed_indices.push(k);
        } else if k > first_cand {
            between.record_kept_stmt(&prefix[k], local_names);
        }
    }
    (sunk_then_rev, sunk_else_rev, removed_indices)
}

pub(super) fn sink_in_loop_block(
    block: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    let mut sunk_any = false;
    let mut i = 0usize;
    while i < block.len() {
        if i > 0 && matches!(&block[i], Stmt::If(_, _, Some(_))) {
            let (prefix, rest) = block.split_at(i);
            if let Some(first_cand) = prefix
                .iter()
                .position(|s| is_candidate_sink_assign(s, local_names, usage))
            {
                let Stmt::If(cond_ref, then_ref, Some(else_ref)) = &rest[0] else {
                    unreachable!()
                };
                let (sunk_then_rev, sunk_else_rev, removed_indices) = plan_sinks_before_if_else(
                    prefix,
                    first_cand,
                    cond_ref,
                    then_ref,
                    else_ref,
                    local_names,
                    usage,
                );

                if !removed_indices.is_empty() {
                    sunk_any = true;
                    let mut sunk_then: Vec<Stmt> = Vec::with_capacity(sunk_then_rev.len());
                    for &idx in sunk_then_rev.iter().rev() {
                        sunk_then.push(std::mem::replace(&mut block[idx], Stmt::Block(Vec::new())));
                    }
                    let mut sunk_else: Vec<Stmt> = Vec::with_capacity(sunk_else_rev.len());
                    for &idx in sunk_else_rev.iter().rev() {
                        sunk_else.push(std::mem::replace(&mut block[idx], Stmt::Block(Vec::new())));
                    }
                    if let Stmt::If(_, then_b, Some(else_b)) = &mut block[i] {
                        if !sunk_then.is_empty() {
                            then_b.splice(0..0, sunk_then);
                        }
                        if !sunk_else.is_empty() {
                            else_b.splice(0..0, sunk_else);
                        }
                    }
                    // `removed_indices` is strictly descending; sweep in one O(B) pass.
                    let removed_count = removed_indices.len();
                    let mut rm_iter = removed_indices.iter().rev().copied().peekable();
                    let mut idx = 0usize;
                    block.retain(|_| {
                        let keep = if rm_iter.peek() == Some(&idx) {
                            rm_iter.next();
                            false
                        } else {
                            true
                        };
                        idx += 1;
                        keep
                    });
                    i -= removed_count;
                }
            }
        }

        // Recurse top-down into nested blocks so newly-sunk statements cascade into inner branches.
        match &mut block[i] {
            Stmt::If(_, then_b, else_b) => {
                sunk_any |= sink_in_loop_block(then_b, local_names, usage);
                if let Some(eb) = else_b {
                    sunk_any |= sink_in_loop_block(eb, local_names, usage);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                sunk_any |= sink_in_loop_block(b, local_names, usage);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    sunk_any |= sink_in_loop_block(b, local_names, usage);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    sunk_any |= sink_in_loop_block(c.body_mut(), local_names, usage);
                }
            }
            _ => {}
        }
        i += 1;
    }
    sunk_any
}
