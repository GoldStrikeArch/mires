//! Shared JavaScript AST traversal and query utilities built on [`jsast::Visit`] / [`jsast::VisitMut`].

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{
    self, try_walk_assign_target, try_walk_expr, try_walk_stmt, walk_assign_target,
    walk_assign_target_mut, walk_block_mut, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut,
    ArgOrElem, ArrowBody, AssignTarget, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut,
};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::types::{TypeId, TypeTable};

/// Canonical JavaScript TypedArray element kind for ES2018 numeric typed arrays.
///
/// Single source of truth for TypedArray constructor names (`Uint8Array`..`Float64Array`),
/// numeric runtime kind tags (`0..=7`), and the corresponding `NativeVec` [`ShimHelper`]s
/// (`nv_grow_*`, `nv_with_cap_*`, `nv_zeroed_*`, `nv_reserve_*`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) enum TypedArrayKind {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    F64 = 7,
}

impl TypedArrayKind {
    /// All 8 canonical ES2018 numeric TypedArray kinds in wire/tag order (`0..=7`).
    #[cfg(test)]
    pub(crate) const ALL: [Self; 8] = [
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::F32,
        Self::F64,
    ];

    /// Converts the raw `0..=7` kind discriminant (e.g. from `analysis::heap::native_vec_ta_kind`).
    #[must_use]
    pub(crate) const fn from_raw_kind(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::F64),
            _ => None,
        }
    }

    /// Resolves the canonical TypedArray backing kind for a `Vec<T, Global>` element type.
    #[must_use]
    pub(crate) fn from_native_vec_elem(
        table: &TypeTable,
        interns: &Interns,
        elem: TypeId,
    ) -> Option<Self> {
        crate::analysis::heap::native_vec_ta_kind(table, interns, elem)
            .and_then(Self::from_raw_kind)
    }

    /// Decodes an ES2018 numeric TypedArray constructor name (e.g. `"Uint8Array"`).
    #[must_use]
    pub(crate) fn from_ctor_name(name: &str) -> Option<Self> {
        match name {
            "Uint8Array" => Some(Self::U8),
            "Int8Array" => Some(Self::I8),
            "Uint16Array" => Some(Self::U16),
            "Int16Array" => Some(Self::I16),
            "Uint32Array" => Some(Self::U32),
            "Int32Array" => Some(Self::I32),
            "Float32Array" => Some(Self::F32),
            "Float64Array" => Some(Self::F64),
            _ => None,
        }
    }

    /// Numeric discriminant (`0..=7`) passed to polymorphic `runtime/shim.js` helpers
    /// (`nv_from_raw_ta`, `nv_try_reserve_ta`, `nv_shrink_ta`, `_nv_et`).
    #[must_use]
    pub(crate) const fn raw_tag(self) -> u8 {
        self as u8
    }

    /// JavaScript TypedArray constructor name (e.g. `"Uint8Array"`).
    #[must_use]
    pub(crate) const fn ctor_name(self) -> &'static str {
        match self {
            Self::U8 => "Uint8Array",
            Self::I8 => "Int8Array",
            Self::U16 => "Uint16Array",
            Self::I16 => "Int16Array",
            Self::U32 => "Uint32Array",
            Self::I32 => "Int32Array",
            Self::F32 => "Float32Array",
            Self::F64 => "Float64Array",
        }
    }

    /// Short element-type suffix (`"u8"`..`"f64"`).
    #[must_use]
    pub(crate) const fn suffix(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// `NativeVec` single-element grow helper (`__rt.nv_grow_*`).
    #[must_use]
    pub(crate) const fn grow_helper(self) -> ShimHelper {
        match self {
            Self::U8 => ShimHelper::NvGrowU8,
            Self::I8 => ShimHelper::NvGrowI8,
            Self::U16 => ShimHelper::NvGrowU16,
            Self::I16 => ShimHelper::NvGrowI16,
            Self::U32 => ShimHelper::NvGrowU32,
            Self::I32 => ShimHelper::NvGrowI32,
            Self::F32 => ShimHelper::NvGrowF32,
            Self::F64 => ShimHelper::NvGrowF64,
        }
    }

    /// `NativeVec` capacity preallocation helper (`__rt.nv_with_cap_*`).
    #[must_use]
    pub(crate) const fn with_cap_helper(self) -> ShimHelper {
        match self {
            Self::U8 => ShimHelper::NvWithCapU8,
            Self::I8 => ShimHelper::NvWithCapI8,
            Self::U16 => ShimHelper::NvWithCapU16,
            Self::I16 => ShimHelper::NvWithCapI16,
            Self::U32 => ShimHelper::NvWithCapU32,
            Self::I32 => ShimHelper::NvWithCapI32,
            Self::F32 => ShimHelper::NvWithCapF32,
            Self::F64 => ShimHelper::NvWithCapF64,
        }
    }

    /// `NativeVec` zeroed allocation helper (`__rt.nv_zeroed_*`).
    #[must_use]
    pub(crate) const fn zeroed_helper(self) -> ShimHelper {
        match self {
            Self::U8 => ShimHelper::NvZeroedU8,
            Self::I8 => ShimHelper::NvZeroedI8,
            Self::U16 => ShimHelper::NvZeroedU16,
            Self::I16 => ShimHelper::NvZeroedI16,
            Self::U32 => ShimHelper::NvZeroedU32,
            Self::I32 => ShimHelper::NvZeroedI32,
            Self::F32 => ShimHelper::NvZeroedF32,
            Self::F64 => ShimHelper::NvZeroedF64,
        }
    }

    /// `NativeVec` reserve helper (`__rt.nv_reserve_*`).
    #[must_use]
    pub(crate) const fn reserve_helper(self) -> ShimHelper {
        match self {
            Self::U8 => ShimHelper::NvReserveU8,
            Self::I8 => ShimHelper::NvReserveI8,
            Self::U16 => ShimHelper::NvReserveU16,
            Self::I16 => ShimHelper::NvReserveI16,
            Self::U32 => ShimHelper::NvReserveU32,
            Self::I32 => ShimHelper::NvReserveI32,
            Self::F32 => ShimHelper::NvReserveF32,
            Self::F64 => ShimHelper::NvReserveF64,
        }
    }

    /// Builds `new <TypedArray>(arg)`.
    #[must_use]
    pub(crate) fn new_expr(self, arg: Expr) -> Expr {
        jsast::new(jsast::id(self.ctor_name()), vec![arg])
    }
}

// =================================================================================================
// Literal, atom, and callee predicates
// =================================================================================================

/// Whether `expr` is a simple atomic value (identifier or primitive literal) that is free and
/// side-effect-free to re-read.
pub fn is_simple_atom(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_)
            | Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::BigInt(_)
    )
}

/// Whether `expr` is a pure atomic value or negated numeric literal (e.g. `-1`, represented as
/// `Unary(Neg, Num)`), safe to re-read without side effects or hidden identifier dependencies.
pub fn is_pure_atom(expr: &Expr) -> bool {
    is_simple_atom(expr)
        || matches!(
            expr,
            Expr::Unary(UnOp::Neg, inner) if matches!(inner.as_ref(), Expr::Num(_) | Expr::RawNum(_))
        )
}

/// Whether `expr` is a numeric literal equal to `0` (`+0`, `-0`, or `RawNum("0")`).
pub fn is_zero_num(expr: &Expr) -> bool {
    matches!(expr, Expr::Num(n) if *n == 0.0) || matches!(expr, Expr::RawNum(s) if s == "0")
}

/// Whether `expr` is a positive zero literal (`+0`, rejecting `-0.0`, or `RawNum("0")`).
///
/// Unlike [`is_zero_num`], this rejects `-0.0`, which is required for IEEE-754-exact
/// simplifications such as `0 + x`, `0 - x`, and index offset folding.
pub fn is_pos_zero(expr: &Expr) -> bool {
    match expr {
        Expr::Num(n) => *n == 0.0 && !n.is_sign_negative(),
        Expr::RawNum(s) => s == "0",
        _ => false,
    }
}

/// Whether `expr` is a numeric literal equal to `1` (`1` or `RawNum("1")`).
pub fn is_one_num(expr: &Expr) -> bool {
    matches!(expr, Expr::Num(n) if *n == 1.0) || matches!(expr, Expr::RawNum(s) if s == "1")
}

/// If `expr` is a numeric `f64` literal (optionally negated via unary `-`), returns its value.
pub fn exact_f64_lit(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Num(n) => Some(*n),
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) => Some(-*n),
            _ => None,
        },
        _ => None,
    }
}

/// If `expr` is an exact IEEE-754 safe integer literal (`-(2^53 - 1)..=(2^53 - 1)`),
/// optionally negated via unary `-`, returns its `i64` value.
pub fn exact_int_lit(expr: &Expr) -> Option<i64> {
    const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
    const MAX_SAFE_I64: i64 = 9_007_199_254_740_991;
    match expr {
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(n) =>
        {
            Some(*n as i64)
        }
        Expr::RawNum(s) => s
            .parse::<i64>()
            .ok()
            .filter(|v| (-MAX_SAFE_I64..=MAX_SAFE_I64).contains(v)),
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n)
                if n.is_finite()
                    && n.fract() == 0.0
                    && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(n) =>
            {
                Some(-(*n as i64))
            }
            Expr::RawNum(s) => s
                .parse::<i64>()
                .ok()
                .and_then(i64::checked_neg)
                .filter(|v| (-MAX_SAFE_I64..=MAX_SAFE_I64).contains(v)),
            _ => None,
        },
        _ => None,
    }
}

/// If `expr` is an exact signed 32-bit integer literal, returns its `i32` value.
pub fn exact_i32(expr: &Expr) -> Option<i32> {
    exact_int_lit(expr).and_then(|v| i32::try_from(v).ok())
}

/// If `expr` is an exact unsigned 32-bit integer literal, returns its `u32` value.
pub fn exact_u32(expr: &Expr) -> Option<u32> {
    exact_int_lit(expr).and_then(|v| u32::try_from(v).ok())
}

/// If `expr` is an exact 32-bit integer literal (signed or unsigned), returns its two's-complement
/// `i32` bit pattern.
pub fn to_i32_bits(expr: &Expr) -> Option<i32> {
    exact_i32(expr).or_else(|| exact_u32(expr).map(|u| u as i32))
}

/// Builds a canonical JS numeric literal expression for `v` (using unary `-` for negative values).
pub fn num_expr_i32(v: i32) -> Expr {
    if v < 0 {
        Expr::Unary(UnOp::Neg, Box::new(Expr::Num(-(v as f64))))
    } else {
        Expr::Num(v as f64)
    }
}

/// If `expr` is an exact byte literal (`0..=255`), returns its `u8` value.
pub fn exact_u8(expr: &Expr) -> Option<u8> {
    exact_int_lit(expr).and_then(|v| u8::try_from(v).ok())
}

/// If `expr` is `<ident>.<prop>` matching `prop`, returns `Some(ident)`.
pub fn ident_member<'a>(expr: &'a Expr, prop: &str) -> Option<&'a str> {
    match expr {
        Expr::Member(obj, p) if p == prop => match obj.as_ref() {
            Expr::Ident(name) => Some(name.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// If `callee` is `__rt.<method>`, returns `Some(method)`.
pub fn rt_member(callee: &Expr) -> Option<&str> {
    match callee {
        Expr::Member(obj, method) if matches!(obj.as_ref(), Expr::Ident(rt) if rt == "__rt") => {
            Some(method.as_str())
        }
        _ => None,
    }
}

/// If `expr` is `__rt.<method>(args...)`, returns `Some((method, args))`.
pub fn rt_call(expr: &Expr) -> Option<(&str, &[ArgOrElem])> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    Some((rt_member(callee)?, args.as_slice()))
}

/// Calls a canonical `__rt.<helper>(args...)` runtime shim function from [`ShimHelper`].
#[inline]
pub(crate) fn call_rt(helper: ShimHelper, args: Vec<Expr>) -> Expr {
    jsast::rt_call(helper.name(), args)
}

/// References a canonical `__rt.<helper>` runtime member/table from [`ShimHelper`].
#[inline]
pub(crate) fn rt_member_expr(helper: ShimHelper) -> Expr {
    jsast::member(jsast::id("__rt"), helper.name())
}

/// If `callee` is `__rt.<helper>` matching a canonical [`ShimHelper`], returns `Some(helper)`.
#[inline]
pub(crate) fn rt_shim_member(callee: &Expr) -> Option<ShimHelper> {
    rt_member(callee).and_then(ShimHelper::from_name)
}

/// If `expr` is `__rt.<helper>(args...)` matching a canonical [`ShimHelper`], returns
/// `Some((helper, args))`.
#[inline]
pub(crate) fn rt_shim_call(expr: &Expr) -> Option<(ShimHelper, &[ArgOrElem])> {
    let (name, args) = rt_call(expr)?;
    Some((ShimHelper::from_name(name)?, args))
}

/// If `callee` is `Math.<method>`, returns `Some(method)`.
pub fn math_member(callee: &Expr) -> Option<&str> {
    match callee {
        Expr::Member(obj, method) if matches!(obj.as_ref(), Expr::Ident(m) if m == "Math") => {
            Some(method.as_str())
        }
        _ => None,
    }
}

/// If `expr` is `Math.<method>(args...)`, returns `Some((method, args))`.
pub fn math_call(expr: &Expr) -> Option<(&str, &[ArgOrElem])> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    Some((math_member(callee)?, args.as_slice()))
}

/// Whether `callee` is a side-effect-free `Math.{imul, clz32, abs, min, max}` builtin.
pub fn is_pure_math_callee(callee: &Expr) -> bool {
    matches!(
        math_member(callee),
        Some("imul" | "clz32" | "abs" | "min" | "max")
    )
}

/// Whether `callee` names a Rust `core::panicking::*` diverging helper.
pub fn is_panic_callee(callee: &Expr) -> bool {
    matches!(callee, Expr::Ident(name) if name.starts_with("core$panicking$"))
}

/// Logically negates a boolean condition, unwrapping an outer `!` when present.
pub fn negate_bool_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::Unary(UnOp::Not, inner) => (**inner).clone(),
        other => Expr::Unary(UnOp::Not, Box::new(other.clone())),
    }
}

// =================================================================================================
// Structural & side-effect queries
// =================================================================================================

/// Whether `expr` mentions identifier `target` (conservatively `true` for `Expr::Raw`).
pub fn expr_mentions_ident(expr: &Expr, target: &str) -> bool {
    struct Finder<'a>(&'a str);
    impl TryVisit for Finder<'_> {
        type Break = ();
        fn visit_assign_target(&mut self, target: &AssignTarget) -> ControlFlow<()> {
            if matches!(target, AssignTarget::Ident(id) if id == self.0) {
                return ControlFlow::Break(());
            }
            try_walk_assign_target(self, target)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Ident(id) if id == self.0 => ControlFlow::Break(()),
                Expr::Raw(_) => ControlFlow::Break(()),
                _ => try_walk_expr(self, expr),
            }
        }
    }
    Finder(target).visit_expr(expr).is_break()
}

/// Whether `expr` mentions any identifier in `set` outside nested `Expr::Arrow` bodies
/// (conservatively `true` for `Expr::Raw`).
pub fn expr_mentions_any_local_ident(expr: &Expr, set: &HashSet<String>) -> bool {
    struct Finder<'a>(&'a HashSet<String>);
    impl TryVisit for Finder<'_> {
        type Break = ();
        fn visit_assign_target(&mut self, target: &AssignTarget) -> ControlFlow<()> {
            if matches!(target, AssignTarget::Ident(id) if self.0.contains(id)) {
                return ControlFlow::Break(());
            }
            try_walk_assign_target(self, target)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Ident(id) if self.0.contains(id) => ControlFlow::Break(()),
                Expr::Raw(_) => ControlFlow::Break(()),
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => try_walk_expr(self, expr),
            }
        }
    }
    Finder(set).visit_expr(expr).is_break()
}

/// Whether `expr` writes `target` via assignment or compound assignment (conservatively `true` for
/// `Expr::Raw`; skips writes shadowed inside nested `Expr::Arrow` / `Stmt::FunctionDecl`).
#[cfg(test)]
pub fn expr_writes_ident(expr: &Expr, target: &str) -> bool {
    let mut written = false;
    let res = visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _kind, ctx| {
        if name == target && ctx.scope.targets_outer() {
            written = true;
        }
    });
    written || res.has_raw
}

/// Whether `expr` reads `target` (excluding plain assignment LHS `target = ...`).
pub fn expr_reads_ident(expr: &Expr, target: &str) -> bool {
    count_ident_reads_expr(expr, target) > 0
}

/// Whether `stmts` reads `target` (excluding plain assignment LHS `target = ...`).
pub fn stmts_read_ident(stmts: &[Stmt], target: &str) -> bool {
    count_ident_reads_stmts(stmts, target) > 0
}

/// Whether evaluating `expr` directly invokes a call, constructor (`new`), or verbatim JS fragment.
/// Does not descend into `Expr::Arrow` bodies (creating an arrow does not call it).
pub fn expr_has_call(expr: &Expr) -> bool {
    struct V;
    impl TryVisit for V {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Call(..) | Expr::New(..) | Expr::Raw(_) => ControlFlow::Break(()),
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => try_walk_expr(self, expr),
            }
        }
    }
    V.visit_expr(expr).is_break()
}

/// Whether `expr` may have observable write/call side effects (assignments, non-pure calls,
/// constructors, or verbatim JS). Pure `Math.{imul, clz32, abs, min, max}` calls with
/// side-effect-free arguments count as side-effect-free; creating an `Expr::Arrow` does not
/// immediately execute its body.
pub fn expr_has_side_effect(expr: &Expr) -> bool {
    struct V;
    impl TryVisit for V {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::New(..) | Expr::Raw(_) => {
                    ControlFlow::Break(())
                }
                Expr::Call(callee, args) => {
                    if !is_pure_math_callee(callee) {
                        return ControlFlow::Break(());
                    }
                    for arg in args {
                        let Some(arg) = arg.as_value() else {
                            return ControlFlow::Break(());
                        };
                        self.visit_expr(arg)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Array(items) => {
                    for item in items {
                        let Some(item) = item.as_value() else {
                            return ControlFlow::Break(());
                        };
                        self.visit_expr(item)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => try_walk_expr(self, expr),
            }
        }
    }
    V.visit_expr(expr).is_break()
}

/// Inverse of [`expr_has_side_effect`].
pub fn is_side_effect_free_expr(expr: &Expr) -> bool {
    !expr_has_side_effect(expr)
}

/// Returns `true` if any statement in `stmts` (outside nested `Stmt::FunctionDecl` bodies and
/// expressions) satisfies `pred`. `pred` is tested on `Stmt::FunctionDecl` itself before skipping
/// its body.
pub fn any_local_stmt(stmts: &[Stmt], pred: impl Fn(&Stmt) -> bool) -> bool {
    struct Finder<F>(F);
    impl<F: Fn(&Stmt) -> bool> TryVisit for Finder<F> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if (self.0)(stmt) {
                return ControlFlow::Break(());
            }
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return ControlFlow::Continue(());
            }
            try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, _: &Expr) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }
    Finder(pred).visit_stmts(stmts).is_break()
}

/// Returns `true` if any expression in `stmts` outside nested `Stmt::FunctionDecl` and
/// `Expr::Arrow` bodies satisfies `pred`.
pub fn any_local_expr_in_stmts(stmts: &[Stmt], pred: impl Fn(&Expr) -> bool) -> bool {
    struct Finder<F>(F);
    impl<F: Fn(&Expr) -> bool> TryVisit for Finder<F> {
        type Break = ();
        fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return ControlFlow::Continue(());
            }
            try_walk_stmt(self, stmt)
        }
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            if matches!(expr, Expr::Arrow(..)) {
                return ControlFlow::Continue(());
            }
            if (self.0)(expr) {
                return ControlFlow::Break(());
            }
            try_walk_expr(self, expr)
        }
    }
    Finder(pred).visit_stmts(stmts).is_break()
}

/// Whether `stmts` contains an unlabeled `break;` targeting the immediately enclosing `switch`.
pub fn has_unlabeled_switch_break(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Break(None) => return true,
            Stmt::If(_, a, b) => {
                if has_unlabeled_switch_break(a)
                    || b.as_ref().is_some_and(|b| has_unlabeled_switch_break(b))
                {
                    return true;
                }
            }
            Stmt::Block(b) => {
                if has_unlabeled_switch_break(b) {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if has_unlabeled_switch_break(std::slice::from_ref(inner.as_ref())) {
                    return true;
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                if has_unlabeled_switch_break(body) || has_unlabeled_switch_break(handler) {
                    return true;
                }
            }
            // Inner loops and switches capture their own unlabeled `break`.
            Stmt::LoopForever(..) | Stmt::While(..) | Stmt::Switch(..) => {}
            _ => {}
        }
    }
    false
}

pub fn stmt_may_exit_non_throw(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) => true,
        Stmt::If(_, a, b) => {
            a.iter().any(stmt_may_exit_non_throw)
                || b.as_ref()
                    .is_some_and(|b| b.iter().any(stmt_may_exit_non_throw))
        }
        Stmt::Switch(_, cases) => cases
            .iter()
            .any(|c| c.body().iter().any(stmt_may_exit_non_throw)),
        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
            b.iter().any(stmt_may_exit_non_throw)
        }
        Stmt::Labeled(_, inner) => stmt_may_exit_non_throw(inner),
        Stmt::TryCatch { body, handler, .. } => {
            body.iter().any(stmt_may_exit_non_throw) || handler.iter().any(stmt_may_exit_non_throw)
        }
        _ => false,
    }
}

/// Returns `true` iff `stmts` unconditionally diverges (throws / panics) without any non-throw
/// control-flow exit (`break`, `continue`, `return`) preceding it.
pub fn stmts_definitely_diverge(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::Throw(_) => return true,
            Stmt::ExprStmt(Expr::Call(callee, _)) if is_panic_callee(callee) => return true,
            Stmt::If(_, a, Some(b))
                if stmts_definitely_diverge(a) && stmts_definitely_diverge(b) =>
            {
                return true;
            }
            _ => {
                if stmt_may_exit_non_throw(s) {
                    return false;
                }
            }
        }
    }
    false
}

/// Returns `true` iff `stmts` is guaranteed never to fall through past the end of `stmts`.
pub fn stmts_definitely_exit(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_) => return true,
            Stmt::ExprStmt(Expr::Call(callee, _)) if is_panic_callee(callee) => return true,
            Stmt::If(_, then_b, Some(else_b))
                if stmts_definitely_exit(then_b) && stmts_definitely_exit(else_b) =>
            {
                return true;
            }
            Stmt::Block(b) if stmts_definitely_exit(b) => return true,
            Stmt::Switch(_, cases) => {
                // An unlabeled `switch` definitely exits past itself iff it has a `default:` arm,
                // no arm contains an unlabeled `break;` targeting this `switch`, and every arm
                // either falls through (empty body) into an exiting arm or exits directly (via
                // `return`, `throw`, `continue`, or a labeled `break` to an enclosing label).
                let has_default = cases.iter().any(jsast::SwitchCase::is_default);
                if has_default
                    && cases.last().is_some_and(|c| !c.body().is_empty())
                    && cases.iter().all(|c| !has_unlabeled_switch_break(c.body()))
                    && cases
                        .iter()
                        .all(|c| c.body().is_empty() || stmts_definitely_exit(c.body()))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

// =================================================================================================
// Local declaration & fresh-name helpers
// =================================================================================================

/// Collects leading top-level `let`/`lets`/`const` declarations in `stmts` (recording uninitialized
/// `let`s in `uninit_locals`), stopping at the first non-declaration statement.
pub fn collect_top_locals(
    stmts: &[Stmt],
    all_locals: &mut HashSet<String>,
    uninit_locals: &mut HashSet<String>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(n, init) => {
                all_locals.insert(n.clone());
                if init.is_none() {
                    uninit_locals.insert(n.clone());
                }
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    all_locals.insert(n.clone());
                    if init.is_none() {
                        uninit_locals.insert(n.clone());
                    }
                }
            }
            Stmt::Const(n, _) => {
                all_locals.insert(n.clone());
            }
            _ => break,
        }
    }
}

/// Collects `(all_locals, uninit_locals)` for a function with `params` and `body`.
pub fn collect_fn_locals(params: &[String], body: &[Stmt]) -> (HashSet<String>, HashSet<String>) {
    let mut local_names: HashSet<String> = params.iter().cloned().collect();
    let mut uninit_locals: HashSet<String> = HashSet::new();
    collect_top_locals(body, &mut local_names, &mut uninit_locals);
    (local_names, uninit_locals)
}

/// Allocates a fresh uninitialized local named `{prefix}{n}` (probing from `0`), registering it in
/// `local_names` and appending `(name, None)` to `extra_decls`.
pub fn alloc_fresh_local(
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    prefix: &str,
) -> String {
    let mut counter = 0usize;
    alloc_fresh_local_from(local_names, extra_decls, prefix, &mut counter)
}

/// Like [`alloc_fresh_local`], continuing from and advancing `counter` across repeated allocations.
pub fn alloc_fresh_local_from(
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
    prefix: &str,
    counter: &mut usize,
) -> String {
    loop {
        let name = format!("{prefix}{}", *counter);
        *counter += 1;
        if local_names.insert(name.clone()) {
            extra_decls.push((name.clone(), None));
            return name;
        }
    }
}

/// Appends directly declared block-scoped binding names from `stmts` into `out` (mirroring JS
/// lexical block declaration hoisting for `let`, `const`, and `function`).
fn collect_direct_block_decls(stmts: &[Stmt], out: &mut Vec<String>) {
    fn declare_stmt(stmt: &Stmt, out: &mut Vec<String>) {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) | Stmt::FunctionDecl { name: n, .. } => {
                out.push(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    out.push(n.clone());
                }
            }
            Stmt::Labeled(_, inner) => declare_stmt(inner, out),
            _ => {}
        }
    }
    for stmt in stmts {
        declare_stmt(stmt, out);
    }
}

// =================================================================================================
// Whole-function safety & closure-aware scanners
// =================================================================================================

/// Whole-function safety and scope-shadowing scan shared by post-lowering passes.
///
/// Detects verbatim JavaScript (`Stmt::Raw` or `Expr::Raw` anywhere, including inside closures),
/// counts non-nested `let`/`const` declarations, records all identifiers declared in the scanned
/// region, collects identifiers disqualified by closure capture / nested declarations / `try/catch`
/// bindings / nested function or arrow parameters, and tracks non-nested identifier references.
#[derive(Default)]
pub struct FunctionSafetyScan {
    pub has_raw: bool,
    pub in_nested: bool,
    pub decl_counts: HashMap<String, usize>,
    pub declared: HashSet<String>,
    pub disqualified: HashSet<String>,
    pub used_outside_nested: HashSet<String>,
}

impl FunctionSafetyScan {
    fn record_decl(&mut self, name: &str) {
        if self.in_nested {
            self.disqualified.insert(name.to_owned());
        } else {
            *self.decl_counts.entry(name.to_owned()).or_default() += 1;
            self.declared.insert(name.to_owned());
        }
    }
}

impl Visit for FunctionSafetyScan {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.has_raw {
            return;
        }
        match stmt {
            Stmt::Raw(_) => self.has_raw = true,
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                self.record_decl(n);
                walk_stmt(self, stmt);
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    self.record_decl(n);
                }
                walk_stmt(self, stmt);
            }
            Stmt::TryCatch { binding, .. } => {
                self.disqualified.insert(binding.clone());
                walk_stmt(self, stmt);
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.disqualified.insert(name.clone());
                self.disqualified.extend(params.iter().cloned());
                let prev = self.in_nested;
                self.in_nested = true;
                self.visit_stmts(body);
                self.in_nested = prev;
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) {
        if self.has_raw {
            return;
        }
        if let AssignTarget::Ident(n) = target {
            if self.in_nested {
                self.disqualified.insert(n.clone());
            } else {
                self.used_outside_nested.insert(n.clone());
            }
        }
        walk_assign_target(self, target);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.has_raw {
            return;
        }
        match expr {
            Expr::Raw(_) => self.has_raw = true,
            Expr::Ident(n) => {
                if self.in_nested {
                    self.disqualified.insert(n.clone());
                } else {
                    self.used_outside_nested.insert(n.clone());
                }
            }
            Expr::Arrow(params, _) => {
                self.disqualified.extend(params.iter().cloned());
                let prev = self.in_nested;
                self.in_nested = true;
                walk_expr(self, expr);
                self.in_nested = prev;
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Controls how closure-aware scanners treat parameters and inner lexical declarations inside
/// nested `Expr::Arrow` and `Stmt::FunctionDecl` scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosureShadowMode {
    /// Conservatively treat any matching identifier or binding inside a nested closure as
    /// referencing the outer name, even when shadowed by a closure parameter or inner binding.
    Conservative,
    /// Respect JavaScript lexical scoping inside nested closures: arrow/function parameters,
    /// `catch` bindings, and inner `let`/`const`/`function` declarations shadow outer names.
    RespectShadowing,
}

/// Controls how local-write scans handle nested `Expr::Arrow` and `Stmt::FunctionDecl` bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosureWritePolicy {
    /// Descend into nested closures, reporting each write with its [`LocalWriteCtx`].
    IncludeFree,
    /// Do not descend into nested `Expr::Arrow` or `Stmt::FunctionDecl` bodies.
    Ignore,
}

/// Parameterizes [`visit_local_writes_stmts_with`] and [`collect_written_idents_stmts_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteScanMode {
    /// Skip `if` branches proven to unconditionally diverge ([`stmts_definitely_diverge`]),
    /// automatically resetting to `false` inside `try { ... } catch { ... }`.
    pub ignore_diverging_branches: bool,
    /// How nested `Expr::Arrow` and `Stmt::FunctionDecl` bodies are handled.
    pub closures: ClosureWritePolicy,
}

impl WriteScanMode {
    pub const ALL: Self = Self {
        ignore_diverging_branches: false,
        closures: ClosureWritePolicy::IncludeFree,
    };
    pub const NON_DIVERGING: Self = Self {
        ignore_diverging_branches: true,
        closures: ClosureWritePolicy::IncludeFree,
    };
    pub const LOCAL_ONLY: Self = Self {
        ignore_diverging_branches: false,
        closures: ClosureWritePolicy::Ignore,
    };
}

/// Classification of a local write or binding observed by [`visit_local_writes_stmts_with`].
#[derive(Clone, Copy, Debug)]
pub enum LocalWrite<'a> {
    Assign(&'a Expr),
    CompoundAssign,
    LetInit(&'a Expr),
    LetUninit,
    ConstInit(&'a Expr),
    CatchBinding,
    FunctionDecl,
}

/// Scope classification of a [`LocalWrite`] event, making the illegal
/// `(in_closure: false, shadowed_in_closure: true)` combination unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteScope {
    /// Write occurs directly in the enclosing function body (not inside a nested closure).
    Direct,
    /// Write occurs inside a nested closure and targets an outer (non-shadowed) binding.
    ClosureFree,
    /// Write occurs inside a nested closure and targets a binding shadowed by that closure.
    ClosureShadowed,
}

impl WriteScope {
    /// Returns `true` when the write occurs directly in the enclosing function body.
    #[must_use]
    pub const fn is_direct(self) -> bool {
        matches!(self, Self::Direct)
    }

    /// Returns `true` when the write occurs inside a nested closure (`Arrow` / `FunctionDecl`).
    #[must_use]
    pub const fn in_closure(self) -> bool {
        matches!(self, Self::ClosureFree | Self::ClosureShadowed)
    }

    /// Returns `true` when the write targets an outer (non-shadowed) binding.
    #[must_use]
    pub const fn targets_outer(self) -> bool {
        matches!(self, Self::Direct | Self::ClosureFree)
    }
}

/// Scope context delivered with each [`LocalWrite`] event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalWriteCtx {
    pub scope: WriteScope,
}

impl LocalWriteCtx {
    /// Builds a [`LocalWriteCtx`] from its canonical [`WriteScope`].
    #[must_use]
    pub const fn new(scope: WriteScope) -> Self {
        Self { scope }
    }
}

/// Summary returned by [`visit_local_writes_stmts_with`] / [`visit_local_writes_expr_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteScanResult {
    pub has_raw: bool,
}

/// Shared JS lexical scope & closure tracker used by all closure-aware AST scanners.
struct ClosureScope {
    respect_shadowing: bool,
    in_closure: bool,
    shadowed: Vec<String>,
}

impl ClosureScope {
    fn new(shadow: ClosureShadowMode) -> Self {
        Self {
            respect_shadowing: shadow == ClosureShadowMode::RespectShadowing,
            in_closure: false,
            shadowed: Vec::new(),
        }
    }

    fn is_shadowed(&self, name: &str) -> bool {
        self.in_closure && self.respect_shadowing && self.shadowed.iter().any(|s| s == name)
    }

    fn push_block(&mut self, stmts: &[Stmt]) -> usize {
        let mark = self.shadowed.len();
        if self.in_closure && self.respect_shadowing {
            collect_direct_block_decls(stmts, &mut self.shadowed);
        }
        mark
    }

    fn push_switch(&mut self, cases: &[jsast::SwitchCase]) -> usize {
        let mark = self.shadowed.len();
        if self.in_closure && self.respect_shadowing {
            for case in cases {
                collect_direct_block_decls(case.body(), &mut self.shadowed);
            }
        }
        mark
    }

    fn push_catch(&mut self, binding: &str) -> usize {
        let mark = self.shadowed.len();
        if self.in_closure && self.respect_shadowing {
            self.shadowed.push(binding.to_owned());
        }
        mark
    }

    fn enter_closure(&mut self, params: &[String]) -> (bool, usize) {
        let prev = (self.in_closure, self.shadowed.len());
        self.in_closure = true;
        if self.respect_shadowing {
            self.shadowed.extend(params.iter().cloned());
        }
        prev
    }

    fn leave_closure(&mut self, (prev_cl, mark): (bool, usize)) {
        self.shadowed.truncate(mark);
        self.in_closure = prev_cl;
    }

    fn pop(&mut self, mark: usize) {
        self.shadowed.truncate(mark);
    }
}

struct LocalWriteScanner<F> {
    mode: WriteScanMode,
    scope: ClosureScope,
    ignore_diverging: bool,
    has_raw: bool,
    on_write: F,
}

impl<F: FnMut(&str, LocalWrite<'_>, LocalWriteCtx)> LocalWriteScanner<F> {
    fn new(mode: WriteScanMode, on_write: F) -> Self {
        Self {
            mode,
            scope: ClosureScope::new(ClosureShadowMode::RespectShadowing),
            ignore_diverging: mode.ignore_diverging_branches,
            has_raw: false,
            on_write,
        }
    }

    fn emit(&mut self, name: &str, kind: LocalWrite<'_>) {
        let scope = if !self.scope.in_closure {
            WriteScope::Direct
        } else if self.scope.is_shadowed(name) {
            WriteScope::ClosureShadowed
        } else {
            WriteScope::ClosureFree
        };
        (self.on_write)(name, kind, LocalWriteCtx::new(scope));
    }

    fn visit_let_decl(&mut self, name: &str, init: &Option<Expr>) {
        if let Some(e) = init {
            self.emit(name, LocalWrite::LetInit(e));
            self.visit_expr(e);
        } else {
            self.emit(name, LocalWrite::LetUninit);
        }
    }

    fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
        if self.mode.closures == ClosureWritePolicy::Ignore {
            return;
        }
        let prev_div = self.ignore_diverging;
        let saved = self.scope.enter_closure(params);
        self.ignore_diverging = false;
        body(self);
        self.scope.leave_closure(saved);
        self.ignore_diverging = prev_div;
    }
}

impl<F: FnMut(&str, LocalWrite<'_>, LocalWriteCtx)> Visit for LocalWriteScanner<F> {
    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        let mark = self.scope.push_block(stmts);
        for stmt in stmts {
            self.visit_stmt(stmt);
        }
        self.scope.pop(mark);
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Raw(_) => self.has_raw = true,
            Stmt::Let(n, init) => self.visit_let_decl(n, init),
            Stmt::Const(n, e) => {
                self.emit(n, LocalWrite::ConstInit(e));
                self.visit_expr(e);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    self.visit_let_decl(n, init);
                }
            }
            Stmt::If(c, t, e) if self.ignore_diverging => {
                self.visit_expr(c);
                if !stmts_definitely_diverge(t) {
                    self.visit_stmts(t);
                }
                if let Some(el) = e.as_deref().filter(|el| !stmts_definitely_diverge(el)) {
                    self.visit_stmts(el);
                }
            }
            Stmt::Switch(disc, cases) if self.scope.in_closure => {
                self.visit_expr(disc);
                let mark = self.scope.push_switch(cases);
                for case in cases {
                    for test in case.tests() {
                        self.visit_expr(test);
                    }
                    for s in case.body() {
                        self.visit_stmt(s);
                    }
                }
                self.scope.pop(mark);
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                let scope = if self.scope.in_closure {
                    WriteScope::ClosureShadowed
                } else {
                    WriteScope::Direct
                };
                (self.on_write)(binding, LocalWrite::CatchBinding, LocalWriteCtx::new(scope));
                let prev_div = self.ignore_diverging;
                self.ignore_diverging = false;
                self.visit_stmts(body);
                let mark = self.scope.push_catch(binding);
                self.visit_stmts(handler);
                self.scope.pop(mark);
                self.ignore_diverging = prev_div;
            }
            Stmt::FunctionDecl { name, params, body } => {
                self.emit(name, LocalWrite::FunctionDecl);
                self.enter_closure(params, |s| s.visit_stmts(body));
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Raw(_) => self.has_raw = true,
            Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(id) = lhs {
                    let kind = if matches!(expr, Expr::Assign(..)) {
                        LocalWrite::Assign(rhs)
                    } else {
                        LocalWrite::CompoundAssign
                    };
                    self.emit(id, kind);
                } else {
                    self.visit_assign_target(lhs);
                }
                self.visit_expr(rhs);
            }
            Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                ArrowBody::Expr(e) => s.visit_expr(e),
                ArrowBody::Block(stmts) => s.visit_stmts(stmts),
            }),
            _ => walk_expr(self, expr),
        }
    }
}

/// Visits every local write and binding inside `expr` under `mode`.
pub fn visit_local_writes_expr_with(
    expr: &Expr,
    mode: WriteScanMode,
    on_write: impl FnMut(&str, LocalWrite<'_>, LocalWriteCtx),
) -> WriteScanResult {
    let mut scan = LocalWriteScanner::new(mode, on_write);
    scan.visit_expr(expr);
    WriteScanResult {
        has_raw: scan.has_raw,
    }
}

/// Visits every local write and binding inside `stmts` under `mode`.
pub fn visit_local_writes_stmts_with(
    stmts: &[Stmt],
    mode: WriteScanMode,
    on_write: impl FnMut(&str, LocalWrite<'_>, LocalWriteCtx),
) -> WriteScanResult {
    let mut scan = LocalWriteScanner::new(mode, on_write);
    scan.visit_stmts(stmts);
    WriteScanResult {
        has_raw: scan.has_raw,
    }
}

/// Visits every local write and binding inside `stmts` (with [`WriteScanMode::ALL`]).
pub fn visit_local_writes_stmts(
    stmts: &[Stmt],
    on_write: impl FnMut(&str, LocalWrite<'_>, LocalWriteCtx),
) -> WriteScanResult {
    visit_local_writes_stmts_with(stmts, WriteScanMode::ALL, on_write)
}

/// Collects every identifier written (assigned, compound-assigned, declared, or catch-bound)
/// inside `expr`, including free outer writes inside nested closures.
pub fn collect_written_idents_expr(expr: &Expr, out: &mut HashSet<String>) -> WriteScanResult {
    visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _kind, ctx| {
        if ctx.scope.targets_outer() {
            out.insert(name.to_owned());
        }
    })
}

/// Collects every identifier written inside `stmt`.
pub fn collect_written_idents_stmt(stmt: &Stmt, out: &mut HashSet<String>) -> WriteScanResult {
    collect_written_idents_stmts_with(std::slice::from_ref(stmt), out, WriteScanMode::ALL)
}

/// Collects every identifier written inside `stmts`.
pub fn collect_written_idents_stmts(stmts: &[Stmt], out: &mut HashSet<String>) -> WriteScanResult {
    collect_written_idents_stmts_with(stmts, out, WriteScanMode::ALL)
}

/// Like [`collect_written_idents_stmts`], parameterized by [`WriteScanMode`].
pub fn collect_written_idents_stmts_with(
    stmts: &[Stmt],
    out: &mut HashSet<String>,
    mode: WriteScanMode,
) -> WriteScanResult {
    visit_local_writes_stmts_with(stmts, mode, |name, _kind, ctx| {
        if ctx.scope.targets_outer() {
            out.insert(name.to_owned());
        }
    })
}

// =================================================================================================
// Closure-aware read/write usage & mention/read counters
// =================================================================================================

/// Per-identifier read/write/closure/shadowing counts produced by [`scan_local_rw_usage`].
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalRwUsage {
    /// Initialized writes (`x = rhs`, `x op= rhs`, `let x = init`, `const x = init`).
    /// Uninitialized `let x;` declarations are NOT counted as writes.
    pub writes: usize,
    /// Read occurrences (`Expr::Ident(x)`, including `x op= rhs`, excluding plain `x = rhs` LHS).
    pub reads: usize,
    /// `true` if `x` is referenced, written, or bound inside a nested `Arrow` or `FunctionDecl`.
    pub in_closure: bool,
    /// `true` if `x` is shadowed by a `catch (x)`, nested `function x`, or arrow/function param.
    pub shadowed: bool,
}

/// Result of [`scan_local_rw_usage`].
#[derive(Default, Debug)]
pub struct LocalRwSummary {
    pub usage: HashMap<String, LocalRwUsage>,
    pub has_raw: bool,
}

/// Scans `stmts` in a single pass, collecting per-identifier read counts, initialized-write
/// counts, closure capture flags, shadowing flags, and raw-JS presence.
pub fn scan_local_rw_usage(stmts: &[Stmt], filter: Option<&HashSet<String>>) -> LocalRwSummary {
    struct Scan<'a> {
        filter: Option<&'a HashSet<String>>,
        summary: LocalRwSummary,
        in_closure: bool,
    }
    impl Scan<'_> {
        fn entry(&mut self, name: &str) -> Option<&mut LocalRwUsage> {
            self.filter
                .is_none_or(|f| f.contains(name))
                .then(|| self.summary.usage.entry(name.to_owned()).or_default())
        }
        fn note_write(&mut self, name: &str) {
            let in_cl = self.in_closure;
            if let Some(u) = self.entry(name) {
                u.writes += 1;
                u.in_closure |= in_cl;
            }
        }
        fn note_shadow(&mut self, name: &str, in_cl: bool) {
            if let Some(u) = self.entry(name) {
                u.shadowed = true;
                u.in_closure |= in_cl;
            }
        }
        fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
            for p in params {
                self.note_shadow(p, true);
            }
            let prev = self.in_closure;
            self.in_closure = true;
            body(self);
            self.in_closure = prev;
        }
    }
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Raw(_) => self.summary.has_raw = true,
                Stmt::Let(n, Some(e)) | Stmt::Const(n, e) => {
                    self.note_write(n);
                    self.visit_expr(e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(e) = init {
                            self.note_write(n);
                            self.visit_expr(e);
                        }
                    }
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    self.note_shadow(binding, self.in_closure);
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    self.note_shadow(name, self.in_closure);
                    self.enter_closure(params, |s| s.visit_stmts(body));
                }
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Raw(_) => self.summary.has_raw = true,
                Expr::Ident(n) => {
                    let in_cl = self.in_closure;
                    if let Some(u) = self.entry(n) {
                        u.reads += 1;
                        u.in_closure |= in_cl;
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(n) = lhs {
                        let in_cl = self.in_closure;
                        let is_compound = matches!(expr, Expr::CompoundAssign(..));
                        if let Some(u) = self.entry(n) {
                            u.writes += 1;
                            if is_compound {
                                u.reads += 1;
                            }
                            u.in_closure |= in_cl;
                        }
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                    ArrowBody::Expr(e) => s.visit_expr(e),
                    ArrowBody::Block(stmts) => s.visit_stmts(stmts),
                }),
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut scan = Scan {
        filter,
        summary: LocalRwSummary::default(),
        in_closure: false,
    };
    scan.visit_stmts(stmts);
    scan.summary
}

struct IdentReadVisitor<F>(F);

impl<F: FnMut(&str)> Visit for IdentReadVisitor<F> {
    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(id) => (self.0)(id),
            Expr::Assign(lhs, rhs) => {
                walk_assign_target(self, lhs);
                self.visit_expr(rhs);
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(id) = lhs {
                    (self.0)(id);
                } else {
                    walk_assign_target(self, lhs);
                }
                self.visit_expr(rhs);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Counts reads of `target` in `expr` (excluding plain assignment LHS `target = ...`).
pub fn count_ident_reads_expr(expr: &Expr, target: &str) -> usize {
    let mut count = 0usize;
    IdentReadVisitor(|id: &str| count += usize::from(id == target)).visit_expr(expr);
    count
}

/// Counts reads of `target` in `stmts` (excluding plain assignment LHS `target = ...`).
pub fn count_ident_reads_stmts(stmts: &[Stmt], target: &str) -> usize {
    let mut count = 0usize;
    IdentReadVisitor(|id: &str| count += usize::from(id == target)).visit_stmts(stmts);
    count
}

/// Tallies read occurrences of every identifier in `stmts` (excluding plain assignment LHS).
pub fn tally_ident_reads_stmts(stmts: &[Stmt]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    IdentReadVisitor(|id: &str| *counts.entry(id.to_owned()).or_insert(0) += 1).visit_stmts(stmts);
    counts
}

/// Tallies total `Expr::Ident` mentions across `stmts` (both reads and assignment LHS).
pub fn tally_ident_mentions(stmts: &[Stmt]) -> HashMap<String, usize> {
    let mut mentions = HashMap::new();
    for stmt in stmts {
        jsast::visit_idents(stmt, &mut |name| {
            *mentions.entry(name.to_owned()).or_default() += 1;
        });
    }
    mentions
}

// =================================================================================================
// Closure-capture scanners
// =================================================================================================

struct ClosureCaptureVisitor<F> {
    scope: ClosureScope,
    has_raw: bool,
    on_ident: F,
}

impl<F: FnMut(&str) -> ControlFlow<()>> ClosureCaptureVisitor<F> {
    fn new(shadow: ClosureShadowMode, on_ident: F) -> Self {
        Self {
            scope: ClosureScope::new(shadow),
            has_raw: false,
            on_ident,
        }
    }

    fn enter_closure(
        &mut self,
        params: &[String],
        body: impl FnOnce(&mut Self) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let saved = self.scope.enter_closure(params);
        let res = body(self);
        self.scope.leave_closure(saved);
        res
    }
}

impl<F: FnMut(&str) -> ControlFlow<()>> TryVisit for ClosureCaptureVisitor<F> {
    type Break = ();

    fn visit_stmts(&mut self, stmts: &[Stmt]) -> ControlFlow<()> {
        let mark = self.scope.push_block(stmts);
        for stmt in stmts {
            self.visit_stmt(stmt)?;
        }
        self.scope.pop(mark);
        ControlFlow::Continue(())
    }

    fn visit_stmt(&mut self, stmt: &Stmt) -> ControlFlow<()> {
        match stmt {
            Stmt::Raw(_) => {
                self.has_raw = true;
                ControlFlow::Break(())
            }
            Stmt::Switch(disc, cases) if self.scope.in_closure && self.scope.respect_shadowing => {
                self.visit_expr(disc)?;
                let mark = self.scope.push_switch(cases);
                for case in cases {
                    for test in case.tests() {
                        self.visit_expr(test)?;
                    }
                    for s in case.body() {
                        self.visit_stmt(s)?;
                    }
                }
                self.scope.pop(mark);
                ControlFlow::Continue(())
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } if self.scope.in_closure && self.scope.respect_shadowing => {
                self.visit_stmts(body)?;
                let mark = self.scope.push_catch(binding);
                let res = self.visit_stmts(handler);
                self.scope.pop(mark);
                res
            }
            Stmt::FunctionDecl { params, body, .. } => {
                self.enter_closure(params, |s| s.visit_stmts(body))
            }
            _ => try_walk_stmt(self, stmt),
        }
    }

    fn visit_assign_target(&mut self, target: &AssignTarget) -> ControlFlow<()> {
        if let AssignTarget::Ident(n) = target {
            if self.scope.in_closure && !self.scope.is_shadowed(n) {
                return (self.on_ident)(n);
            }
        }
        try_walk_assign_target(self, target)
    }

    fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        match expr {
            Expr::Raw(_) => {
                self.has_raw = true;
                ControlFlow::Break(())
            }
            Expr::Ident(n) if self.scope.in_closure && !self.scope.is_shadowed(n) => {
                (self.on_ident)(n)
            }
            Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                ArrowBody::Expr(e) => s.visit_expr(e),
                ArrowBody::Block(stmts) => s.visit_stmts(stmts),
            }),
            _ => try_walk_expr(self, expr),
        }
    }
}

/// Collects every local in `locals` referenced inside any nested `Expr::Arrow` or
/// `Stmt::FunctionDecl` within `stmts`, parameterized by [`ClosureShadowMode`].
/// Conservatively returns all of `locals` if verbatim JS (`Stmt::Raw` / `Expr::Raw`) is present.
#[cfg(test)]
pub fn collect_closure_captured(
    stmts: &[Stmt],
    locals: &HashSet<String>,
    shadow: ClosureShadowMode,
) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut v = ClosureCaptureVisitor::new(shadow, |name| {
        if locals.contains(name) {
            out.insert(name.to_owned());
        }
        ControlFlow::Continue(())
    });
    let _ = v.visit_stmts(stmts);
    if v.has_raw {
        return locals.clone();
    }
    out
}

/// Collects every local in `locals` referenced inside any nested `Expr::Arrow` or
/// `Stmt::FunctionDecl` within `stmts` (conservatively marking all `locals` on `Raw`).
pub fn collect_closure_captured_btree(
    stmts: &[Stmt],
    locals: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let mut v = ClosureCaptureVisitor::new(ClosureShadowMode::Conservative, |name| {
        if locals.contains(name) {
            out.insert(name.to_owned());
        }
        ControlFlow::Continue(())
    });
    let _ = v.visit_stmts(stmts);
    if v.has_raw {
        out.extend(locals.iter().cloned());
    }
}

// =================================================================================================
// Policy-driven closure-aware local pattern scanner (shared by fn_opt passes)
// =================================================================================================

/// Outcome returned by [`LocalUsePolicy::match_expr`] and [`LocalUsePolicy::match_assign_lhs`].
pub enum LocalUseMatch<'a> {
    NoMatch,
    Consumed,
    ConsumedAndVisit(&'a Expr),
}

/// Policy hooks for [`scan_local_uses`], unifying closure-aware usage scanning across slot,
/// slice-fat-pointer, string-fusion, and single-slot-array passes.
pub trait LocalUsePolicy: Sized {
    const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::Conservative;

    fn on_stmt_write(&mut self, _name: &str, _rhs: &Expr) -> bool {
        false
    }
    fn on_decl_binding(&mut self, _name: &str, _kind: LocalWrite<'_>, _in_closure: bool) {}
    fn match_expr<'a>(&mut self, _expr: &'a Expr, _locals: &HashSet<String>) -> LocalUseMatch<'a> {
        LocalUseMatch::NoMatch
    }
    fn match_assign_lhs<'a>(
        &mut self,
        _lhs: &'a AssignTarget,
        _locals: &HashSet<String>,
    ) -> LocalUseMatch<'a> {
        LocalUseMatch::NoMatch
    }
    fn on_other_use(&mut self, name: &str, in_closure: bool);
    fn on_raw(&mut self) {}
}

/// Runs `policy` over `stmts` tracking candidate identifiers in `locals` with full closure and
/// verbatim-JS awareness.
pub fn scan_local_uses<P: LocalUsePolicy>(
    stmts: &[Stmt],
    locals: &HashSet<String>,
    policy: &mut P,
) {
    struct Scanner<'a, P> {
        locals: &'a HashSet<String>,
        scope: ClosureScope,
        policy: &'a mut P,
    }
    impl<P: LocalUsePolicy> Scanner<'_, P> {
        fn tracks(&self, name: &str) -> bool {
            self.locals.contains(name) && !self.scope.is_shadowed(name)
        }
        fn visit_let_decl(&mut self, name: &str, init: &Option<Expr>) {
            if self.tracks(name) {
                match init {
                    Some(rhs) if !self.scope.in_closure && self.policy.on_stmt_write(name, rhs) => {
                    }
                    Some(rhs) => {
                        self.policy.on_decl_binding(
                            name,
                            LocalWrite::LetInit(rhs),
                            self.scope.in_closure,
                        );
                    }
                    None => {
                        self.policy.on_decl_binding(
                            name,
                            LocalWrite::LetUninit,
                            self.scope.in_closure,
                        );
                    }
                }
            }
            if let Some(rhs) = init {
                self.visit_expr(rhs);
            }
        }
        fn enter_closure(&mut self, params: &[String], body: impl FnOnce(&mut Self)) {
            let saved = self.scope.enter_closure(params);
            body(self);
            self.scope.leave_closure(saved);
        }
        fn handle_match(&mut self, matched: LocalUseMatch<'_>) -> bool {
            match matched {
                LocalUseMatch::NoMatch => false,
                LocalUseMatch::Consumed => true,
                LocalUseMatch::ConsumedAndVisit(sub) => {
                    self.visit_expr(sub);
                    true
                }
            }
        }
    }
    impl<P: LocalUsePolicy> Visit for Scanner<'_, P> {
        fn visit_stmts(&mut self, stmts: &[Stmt]) {
            let mark = self.scope.push_block(stmts);
            for stmt in stmts {
                self.visit_stmt(stmt);
            }
            self.scope.pop(mark);
        }

        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Raw(_) => self.policy.on_raw(),
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
                    if !self.scope.in_closure && self.tracks(name) =>
                {
                    if self.policy.on_stmt_write(name, rhs) {
                        self.visit_expr(rhs);
                    } else {
                        walk_stmt(self, stmt);
                    }
                }
                Stmt::Let(name, init) => self.visit_let_decl(name, init),
                Stmt::Const(name, rhs) => {
                    if self.tracks(name) {
                        self.policy.on_decl_binding(
                            name,
                            LocalWrite::ConstInit(rhs),
                            self.scope.in_closure,
                        );
                    }
                    self.visit_expr(rhs);
                }
                Stmt::Lets(decls) => {
                    for (name, init) in decls {
                        self.visit_let_decl(name, init);
                    }
                }
                Stmt::Switch(disc, cases)
                    if self.scope.in_closure && self.scope.respect_shadowing =>
                {
                    self.visit_expr(disc);
                    let mark = self.scope.push_switch(cases);
                    for case in cases {
                        for test in case.tests() {
                            self.visit_expr(test);
                        }
                        for s in case.body() {
                            self.visit_stmt(s);
                        }
                    }
                    self.scope.pop(mark);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    if (!self.scope.in_closure || !self.scope.respect_shadowing)
                        && self.tracks(binding)
                    {
                        self.policy.on_decl_binding(
                            binding,
                            LocalWrite::CatchBinding,
                            self.scope.in_closure,
                        );
                    }
                    self.visit_stmts(body);
                    let mark = self.scope.push_catch(binding);
                    self.visit_stmts(handler);
                    self.scope.pop(mark);
                }
                Stmt::FunctionDecl { name, params, body } => {
                    if self.tracks(name) {
                        self.policy.on_decl_binding(
                            name,
                            LocalWrite::FunctionDecl,
                            self.scope.in_closure,
                        );
                    }
                    self.enter_closure(params, |s| s.visit_stmts(body));
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                if self.tracks(name) {
                    self.policy.on_other_use(name, self.scope.in_closure);
                }
                return;
            }
            walk_assign_target(self, target);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Raw(_)) {
                self.policy.on_raw();
                return;
            }
            if !self.scope.in_closure {
                let matched = self.policy.match_expr(expr, self.locals);
                if self.handle_match(matched) {
                    return;
                }
            }
            match expr {
                Expr::Ident(name) if self.tracks(name) => {
                    self.policy.on_other_use(name, self.scope.in_closure);
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    let matched = if self.scope.in_closure {
                        LocalUseMatch::NoMatch
                    } else {
                        self.policy.match_assign_lhs(lhs, self.locals)
                    };
                    if !self.handle_match(matched) {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Arrow(params, body) => self.enter_closure(params, |s| match body {
                    ArrowBody::Expr(e) => s.visit_expr(e),
                    ArrowBody::Block(stmts) => s.visit_stmts(stmts),
                }),
                _ => walk_expr(self, expr),
            }
        }
    }

    Scanner {
        locals,
        scope: ClosureScope::new(P::SHADOW_MODE),
        policy,
    }
    .visit_stmts(stmts);
}

// =================================================================================================
// Block traversal & identifier substitution / renaming helpers
// =================================================================================================

/// Invokes `f` on every `Vec<Stmt>` block in `stmts` in pre-order (`pre_order = true`) or
/// post-order (`pre_order = false`), unwrapping arbitrary `Stmt::Labeled` wrappers and skipping
/// nested `Stmt::FunctionDecl` and `Expr::Arrow` bodies.
pub fn visit_local_blocks_mut(
    stmts: &mut Vec<Stmt>,
    pre_order: bool,
    f: impl FnMut(&mut Vec<Stmt>),
) {
    struct LocalBlockVisitor<F> {
        pre_order: bool,
        f: F,
    }
    impl<F: FnMut(&mut Vec<Stmt>)> VisitMut for LocalBlockVisitor<F> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            walk_stmt_mut(self, stmt);
        }

        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            walk_expr_mut(self, expr);
        }

        fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
            if self.pre_order {
                (self.f)(stmts);
                walk_block_mut(self, stmts);
            } else {
                walk_block_mut(self, stmts);
                (self.f)(stmts);
            }
        }
    }
    LocalBlockVisitor { pre_order, f }.visit_block_mut(stmts);
}

/// Replaces read occurrences of `target` with `repl` inside `stmt`, skipping plain assignment
/// LHS `target = ...` and nested function/arrow bodies.
#[cfg(test)]
pub fn subst_ident_stmt(stmt: &mut Stmt, target: &str, repl: &Expr) {
    subst_ident_stmts(std::slice::from_mut(stmt), target, repl);
}

/// Replaces read occurrences of `target` with `repl` inside `stmts`, skipping plain assignment
/// LHS `target = ...` and nested function/arrow bodies.
pub fn subst_ident_stmts(stmts: &mut [Stmt], target: &str, repl: &Expr) {
    IdentSubst { target, repl }.visit_stmts_mut(stmts);
}

struct IdentSubst<'a> {
    target: &'a str,
    repl: &'a Expr,
}

impl VisitMut for IdentSubst<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Ident(n) if n == self.target) {
            *expr = self.repl.clone();
            return;
        }
        match expr {
            Expr::Arrow(..) => {}
            _ => walk_expr_mut(self, expr),
        }
    }
}

/// Renames every identifier occurrence (`Expr::Ident` and `AssignTarget::Ident`) matching `from`
/// to `to` across `stmts` (including inside closures).
pub fn rename_ident_stmts(stmts: &mut [Stmt], from: &str, to: &str) {
    struct Renamer<'a> {
        from: &'a str,
        to: &'a str,
    }
    impl VisitMut for Renamer<'_> {
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                if name == self.from {
                    *name = self.to.to_owned();
                }
                return;
            }
            walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if let Expr::Ident(name) = expr {
                if name == self.from {
                    *name = self.to.to_owned();
                }
                return;
            }
            walk_expr_mut(self, expr);
        }
    }
    Renamer { from, to }.visit_stmts_mut(stmts);
}

/// Renames every identifier (`Expr::Ident` and `AssignTarget::Ident`) present as a key in `rename`
/// across `stmts`, skipping nested `Stmt::FunctionDecl` and `Expr::Arrow` bodies.
pub fn rename_idents_local_stmts(stmts: &mut [Stmt], rename: &HashMap<String, String>) {
    struct LocalRenamer<'a>(&'a HashMap<String, String>);
    impl VisitMut for LocalRenamer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                walk_stmt_mut(self, stmt);
            }
        }
        fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
            if let AssignTarget::Ident(n) = target {
                if let Some(target_name) = self.0.get(n) {
                    *n = target_name.clone();
                }
                return;
            }
            walk_assign_target_mut(self, target);
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(n) => {
                    if let Some(target) = self.0.get(n) {
                        *n = target.clone();
                    }
                }
                _ => walk_expr_mut(self, expr),
            }
        }
    }
    LocalRenamer(rename).visit_stmts_mut(stmts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jsast::jsast::{BinOp, CompoundOp};

    fn set(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn btree(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn assign(name: &str, val: Expr) -> Stmt {
        jsast::assign_stmt(jsast::AssignTarget::ident(name), val)
    }

    fn compound_assign(name: &str, op: CompoundOp, val: Expr) -> Stmt {
        Stmt::ExprStmt(Expr::CompoundAssign(
            op,
            AssignTarget::ident(name),
            Box::new(val),
        ))
    }

    #[test]
    fn write_scanner_tracks_closures_shadowing_and_modes() {
        let stmts = vec![
            // Free write inside arrow expr body (`() => (free_expr = 1)`).
            Stmt::ExprStmt(Expr::Arrow(
                vec![],
                ArrowBody::Expr(Box::new(jsast::assign(
                    AssignTarget::ident("free_expr"),
                    jsast::num(1.0),
                ))),
            )),
            // Arrow block: shadowed param `p`, block-scoped `let b`, switch-scoped `let sw`,
            // `try { t = 1 } catch (t) { t = 2 }`, and free write `free_blk = 3`.
            Stmt::ExprStmt(Expr::Arrow(
                vec!["p".to_owned()],
                ArrowBody::Block(vec![
                    assign("p", jsast::num(1.0)),
                    Stmt::Let("b".to_owned(), Some(jsast::num(2.0))),
                    assign("b", jsast::num(3.0)),
                    Stmt::Switch(
                        jsast::id("k"),
                        vec![
                            jsast::case(
                                jsast::num(0.0),
                                vec![Stmt::Let("sw".to_owned(), Some(jsast::num(1.0)))],
                            ),
                            jsast::case(jsast::num(1.0), vec![assign("sw", jsast::num(2.0))]),
                        ],
                    ),
                    Stmt::TryCatch {
                        body: vec![assign("t_outer", jsast::num(1.0))],
                        binding: "t_outer".to_owned(),
                        handler: vec![assign("t_outer", jsast::num(2.0))],
                    },
                    assign("free_blk", jsast::num(4.0)),
                ]),
            )),
            // Nested FunctionDecl: `fn_name` declared in outer scope, `fp` shadowed, `g` free.
            Stmt::FunctionDecl {
                name: "fn_name".to_owned(),
                params: vec!["fp".to_owned()],
                body: vec![assign("fp", jsast::num(1.0)), assign("g", jsast::num(2.0))],
            },
            // Outer direct write.
            assign("outer", jsast::num(0.0)),
        ];

        // `WriteScanMode::ALL` collects outer writes and free closure writes, excluding shadowed
        // inner bindings (`p`, `b`, `sw`, `fp`) while keeping `t_outer` written in `try` body.
        let mut all_written = HashSet::new();
        let res = collect_written_idents_stmts_with(&stmts, &mut all_written, WriteScanMode::ALL);
        assert!(!res.has_raw);
        assert_eq!(
            all_written,
            set(&["free_expr", "t_outer", "free_blk", "fn_name", "g", "outer"])
        );

        // `WriteScanMode::LOCAL_ONLY` skips nested arrows and FunctionDecl bodies, while still
        // recording the outer `FunctionDecl` name binding and outer assignments.
        let mut local_written = HashSet::new();
        collect_written_idents_stmts_with(&stmts, &mut local_written, WriteScanMode::LOCAL_ONLY);
        assert_eq!(local_written, set(&["fn_name", "outer"]));

        // Verify `WriteScope` / `LocalWriteCtx` distinguishes free vs shadowed writes inside try/catch.
        let mut t_outer_events = Vec::new();
        visit_local_writes_stmts(&stmts, |name, _kind, ctx| {
            if name == "t_outer" {
                t_outer_events.push(ctx.scope);
            }
        });
        assert_eq!(
            t_outer_events,
            vec![
                WriteScope::ClosureShadowed, // CatchBinding inside closure
                WriteScope::ClosureFree,     // `t_outer = 1` in `try` body (free!)
                WriteScope::ClosureShadowed, // `t_outer = 2` in `catch (t_outer)` handler (shadowed!)
            ]
        );
    }

    #[test]
    fn write_scanner_handles_diverging_branches_try_catch_compound_and_loops() {
        let stmts = vec![
            // Diverging `if` outside `try`: `div_throw` and `div_panic` skipped in NON_DIVERGING.
            Stmt::If(
                jsast::id("cond"),
                vec![
                    assign("div_throw", jsast::num(1.0)),
                    Stmt::Throw(Expr::Str("boom".to_owned())),
                ],
                Some(vec![
                    assign("div_panic", jsast::num(2.0)),
                    Stmt::ExprStmt(jsast::call(jsast::id("core$panicking$panic"), vec![])),
                ]),
            ),
            // Inside `try { if (c) { in_try = 1; throw "e"; } } catch (err) { in_catch = 2; }`:
            // diverging branches MUST NOT be skipped because `throw` transfers to `handler`.
            Stmt::TryCatch {
                body: vec![Stmt::If(
                    jsast::id("cond"),
                    vec![
                        assign("in_try", jsast::num(1.0)),
                        Stmt::Throw(Expr::Str("e".to_owned())),
                    ],
                    None,
                )],
                binding: "err".to_owned(),
                handler: vec![assign("in_catch", jsast::num(2.0))],
            },
            // Compound assignment and loop header/body writes.
            compound_assign("acc", CompoundOp::Add, jsast::num(1.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::StrictNe,
                    Box::new(jsast::assign(
                        AssignTarget::ident("hdr_w"),
                        jsast::call(jsast::id("next"), vec![]),
                    )),
                    Box::new(jsast::num(0.0)),
                ),
                vec![assign("while_body", jsast::num(1.0))],
            ),
            Stmt::LoopForever(vec![assign("loop_body", jsast::num(1.0))]),
        ];

        let mut all_w = HashSet::new();
        collect_written_idents_stmts_with(&stmts, &mut all_w, WriteScanMode::ALL);
        assert_eq!(
            all_w,
            set(&[
                "div_throw",
                "div_panic",
                "in_try",
                "err",
                "in_catch",
                "acc",
                "hdr_w",
                "while_body",
                "loop_body",
            ])
        );

        let mut non_div = HashSet::new();
        collect_written_idents_stmts_with(&stmts, &mut non_div, WriteScanMode::NON_DIVERGING);
        assert_eq!(
            non_div,
            set(&[
                "in_try",
                "err",
                "in_catch",
                "acc",
                "hdr_w",
                "while_body",
                "loop_body",
            ])
        );
    }

    #[test]
    fn raw_js_is_conservative_across_all_scanners() {
        let raw_expr = Expr::Raw("/* opaque */".to_owned());
        let raw_stmt_list = vec![Stmt::Raw("x = 1;".to_owned())];
        let raw_expr_stmts = vec![Stmt::ExprStmt(raw_expr.clone())];
        let locals = set(&["a", "b"]);
        let btree_locals = btree(&["a", "b"]);

        let mut out = HashSet::new();
        assert!(collect_written_idents_stmts(&raw_stmt_list, &mut out).has_raw);
        assert!(collect_written_idents_expr(&raw_expr, &mut out).has_raw);
        assert!(expr_writes_ident(&raw_expr, "a"));
        assert!(expr_mentions_ident(&raw_expr, "a"));
        assert!(expr_mentions_any_local_ident(&raw_expr, &locals));

        assert!(scan_local_rw_usage(&raw_stmt_list, None).has_raw);
        assert!(scan_local_rw_usage(&raw_expr_stmts, None).has_raw);

        assert_eq!(
            collect_closure_captured(&raw_stmt_list, &locals, ClosureShadowMode::RespectShadowing),
            locals
        );
        assert_eq!(
            collect_closure_captured(&raw_expr_stmts, &locals, ClosureShadowMode::Conservative),
            locals
        );
        let mut btree_out = BTreeSet::new();
        collect_closure_captured_btree(&raw_expr_stmts, &btree_locals, &mut btree_out);
        assert_eq!(btree_out, btree_locals);

        struct RawProbe(usize);
        impl LocalUsePolicy for RawProbe {
            fn on_other_use(&mut self, _name: &str, _in_closure: bool) {}
            fn on_raw(&mut self) {
                self.0 += 1;
            }
        }
        let mut probe = RawProbe(0);
        scan_local_uses(&raw_stmt_list, &locals, &mut probe);
        scan_local_uses(&raw_expr_stmts, &locals, &mut probe);
        assert_eq!(probe.0, 2);
    }

    #[test]
    fn scan_local_rw_usage_respects_uninit_compound_closures_and_filter() {
        let stmts = vec![
            Stmt::Let("uninit".to_owned(), None),
            Stmt::Lets(vec![
                ("u2".to_owned(), None),
                ("init_v".to_owned(), Some(jsast::num(1.0))),
            ]),
            Stmt::Const("c".to_owned(), jsast::id("init_v")),
            assign("uninit", jsast::id("c")),
            compound_assign("uninit", CompoundOp::Add, jsast::num(5.0)),
            Stmt::TryCatch {
                body: vec![],
                binding: "err".to_owned(),
                handler: vec![Stmt::ExprStmt(jsast::id("err"))],
            },
            Stmt::ExprStmt(Expr::Arrow(
                vec!["p".to_owned()],
                ArrowBody::Expr(Box::new(Expr::Binary(
                    BinOp::Add,
                    Box::new(jsast::id("p")),
                    Box::new(jsast::id("cap")),
                ))),
            )),
        ];

        let summary = scan_local_rw_usage(&stmts, None);
        assert!(!summary.has_raw);
        // `let u2;` is uninitialized and never assigned, so it is not recorded as a write.
        assert!(!summary.usage.contains_key("u2"));
        // `let uninit;` does not count as a write; `uninit = c` adds 1 write (0 reads);
        // `uninit += 5` adds 1 write AND 1 read.
        assert_eq!(
            summary.usage["uninit"],
            LocalRwUsage {
                writes: 2,
                reads: 1,
                in_closure: false,
                shadowed: false,
            }
        );
        assert_eq!(summary.usage["init_v"].writes, 1);
        assert_eq!(summary.usage["init_v"].reads, 1);
        assert_eq!(summary.usage["c"].writes, 1);
        assert_eq!(summary.usage["c"].reads, 1);
        assert!(summary.usage["err"].shadowed);
        assert!(!summary.usage["err"].in_closure);
        assert!(summary.usage["p"].shadowed);
        assert!(summary.usage["p"].in_closure);
        assert_eq!(summary.usage["cap"].reads, 1);
        assert!(summary.usage["cap"].in_closure);

        // Filtered scan tracks only names in `filter`.
        let filter = set(&["uninit", "cap"]);
        let filtered = scan_local_rw_usage(&stmts, Some(&filter));
        assert_eq!(filtered.usage.len(), 2);
        assert!(filtered.usage.contains_key("uninit"));
        assert!(filtered.usage.contains_key("cap"));
    }

    #[test]
    fn closure_capture_distinguishes_conservative_and_shadowing_modes() {
        let stmts = vec![
            Stmt::ExprStmt(Expr::Arrow(
                vec!["param".to_owned()],
                ArrowBody::Block(vec![
                    Stmt::Let("inner".to_owned(), Some(jsast::num(1.0))),
                    Stmt::Switch(
                        jsast::num(0.0),
                        vec![
                            jsast::case(
                                jsast::num(0.0),
                                vec![Stmt::Let("sw".to_owned(), Some(jsast::num(2.0)))],
                            ),
                            jsast::case(jsast::num(1.0), vec![Stmt::ExprStmt(jsast::id("sw"))]),
                        ],
                    ),
                    Stmt::TryCatch {
                        body: vec![Stmt::ExprStmt(jsast::id("in_try"))],
                        binding: "c_bind".to_owned(),
                        handler: vec![Stmt::ExprStmt(jsast::id("c_bind"))],
                    },
                    Stmt::Return(Some(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("param")),
                            Box::new(jsast::id("inner")),
                        )),
                        Box::new(jsast::id("free")),
                    ))),
                ]),
            )),
            // Outer reference outside any closure must never count as captured.
            Stmt::ExprStmt(jsast::id("outer_only")),
        ];
        let locals = set(&[
            "param",
            "inner",
            "sw",
            "in_try",
            "c_bind",
            "free",
            "outer_only",
        ]);

        let respect =
            collect_closure_captured(&stmts, &locals, ClosureShadowMode::RespectShadowing);
        assert_eq!(respect, set(&["in_try", "free"]));

        let conservative =
            collect_closure_captured(&stmts, &locals, ClosureShadowMode::Conservative);
        assert_eq!(
            conservative,
            set(&["param", "inner", "sw", "in_try", "c_bind", "free"])
        );

        let mut btree_out = BTreeSet::new();
        collect_closure_captured_btree(
            &stmts,
            &btree(&[
                "param",
                "inner",
                "sw",
                "in_try",
                "c_bind",
                "free",
                "outer_only",
            ]),
            &mut btree_out,
        );
        assert_eq!(
            btree_out,
            btree(&["param", "inner", "sw", "in_try", "c_bind", "free"])
        );
    }

    #[test]
    fn scan_local_uses_policy_respects_consumed_patterns_and_shadow_modes() {
        #[derive(Default)]
        struct Probe {
            writes: Vec<String>,
            consumed_reads: Vec<String>,
            consumed_lhs: Vec<String>,
            other_uses: Vec<(String, bool)>,
            decl_bindings: Vec<(String, bool)>,
        }

        struct ConservativeProbe(Probe);
        impl LocalUsePolicy for ConservativeProbe {
            const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::Conservative;
            fn on_stmt_write(&mut self, name: &str, _rhs: &Expr) -> bool {
                self.0.writes.push(name.to_owned());
                true
            }
            fn on_decl_binding(&mut self, name: &str, _kind: LocalWrite<'_>, in_closure: bool) {
                self.0.decl_bindings.push((name.to_owned(), in_closure));
            }
            fn match_expr<'a>(
                &mut self,
                expr: &'a Expr,
                locals: &HashSet<String>,
            ) -> LocalUseMatch<'a> {
                if let Some(id) = ident_member(expr, "v") {
                    if locals.contains(id) {
                        self.0.consumed_reads.push(id.to_owned());
                        return LocalUseMatch::Consumed;
                    }
                }
                LocalUseMatch::NoMatch
            }
            fn match_assign_lhs<'a>(
                &mut self,
                lhs: &'a AssignTarget,
                locals: &HashSet<String>,
            ) -> LocalUseMatch<'a> {
                if let AssignTarget::Member(obj, prop) = lhs {
                    if prop == "v" {
                        if let Expr::Ident(id) = obj.as_ref() {
                            if locals.contains(id) {
                                self.0.consumed_lhs.push(id.clone());
                                return LocalUseMatch::Consumed;
                            }
                        }
                    }
                }
                LocalUseMatch::NoMatch
            }
            fn on_other_use(&mut self, name: &str, in_closure: bool) {
                self.0.other_uses.push((name.to_owned(), in_closure));
            }
        }

        struct ShadowRespectingProbe(Probe);
        impl LocalUsePolicy for ShadowRespectingProbe {
            const SHADOW_MODE: ClosureShadowMode = ClosureShadowMode::RespectShadowing;
            fn on_stmt_write(&mut self, name: &str, _rhs: &Expr) -> bool {
                self.0.writes.push(name.to_owned());
                true
            }
            fn on_decl_binding(&mut self, name: &str, _kind: LocalWrite<'_>, in_closure: bool) {
                self.0.decl_bindings.push((name.to_owned(), in_closure));
            }
            fn on_other_use(&mut self, name: &str, in_closure: bool) {
                self.0.other_uses.push((name.to_owned(), in_closure));
            }
        }

        let stmts = vec![
            assign("x", jsast::num(1.0)),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("x"), "v"),
                jsast::member(jsast::id("y"), "v"),
            ),
            // Shadowed param `x` and block `let y` inside arrow; free `z` inside arrow.
            Stmt::ExprStmt(Expr::Arrow(
                vec!["x".to_owned()],
                ArrowBody::Block(vec![
                    Stmt::Let("y".to_owned(), Some(jsast::num(0.0))),
                    Stmt::ExprStmt(jsast::id("x")),
                    Stmt::ExprStmt(jsast::id("y")),
                    Stmt::ExprStmt(jsast::id("z")),
                ]),
            )),
        ];
        let locals = set(&["x", "y", "z"]);

        let mut cons = ConservativeProbe(Probe::default());
        scan_local_uses(&stmts, &locals, &mut cons);
        assert_eq!(cons.0.writes, vec!["x"]);
        assert_eq!(cons.0.consumed_lhs, vec!["x"]);
        assert_eq!(cons.0.consumed_reads, vec!["y"]);
        // Conservative mode reports `x`, `y`, and `z` inside the closure (and `let y`).
        assert_eq!(cons.0.decl_bindings, vec![("y".to_owned(), true)]);
        assert_eq!(
            cons.0.other_uses,
            vec![
                ("x".to_owned(), true),
                ("y".to_owned(), true),
                ("z".to_owned(), true),
            ]
        );

        let mut resp = ShadowRespectingProbe(Probe::default());
        scan_local_uses(&stmts, &locals, &mut resp);
        assert!(resp.0.decl_bindings.is_empty());
        // `x` and `y` in the arrow are shadowed, so only outer `x.v`/`y.v` and free closure `z` fire.
        assert_eq!(
            resp.0.other_uses,
            vec![
                ("x".to_owned(), false),
                ("y".to_owned(), false),
                ("z".to_owned(), true),
            ]
        );
    }

    #[test]
    fn predicates_literals_and_ident_helpers_preserve_edge_cases() {
        // Signed zero vs positive zero.
        let neg_zero = Expr::Num(-0.0);
        let pos_zero = Expr::Num(0.0);
        assert!(is_zero_num(&neg_zero));
        assert!(!is_pos_zero(&neg_zero));
        assert!(is_pos_zero(&pos_zero));
        assert!(is_pos_zero(&Expr::RawNum("0".to_owned())));

        // Pure atoms vs simple atoms.
        let neg_one = Expr::Unary(UnOp::Neg, Box::new(Expr::Num(1.0)));
        assert!(!is_simple_atom(&neg_one));
        assert!(is_pure_atom(&neg_one));
        assert!(!is_pure_atom(&Expr::Unary(
            UnOp::Neg,
            Box::new(jsast::id("x"))
        )));

        // Integer & f64 literal extraction.
        assert_eq!(exact_f64_lit(&neg_one), Some(-1.0));
        assert_eq!(exact_i32(&neg_one), Some(-1));
        assert_eq!(exact_u32(&Expr::Num(4_294_967_295.0)), Some(u32::MAX));
        assert_eq!(to_i32_bits(&Expr::Num(4_294_967_295.0)), Some(-1));
        assert_eq!(to_i32_bits(&neg_one), Some(-1));
        assert_eq!(
            num_expr_i32(-5),
            Expr::Unary(UnOp::Neg, Box::new(Expr::Num(5.0)))
        );
        assert_eq!(num_expr_i32(7), Expr::Num(7.0));

        // Callee & bool helpers.
        let abs_call = jsast::call(
            jsast::member(jsast::id("Math"), "abs"),
            vec![jsast::id("x")],
        );
        assert_eq!(
            math_call(&abs_call).map(|(m, a)| (m, a.len())),
            Some(("abs", 1))
        );
        assert!(is_pure_math_callee(&jsast::member(
            jsast::id("Math"),
            "imul"
        )));
        assert!(!is_pure_math_callee(&jsast::member(
            jsast::id("Math"),
            "random"
        )));
        assert_eq!(
            negate_bool_expr(&Expr::Unary(UnOp::Not, Box::new(jsast::id("flag")))),
            jsast::id("flag")
        );

        // Read counting, substitution, and local renaming skip plain assignment LHS and closures.
        let mut stmts = vec![
            assign("x", jsast::id("y")),
            Stmt::ExprStmt(Expr::Arrow(
                vec![],
                ArrowBody::Expr(Box::new(jsast::id("y"))),
            )),
        ];
        assert!(!stmts_read_ident(&stmts, "x"));
        assert!(stmts_read_ident(&stmts, "y"));
        assert_eq!(tally_ident_reads_stmts(&stmts).get("y"), Some(&2));

        subst_ident_stmt(&mut stmts[0], "x", &jsast::num(9.0));
        assert_eq!(stmts[0], assign("x", jsast::id("y"))); // LHS untouched
        subst_ident_stmt(&mut stmts[0], "y", &jsast::num(9.0));
        assert_eq!(stmts[0], assign("x", jsast::num(9.0)));

        let rename = HashMap::from([("y".to_owned(), "y2".to_owned())]);
        rename_idents_local_stmts(&mut stmts, &rename);
        // Arrow body `y` was skipped by `rename_idents_local_stmts`.
        assert_eq!(
            stmts[1],
            Stmt::ExprStmt(Expr::Arrow(
                vec![],
                ArrowBody::Expr(Box::new(jsast::id("y")))
            ))
        );

        // Local collection & fresh name allocation.
        let body = vec![
            Stmt::Let("a".to_owned(), None),
            Stmt::Const("t0".to_owned(), jsast::num(1.0)),
            assign("a", jsast::num(2.0)),
        ];
        let (mut locals, uninit) = collect_fn_locals(&["p".to_owned()], &body);
        assert_eq!(locals, set(&["p", "a", "t0"]));
        assert_eq!(uninit, set(&["a"]));
        let mut extra = Vec::new();
        assert_eq!(alloc_fresh_local(&mut locals, &mut extra, "t"), "t1");
        assert_eq!(extra, vec![("t1".to_owned(), None)]);
    }

    #[test]
    fn typed_array_kind_tables_helpers_and_round_trips() {
        for (idx, kind) in TypedArrayKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.raw_tag() as usize, idx);
            assert_eq!(TypedArrayKind::from_raw_kind(idx as u8), Some(kind));
            assert_eq!(TypedArrayKind::from_ctor_name(kind.ctor_name()), Some(kind));
            assert_eq!(
                kind.grow_helper().name(),
                format!("nv_grow_{}", kind.suffix())
            );
            assert_eq!(
                kind.with_cap_helper().name(),
                format!("nv_with_cap_{}", kind.suffix())
            );
            assert_eq!(
                kind.zeroed_helper().name(),
                format!("nv_zeroed_{}", kind.suffix())
            );
            assert_eq!(
                kind.reserve_helper().name(),
                format!("nv_reserve_{}", kind.suffix())
            );
        }
        assert_eq!(TypedArrayKind::from_raw_kind(8), None);
        assert_eq!(TypedArrayKind::from_ctor_name("BigInt64Array"), None);

        let call = call_rt(ShimHelper::Sfp, vec![jsast::id("p"), jsast::num(4.0)]);
        assert_eq!(
            rt_shim_call(&call).map(|(h, args)| (h, args.len())),
            Some((ShimHelper::Sfp, 2))
        );
        assert_eq!(
            rt_shim_member(&rt_member_expr(ShimHelper::PodDv)),
            Some(ShimHelper::PodDv)
        );
    }

    #[test]
    fn write_scope_predicates_and_ctx_invariants() {
        assert!(WriteScope::Direct.is_direct());
        assert!(!WriteScope::Direct.in_closure());
        assert!(WriteScope::Direct.targets_outer());

        assert!(!WriteScope::ClosureFree.is_direct());
        assert!(WriteScope::ClosureFree.in_closure());
        assert!(WriteScope::ClosureFree.targets_outer());

        assert!(!WriteScope::ClosureShadowed.is_direct());
        assert!(WriteScope::ClosureShadowed.in_closure());
        assert!(!WriteScope::ClosureShadowed.targets_outer());

        let direct = LocalWriteCtx::new(WriteScope::Direct);
        assert_eq!(direct.scope, WriteScope::Direct);
    }
}
