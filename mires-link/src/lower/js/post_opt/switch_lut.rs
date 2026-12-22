//! Dense ASCII delimiter membership lowering to 128/256-byte `Uint8Array` LUTs and chained
//! string / integer equality `if / else if` & guard chain lowering to `switch (x)`.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit, VisitMut,
};
use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{
    exact_f64_lit, exact_i32, exact_u32, exact_u8, has_unlabeled_switch_break, math_member,
    num_expr_i32, rt_shim_call, stmts_definitely_exit, visit_local_writes_expr_with,
    visit_local_writes_stmts_with, LocalWrite, WriteScanMode,
};
use super::fold::is_pure_index_expr;

// =============================================================================================
// Lightweight flow-sensitive numeric domain tracking for sound LUT lowering
// =============================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypedArrayElem {
    NonNegI31,
    I32,
    U32,
}

impl TypedArrayElem {
    fn to_load_num_kind(self) -> NumKind {
        match self {
            Self::NonNegI31 => NumKind::NonNegI31OrUndef,
            Self::I32 => NumKind::I32OrUndef,
            Self::U32 => NumKind::U32OrUndef,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumKind {
    NonNegI31,
    U32,
    I32,
    NonNegI31OrNan,
    NonNegI31OrUndef,
    U32OrUndef,
    I32OrUndef,
    Numeric,
    /// Value loaded from a compiler-generated slice buffer (`x$buf[i]` / `x.$b[i]`) whose
    /// runtime element type is not statically known in pure JS AST. Only eligible for
    /// equality-only LUTs and sparse-switch bitmask guards with an explicit `typeof === "number"`
    /// guard (folded away by V8 for `Uint8Array` loads).
    MaybeNumSliceElem,
}

impl NumKind {
    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        if matches!(self, Self::MaybeNumSliceElem) || matches!(other, Self::MaybeNumSliceElem) {
            return Self::MaybeNumSliceElem;
        }
        match (self, other) {
            (Self::NonNegI31, Self::U32) | (Self::U32, Self::NonNegI31) => Self::U32,
            (Self::NonNegI31, Self::I32) | (Self::I32, Self::NonNegI31) => Self::I32,
            (Self::NonNegI31, Self::NonNegI31OrNan) | (Self::NonNegI31OrNan, Self::NonNegI31) => {
                Self::NonNegI31OrNan
            }
            (Self::NonNegI31, Self::NonNegI31OrUndef)
            | (Self::NonNegI31OrUndef, Self::NonNegI31) => Self::NonNegI31OrUndef,
            (Self::U32 | Self::NonNegI31 | Self::NonNegI31OrUndef, Self::U32OrUndef)
            | (Self::U32OrUndef, Self::U32 | Self::NonNegI31 | Self::NonNegI31OrUndef)
            | (Self::U32, Self::NonNegI31OrUndef)
            | (Self::NonNegI31OrUndef, Self::U32) => Self::U32OrUndef,
            (Self::I32 | Self::NonNegI31 | Self::NonNegI31OrUndef, Self::I32OrUndef)
            | (Self::I32OrUndef, Self::I32 | Self::NonNegI31 | Self::NonNegI31OrUndef)
            | (Self::I32, Self::NonNegI31OrUndef)
            | (Self::NonNegI31OrUndef, Self::I32) => Self::I32OrUndef,
            _ => Self::Numeric,
        }
    }

    fn is_exact_int32_or_u32(self) -> bool {
        matches!(self, Self::NonNegI31 | Self::U32 | Self::I32)
    }

    fn is_guaranteed_number(self) -> bool {
        matches!(
            self,
            Self::NonNegI31 | Self::U32 | Self::I32 | Self::NonNegI31OrNan | Self::Numeric
        )
    }

    fn is_or_undef(self) -> bool {
        matches!(
            self,
            Self::NonNegI31OrUndef | Self::U32OrUndef | Self::I32OrUndef
        )
    }

    fn is_maybe_slice_elem(self) -> bool {
        self == Self::MaybeNumSliceElem
    }

    fn is_int_or_nan_or_undef(self) -> bool {
        matches!(
            self,
            Self::NonNegI31
                | Self::U32
                | Self::I32
                | Self::NonNegI31OrNan
                | Self::NonNegI31OrUndef
                | Self::U32OrUndef
                | Self::I32OrUndef
        )
    }

    fn refined_finite_non_undef(self) -> Option<Self> {
        match self {
            Self::NonNegI31OrNan | Self::NonNegI31OrUndef => Some(Self::NonNegI31),
            Self::U32OrUndef => Some(Self::U32),
            Self::I32OrUndef => Some(Self::I32),
            _ => None,
        }
    }
}

/// Mutually exclusive flow-sensitive numeric/nullability/TypedArray state for one tracked variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarNumState {
    Num(NumKind),
    KnownNull,
    Nullable(NumKind),
    TypedArr(TypedArrayElem),
    SliceOf(TypedArrayElem),
}

impl VarNumState {
    fn join(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => Some(Self::Num(a.join(b))),
            (Self::KnownNull, Self::KnownNull) => Some(Self::KnownNull),
            (Self::Num(k) | Self::Nullable(k), Self::KnownNull)
            | (Self::KnownNull, Self::Num(k) | Self::Nullable(k)) => Some(Self::Nullable(k)),
            (Self::Num(a) | Self::Nullable(a), Self::Num(b) | Self::Nullable(b)) => {
                Some(Self::Nullable(a.join(b)))
            }
            (Self::TypedArr(a), Self::TypedArr(b)) if a == b => Some(Self::TypedArr(a)),
            (Self::SliceOf(a), Self::SliceOf(b)) if a == b => Some(Self::SliceOf(a)),
            _ => None,
        }
    }
}

#[derive(Default)]
struct NumEnv {
    vars: HashMap<String, VarNumState>,
    undo: Vec<(String, Option<VarNumState>)>,
    recording_depth: usize,
}

impl NumEnv {
    fn set(&mut self, var: &str, state: VarNumState) {
        if let Some(slot) = self.vars.get_mut(var) {
            if *slot == state {
                return;
            }
            let old = *slot;
            *slot = state;
            if self.recording_depth > 0 {
                self.undo.push((var.to_owned(), Some(old)));
            }
        } else {
            self.vars.insert(var.to_owned(), state);
            if self.recording_depth > 0 {
                self.undo.push((var.to_owned(), None));
            }
        }
    }

    fn invalidate(&mut self, var: &str) {
        if let Some((key, old)) = self.vars.remove_entry(var) {
            if self.recording_depth > 0 {
                self.undo.push((key, Some(old)));
            }
        }
    }

    fn checkpoint(&mut self) -> usize {
        self.recording_depth += 1;
        self.undo.len()
    }

    fn rollback(&mut self, mark: usize) {
        debug_assert!(self.recording_depth > 0);
        self.recording_depth -= 1;
        while self.undo.len() > mark {
            let (k, prev) = self.undo.pop().expect("invariant: undo len > mark");
            match prev {
                Some(v) => {
                    self.vars.insert(k, v);
                }
                None => {
                    self.vars.remove(&k);
                }
            }
        }
    }

    fn rollback_capturing_final(&mut self, mark: usize) -> HashMap<String, Option<VarNumState>> {
        debug_assert!(self.recording_depth > 0);
        self.recording_depth -= 1;
        let mut finals: HashMap<String, Option<VarNumState>> = HashMap::new();
        while self.undo.len() > mark {
            let (k, prev) = self.undo.pop().expect("invariant: undo len > mark");
            if !finals.contains_key(&k) {
                let cur = self.vars.get(&k).copied();
                finals.insert(k.clone(), cur);
            }
            match prev {
                Some(v) => {
                    self.vars.insert(k, v);
                }
                None => {
                    self.vars.remove(&k);
                }
            }
        }
        finals
    }

    fn commit_checkpoint(&mut self, mark: usize) {
        debug_assert!(self.recording_depth > 0);
        self.recording_depth -= 1;
        if self.recording_depth == 0 {
            self.undo.truncate(mark);
        }
    }

    fn collect_orig_and_commit(&mut self, mark: usize) -> HashMap<String, Option<VarNumState>> {
        debug_assert!(self.recording_depth > 0);
        let mut orig: HashMap<String, Option<VarNumState>> = HashMap::new();
        for (k, prev) in &self.undo[mark..] {
            if !orig.contains_key(k) {
                orig.insert(k.clone(), *prev);
            }
        }
        self.commit_checkpoint(mark);
        orig
    }

    fn apply_delta(&mut self, delta: HashMap<String, Option<VarNumState>>) {
        for (k, val) in delta {
            match val {
                Some(state) => self.set(&k, state),
                None => self.invalidate(&k),
            }
        }
    }

    fn join_branch_deltas(
        &mut self,
        then_final: &HashMap<String, Option<VarNumState>>,
        else_orig: HashMap<String, Option<VarNumState>>,
    ) {
        for (k, then_val) in then_final {
            let else_val = self.vars.get(k).copied();
            match then_val.zip(else_val).and_then(|(a, b)| a.join(b)) {
                Some(joined) => self.set(k, joined),
                None => self.invalidate(k),
            }
        }
        for (k, orig_val) in else_orig {
            if then_final.contains_key(&k) {
                continue;
            }
            let else_val = self.vars.get(&k).copied();
            match orig_val.zip(else_val).and_then(|(a, b)| a.join(b)) {
                Some(joined) => self.set(&k, joined),
                None => self.invalidate(&k),
            }
        }
    }

    fn invalidate_written_expr(&mut self, expr: &Expr) {
        if self.vars.is_empty() {
            return;
        }
        visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _kind, ctx| {
            if ctx.scope.targets_outer() {
                self.invalidate(name);
            }
        });
    }

    fn invalidate_written_stmts(&mut self, stmts: &[Stmt]) {
        if self.vars.is_empty() {
            return;
        }
        visit_local_writes_stmts_with(stmts, WriteScanMode::ALL, |name, _kind, ctx| {
            if ctx.scope.targets_outer() {
                self.invalidate(name);
            }
        });
    }

    fn invalidate_written_loop_stmts(&mut self, stmts: &[Stmt]) {
        if self.vars.is_empty() {
            return;
        }
        let mut keep_numeric: HashMap<String, bool> = HashMap::new();
        let is_self_numeric_rhs = |name: &str, expr: &Expr| -> bool {
            match expr {
                Expr::Num(_) => true,
                Expr::Binary(BinOp::UShr, _, _) => true,
                Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
                    (matches!(l.as_ref(), Expr::Ident(id) if id == name)
                        && matches!(r.as_ref(), Expr::Num(_)))
                        || (matches!(r.as_ref(), Expr::Num(_))
                            && matches!(l.as_ref(), Expr::Ident(id) if id == name))
                }
                Expr::Binary(BinOp::BitOr, l, r) => {
                    matches!(r.as_ref(), Expr::Num(n) if *n == 0.0)
                        && matches!(
                            l.as_ref(),
                            Expr::Binary(BinOp::Add | BinOp::Sub, ll, rr)
                                if matches!(ll.as_ref(), Expr::Ident(id) if id == name)
                                    && matches!(rr.as_ref(), Expr::Num(_))
                        )
                }
                _ => false,
            }
        };
        visit_local_writes_stmts_with(stmts, WriteScanMode::ALL, |name, kind, ctx| {
            if !ctx.scope.targets_outer() {
                return;
            }
            let was_num = matches!(
                self.vars.get(name),
                Some(VarNumState::Num(k)) if k.is_guaranteed_number()
            );
            if !was_num {
                keep_numeric.insert(name.to_owned(), false);
                return;
            }
            let ok = match kind {
                LocalWrite::Assign(rhs) => is_self_numeric_rhs(name, rhs),
                _ => false,
            };
            keep_numeric
                .entry(name.to_owned())
                .and_modify(|prev| *prev &= ok)
                .or_insert(ok);
        });
        for (name, preserve) in keep_numeric {
            if preserve {
                self.set(&name, VarNumState::Num(NumKind::Numeric));
            } else {
                self.invalidate(&name);
            }
        }
    }

    fn classify_typed_array(&self, expr: &Expr) -> Option<TypedArrayElem> {
        match expr {
            Expr::Ident(id) => match self.vars.get(id) {
                Some(&VarNumState::TypedArr(elem)) => Some(elem),
                _ => None,
            },
            Expr::New(ctor, _) => match ctor.as_ref() {
                Expr::Ident(name) => match name.as_str() {
                    "Uint8Array" | "Uint8ClampedArray" | "Uint16Array" => {
                        Some(TypedArrayElem::NonNegI31)
                    }
                    "Int8Array" | "Int16Array" | "Int32Array" => Some(TypedArrayElem::I32),
                    "Uint32Array" => Some(TypedArrayElem::U32),
                    _ => None,
                },
                _ => None,
            },
            Expr::Call(callee, _) => {
                if let Some((helper, _)) = rt_shim_call(expr) {
                    if matches!(helper, ShimHelper::BstrBytes | ShimHelper::BstrBytesConst) {
                        return Some(TypedArrayElem::NonNegI31);
                    }
                }
                if let Expr::Member(obj, prop) = callee.as_ref() {
                    if matches!(prop.as_str(), "subarray" | "slice") {
                        return self.classify_typed_array(obj);
                    }
                }
                None
            }
            Expr::Member(obj, prop) if prop == "buf" => match rt_shim_call(obj) {
                Some((
                    ShimHelper::NvWithCapU8
                    | ShimHelper::NvWithCapU16
                    | ShimHelper::NvZeroedU8
                    | ShimHelper::NvZeroedU16,
                    _,
                )) => Some(TypedArrayElem::NonNegI31),
                Some((
                    ShimHelper::NvWithCapI8
                    | ShimHelper::NvWithCapI16
                    | ShimHelper::NvWithCapI32
                    | ShimHelper::NvZeroedI8
                    | ShimHelper::NvZeroedI16
                    | ShimHelper::NvZeroedI32,
                    _,
                )) => Some(TypedArrayElem::I32),
                Some((ShimHelper::NvWithCapU32 | ShimHelper::NvZeroedU32, _)) => {
                    Some(TypedArrayElem::U32)
                }
                _ => None,
            },
            Expr::Member(obj, prop) if prop == ptr::BUF => match obj.as_ref() {
                Expr::Ident(id) => match self.vars.get(id) {
                    Some(&VarNumState::SliceOf(elem)) => Some(elem),
                    _ => None,
                },
                _ => None,
            },
            Expr::Cond(_, t, e) => self
                .classify_typed_array(t)
                .zip(self.classify_typed_array(e))
                .and_then(|(a, b)| (a == b).then_some(a)),
            _ => None,
        }
    }

    fn classify_slice_of_typed_array(&self, expr: &Expr) -> Option<TypedArrayElem> {
        match expr {
            Expr::Ident(id) => match self.vars.get(id) {
                Some(&VarNumState::SliceOf(elem)) => Some(elem),
                _ => None,
            },
            Expr::Object(entries) => {
                let mut buf = None;
                for (k, v) in entries {
                    if k == ptr::BUF {
                        buf = Some(v);
                        break;
                    }
                }
                self.classify_typed_array(buf?)
            }
            Expr::Cond(_, t, e) => self
                .classify_slice_of_typed_array(t)
                .zip(self.classify_slice_of_typed_array(e))
                .and_then(|(a, b)| (a == b).then_some(a)),
            _ => None,
        }
    }

    fn is_safe_typed_array_index(&self, idx: &Expr) -> bool {
        match idx {
            Expr::Num(_) => true,
            Expr::Ident(_) => self
                .classify_expr(idx)
                .is_some_and(NumKind::is_guaranteed_number),
            Expr::Unary(UnOp::Neg | UnOp::BitNot | UnOp::Pos, inner) => !self
                .classify_expr(inner)
                .is_some_and(NumKind::is_maybe_slice_elem),
            Expr::Binary(
                BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Rem
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => {
                !self
                    .classify_expr(l)
                    .is_some_and(NumKind::is_maybe_slice_elem)
                    && !self
                        .classify_expr(r)
                        .is_some_and(NumKind::is_maybe_slice_elem)
            }
            Expr::Binary(BinOp::Add, l, r) => {
                self.is_safe_typed_array_index(l) && self.is_safe_typed_array_index(r)
            }
            _ => self
                .classify_expr(idx)
                .is_some_and(NumKind::is_guaranteed_number),
        }
    }

    fn is_nonneg_i31_expr(&self, expr: &Expr) -> bool {
        self.classify_expr(expr) == Some(NumKind::NonNegI31)
    }

    fn classify_expr(&self, expr: &Expr) -> Option<NumKind> {
        match expr {
            Expr::Ident(id) => match self.vars.get(id) {
                Some(&VarNumState::Num(k)) => Some(k),
                _ => None,
            },
            Expr::Index(obj, idx) => {
                if let Some(elem) = self.classify_typed_array(obj) {
                    if self.is_safe_typed_array_index(idx) {
                        return Some(elem.to_load_num_kind());
                    }
                }
                let is_slice_param_buf = match obj.as_ref() {
                    Expr::Ident(name) => name.ends_with("$buf"),
                    Expr::Member(inner, prop) if prop == ptr::BUF => {
                        matches!(inner.as_ref(), Expr::Ident(_))
                    }
                    _ => false,
                };
                if is_slice_param_buf && !matches!(idx.as_ref(), Expr::Str(_)) {
                    return Some(NumKind::MaybeNumSliceElem);
                }
                None
            }
            Expr::Num(_) => Some(if let Some(v) = exact_i32(expr) {
                if v >= 0 {
                    NumKind::NonNegI31
                } else {
                    NumKind::I32
                }
            } else if exact_u32(expr).is_some() {
                NumKind::U32
            } else {
                NumKind::Numeric
            }),
            Expr::Unary(UnOp::Neg, inner) => {
                if let Some(v) = exact_i32(expr) {
                    Some(if v >= 0 {
                        NumKind::NonNegI31
                    } else {
                        NumKind::I32
                    })
                } else if exact_u32(expr).is_some() {
                    Some(NumKind::U32)
                } else {
                    self.classify_expr(inner)
                        .filter(|k| !k.is_maybe_slice_elem())
                        .map(|_| NumKind::Numeric)
                }
            }
            Expr::Unary(UnOp::BitNot, inner) => self
                .classify_expr(inner)
                .filter(|k| !k.is_maybe_slice_elem())
                .map(|_| NumKind::I32),
            Expr::Unary(UnOp::Pos, _) => Some(NumKind::Numeric),
            Expr::Binary(BinOp::UShr, _, r) => {
                Some(if exact_u32(r).is_some_and(|k| (k & 31) >= 1) {
                    NumKind::NonNegI31
                } else {
                    NumKind::U32
                })
            }
            Expr::Binary(BinOp::BitAnd, l, r) => {
                let lk = self.classify_expr(l).filter(|k| !k.is_maybe_slice_elem());
                let rk = self.classify_expr(r).filter(|k| !k.is_maybe_slice_elem());
                if lk.is_none() && rk.is_none() {
                    None
                } else {
                    Some(
                        if self.is_nonneg_i31_expr(l) || self.is_nonneg_i31_expr(r) {
                            NumKind::NonNegI31
                        } else {
                            NumKind::I32
                        },
                    )
                }
            }
            Expr::Binary(BinOp::BitOr | BinOp::BitXor, l, r) => {
                let lk = self.classify_expr(l).filter(|k| !k.is_maybe_slice_elem());
                let rk = self.classify_expr(r).filter(|k| !k.is_maybe_slice_elem());
                if lk.is_none() && rk.is_none() {
                    None
                } else {
                    Some(
                        if self.is_nonneg_i31_expr(l) && self.is_nonneg_i31_expr(r) {
                            NumKind::NonNegI31
                        } else {
                            NumKind::I32
                        },
                    )
                }
            }
            Expr::Binary(BinOp::Shl | BinOp::Shr, l, r) => (self
                .classify_expr(l)
                .is_some_and(|k| !k.is_maybe_slice_elem())
                || self
                    .classify_expr(r)
                    .is_some_and(|k| !k.is_maybe_slice_elem()))
            .then_some(NumKind::I32),
            Expr::Binary(BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, l, r) => (self
                .classify_expr(l)
                .is_some_and(|k| !k.is_maybe_slice_elem())
                || self
                    .classify_expr(r)
                    .is_some_and(|k| !k.is_maybe_slice_elem()))
            .then_some(NumKind::Numeric),
            Expr::Binary(BinOp::Add, l, r)
                if self
                    .classify_expr(l)
                    .is_some_and(|k| !k.is_maybe_slice_elem())
                    && self
                        .classify_expr(r)
                        .is_some_and(|k| !k.is_maybe_slice_elem()) =>
            {
                Some(NumKind::Numeric)
            }
            Expr::Call(callee, args) => match (math_member(callee), args.as_slice()) {
                (Some("clz32"), [ArgOrElem::Value(_)]) => Some(NumKind::NonNegI31),
                (Some("imul"), [ArgOrElem::Value(_), ArgOrElem::Value(_)]) => Some(NumKind::I32),
                _ => matches!(
                    callee.as_ref(),
                    Expr::Member(obj, prop)
                        if prop == "charCodeAt"
                            && matches!(args.as_slice(), [ArgOrElem::Value(_)])
                            && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                )
                .then_some(NumKind::NonNegI31OrNan),
            },
            Expr::Cond(_, t, e) => self
                .classify_expr(t)
                .zip(self.classify_expr(e))
                .map(|(a, b)| a.join(b)),
            _ => None,
        }
    }

    fn update_assign(&mut self, dst: &str, rhs: &Expr) {
        let next = if let Some(k) = self.classify_expr(rhs) {
            Some(VarNumState::Num(k))
        } else if let Some(elem) = self.classify_typed_array(rhs) {
            Some(VarNumState::TypedArr(elem))
        } else if let Some(elem) = self.classify_slice_of_typed_array(rhs) {
            Some(VarNumState::SliceOf(elem))
        } else {
            match rhs {
                Expr::Null => Some(VarNumState::KnownNull),
                Expr::Ident(src) => match self.vars.get(src).copied() {
                    Some(state @ (VarNumState::KnownNull | VarNumState::Nullable(_))) => {
                        Some(state)
                    }
                    _ => None,
                },
                Expr::Cond(_, t, e) => match (self.classify_expr(t), self.classify_expr(e)) {
                    (Some(k), None) if matches!(e.as_ref(), Expr::Null) => {
                        Some(VarNumState::Nullable(k))
                    }
                    (None, Some(k)) if matches!(t.as_ref(), Expr::Null) => {
                        Some(VarNumState::Nullable(k))
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        match next {
            Some(state) => self.set(dst, state),
            None => self.invalidate(dst),
        }
    }

    fn refine_null_check(&mut self, l: &Expr, r: &Expr, is_null_branch: bool) {
        let ident = match (l, r) {
            (Expr::Ident(v), Expr::Null) | (Expr::Null, Expr::Ident(v)) => v,
            _ => return,
        };
        if is_null_branch {
            self.set(ident, VarNumState::KnownNull);
        } else {
            match self.vars.get(ident).copied() {
                Some(VarNumState::KnownNull) => self.invalidate(ident),
                Some(VarNumState::Nullable(nk)) => self.set(ident, VarNumState::Num(nk)),
                Some(VarNumState::Num(_) | VarNumState::TypedArr(_) | VarNumState::SliceOf(_))
                | None => {}
            }
        }
    }

    fn apply_cond_facts(&mut self, cond: &Expr, truth: bool) {
        match (cond, truth) {
            (Expr::Unary(UnOp::Not, inner), t) => self.apply_cond_facts(inner, !t),
            (Expr::Binary(BinOp::And, l, r), true) => {
                self.apply_cond_facts(l, true);
                self.apply_cond_facts(r, true);
            }
            (Expr::Binary(BinOp::Or, l, r), false) => {
                self.apply_cond_facts(l, false);
                self.apply_cond_facts(r, false);
            }
            (Expr::Binary(op, l, r), true) => {
                if matches!(
                    op,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::StrictEq
                ) {
                    if let Expr::Ident(v) = l.as_ref() {
                        if let Some(&VarNumState::Num(k)) = self.vars.get(v) {
                            if let Some(refined) = k.refined_finite_non_undef() {
                                let rhs_ok = exact_f64_lit(r).is_some_and(|n| !n.is_nan())
                                    || (k == NumKind::NonNegI31OrNan
                                        && matches!(r.as_ref(), Expr::Ident(v2) if v2 == v));
                                if rhs_ok {
                                    self.set(v, VarNumState::Num(refined));
                                }
                            }
                        }
                    }
                    if let Expr::Ident(v) = r.as_ref() {
                        if let Some(&VarNumState::Num(k)) = self.vars.get(v) {
                            if let Some(refined) = k.refined_finite_non_undef() {
                                if exact_f64_lit(l).is_some_and(|n| !n.is_nan()) {
                                    self.set(v, VarNumState::Num(refined));
                                }
                            }
                        }
                    }
                }
                match op {
                    BinOp::StrictNe => self.refine_null_check(l, r, false),
                    BinOp::StrictEq => self.refine_null_check(l, r, true),
                    _ => {}
                }
            }
            (Expr::Binary(op, l, r), false) => match op {
                BinOp::StrictEq => self.refine_null_check(l, r, false),
                BinOp::StrictNe => self.refine_null_check(l, r, true),
                _ => {}
            },
            _ => {}
        }
    }
}

fn is_pure_range_operand(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Index(obj, idx) => {
            let obj_ok = match obj.as_ref() {
                Expr::Ident(_) => true,
                Expr::Member(base, prop) => {
                    matches!(base.as_ref(), Expr::Ident(_)) && (prop == ptr::BUF || prop == "buf")
                }
                _ => false,
            };
            obj_ok && is_pure_index_expr(idx)
        }
        Expr::Unary(UnOp::BitNot, inner) => is_pure_index_expr(inner),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            l,
            r,
        ) => is_pure_index_expr(l) && is_pure_index_expr(r),
        Expr::Call(callee, args) => match (math_member(callee), args.as_slice()) {
            (Some("clz32"), [ArgOrElem::Value(a)]) => is_pure_index_expr(a),
            (Some("imul"), [ArgOrElem::Value(a), ArgOrElem::Value(b)]) => {
                is_pure_index_expr(a) && is_pure_index_expr(b)
            }
            _ => matches!(
                (callee.as_ref(), args.as_slice()),
                (Expr::Member(obj, prop), [ArgOrElem::Value(a)])
                    if prop == "charCodeAt"
                        && matches!(obj.as_ref(), Expr::Ident(_) | Expr::Str(_))
                        && is_pure_index_expr(a)
            ),
        },
        _ => false,
    }
}

// =============================================================================================
// Dense ASCII Delimiter Membership -> 128/256-Byte `Uint8Array` LUT
// =============================================================================================

const MIN_LUT_DISTINCT_BYTES: usize = 6;
const MIN_SPARSE_SWITCH_CASES: usize = 3;
const MAX_SPARSE_SWITCH_CASES: usize = 12;

fn build_u8_lut_test(disc: Expr, bytes: &[u8], negated: bool) -> Expr {
    let max_b = bytes.iter().copied().max().unwrap_or(0);
    let len = if max_b <= 127 { 128usize } else { 256usize };
    let mut table = vec![Expr::Num(0.0); len];
    for &b in bytes {
        table[b as usize] = Expr::Num(1.0);
    }
    let lut = jsast::new(jsast::id("Uint8Array"), vec![jsast::array(table)]);
    let load = jsast::index(lut, disc);
    jsast::binary(
        if negated {
            BinOp::StrictNe
        } else {
            BinOp::StrictEq
        },
        load,
        Expr::Num(1.0),
    )
}

fn build_u8_lut_test_for_kind(
    disc: Expr,
    bytes: &[u8],
    negated: bool,
    kind: NumKind,
) -> Option<Expr> {
    if kind.is_guaranteed_number() {
        Some(build_u8_lut_test(disc, bytes, negated))
    } else if kind.is_or_undef() {
        // `+undefined === NaN`, which is a canonical numeric index string on TypedArrays and
        // returns `undefined` without consulting `Object.prototype` (safe under `--polluted-proto`).
        Some(build_u8_lut_test(
            jsast::unary(UnOp::Pos, disc),
            bytes,
            negated,
        ))
    } else if kind.is_maybe_slice_elem() && matches!(disc, Expr::Ident(_)) {
        let typeof_expr = jsast::unary(UnOp::TypeOf, disc.clone());
        let lut_test = build_u8_lut_test(disc, bytes, negated);
        if negated {
            Some(jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictNe, typeof_expr, Expr::Str("number".to_owned())),
                lut_test,
            ))
        } else {
            Some(jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, typeof_expr, Expr::Str("number".to_owned())),
                lut_test,
            ))
        }
    } else {
        None
    }
}

/// Extracts `(operand, byte)` from `c === k` / `k === c` (when `expect_eq == true`) or
/// `c !== k` / `k !== c` / `!(c === k)` (when `expect_eq == false`).
fn extract_byte_eq_term(expr: &Expr, expect_eq: bool) -> Option<(Expr, u8)> {
    match expr {
        Expr::Unary(UnOp::Not, inner) if !expect_eq => extract_byte_eq_term(inner, true),
        Expr::Binary(op, l, r) => {
            let ok = if expect_eq {
                *op == BinOp::StrictEq
            } else {
                *op == BinOp::StrictNe
            };
            if !ok {
                return None;
            }
            if let Some(b) = exact_u8(r) {
                if is_pure_range_operand(l) {
                    return Some(((**l).clone(), b));
                }
            }
            if let Some(b) = exact_u8(l) {
                if is_pure_range_operand(r) {
                    return Some(((**r).clone(), b));
                }
            }
            None
        }
        _ => None,
    }
}

fn flatten_logical<'a>(expr: &'a Expr, op: BinOp, out: &mut Vec<&'a Expr>) {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        if let Expr::Binary(eop, l, r) = cur {
            if *eop == op {
                stack.push(r);
                stack.push(l);
                continue;
            }
        }
        out.push(cur);
    }
}

/// Extracts `(operand, lo, width)` from `(x - lo >>> 0)` where `0 <= lo <= 255` and `x` is pure.
fn extract_u32_sub_lo(expr: &Expr) -> Option<(Expr, u8)> {
    let Expr::Binary(BinOp::UShr, l, r) = expr else {
        return None;
    };
    if exact_u32(r) != Some(0) {
        return None;
    }
    let Expr::Binary(BinOp::Sub, x, lo_e) = l.as_ref() else {
        return None;
    };
    let lo = exact_u8(lo_e)?;
    if !is_pure_range_operand(x) {
        return None;
    }
    Some(((**x).clone(), lo))
}

/// Extracts `(operand, matching_bytes, is_range)` from a single byte equality (`x === k`),
/// unsigned range (`(x - lo >>> 0) <= w`), or two-sided byte range (`lo <= x && x <= hi`).
/// Range terms strictly require `env.classify_expr(&x)` to be an exact 32-bit integer
/// (`NonNegI31 | U32 | I32`), preventing floats/`NaN`/out-of-u32 values from miscompiling.
fn extract_byte_set_term(
    expr: &Expr,
    expect_in: bool,
    env: &NumEnv,
) -> Option<(Expr, Vec<u8>, bool)> {
    if let Some((x, b)) = extract_byte_eq_term(expr, expect_in) {
        return Some((x, vec![b], false));
    }
    if let Expr::Unary(UnOp::Not, inner) = expr {
        return extract_byte_set_term(inner, !expect_in, env);
    }
    if let Expr::Binary(op, l, r) = expr {
        // 1. Folded unsigned range `(x - lo >>> 0) <= w` (or `> w` when `!expect_in`).
        let shifted = if let Some((x, lo)) = extract_u32_sub_lo(l) {
            exact_u8(r).and_then(|w| match (*op, expect_in) {
                (BinOp::Le, true) | (BinOp::Gt, false) => Some((x, lo, w)),
                (BinOp::Lt, true) | (BinOp::Ge, false) if w >= 1 => Some((x, lo, w - 1)),
                _ => None,
            })
        } else if let Some((x, lo)) = extract_u32_sub_lo(r) {
            exact_u8(l).and_then(|w| match (*op, expect_in) {
                (BinOp::Ge, true) | (BinOp::Lt, false) => Some((x, lo, w)),
                (BinOp::Gt, true) | (BinOp::Le, false) if w >= 1 => Some((x, lo, w - 1)),
                _ => None,
            })
        } else {
            None
        };
        if let Some((x, lo, w)) = shifted {
            if let Some(hi) = lo.checked_add(w) {
                if env
                    .classify_expr(&x)
                    .is_some_and(NumKind::is_exact_int32_or_u32)
                {
                    return Some((x, (lo..=hi).collect(), true));
                }
            }
        }

        // 2. Two-sided `lo <= x && x <= hi` (when `expect_in`) or `x < lo || x > hi` (`!expect_in`).
        if (*op == BinOp::And && expect_in) || (*op == BinOp::Or && !expect_in) {
            let bound_of = |e: &Expr, want_in: bool| -> Option<(Expr, bool, u8)> {
                let Expr::Binary(cop, cl, cr) = e else {
                    return None;
                };
                if let Some(c) = exact_u8(cr) {
                    if is_pure_range_operand(cl) {
                        return match (*cop, want_in) {
                            (BinOp::Ge, true) | (BinOp::Lt, false) => {
                                Some(((**cl).clone(), true, c))
                            }
                            (BinOp::Gt, true) | (BinOp::Le, false) if c < 255 => {
                                Some(((**cl).clone(), true, c + 1))
                            }
                            (BinOp::Le, true) | (BinOp::Gt, false) => {
                                Some(((**cl).clone(), false, c))
                            }
                            (BinOp::Lt, true) | (BinOp::Ge, false) if c > 0 => {
                                Some(((**cl).clone(), false, c - 1))
                            }
                            _ => None,
                        };
                    }
                }
                if let Some(c) = exact_u8(cl) {
                    if is_pure_range_operand(cr) {
                        return match (*cop, want_in) {
                            (BinOp::Le, true) | (BinOp::Gt, false) => {
                                Some(((**cr).clone(), true, c))
                            }
                            (BinOp::Lt, true) | (BinOp::Ge, false) if c < 255 => {
                                Some(((**cr).clone(), true, c + 1))
                            }
                            (BinOp::Ge, true) | (BinOp::Lt, false) => {
                                Some(((**cr).clone(), false, c))
                            }
                            (BinOp::Gt, true) | (BinOp::Le, false) if c > 0 => {
                                Some(((**cr).clone(), false, c - 1))
                            }
                            _ => None,
                        };
                    }
                }
                None
            };
            if let (Some((x1, is_lo1, v1)), Some((x2, is_lo2, v2))) =
                (bound_of(l, expect_in), bound_of(r, expect_in))
            {
                if x1 == x2 && is_lo1 != is_lo2 {
                    let (lo, hi) = if is_lo1 { (v1, v2) } else { (v2, v1) };
                    let kind_ok = env.classify_expr(&x1).is_some_and(|k| {
                        if expect_in {
                            k.is_int_or_nan_or_undef()
                        } else {
                            k.is_exact_int32_or_u32()
                        }
                    });
                    if lo <= hi && kind_ok {
                        return Some((x1, (lo..=hi).collect(), true));
                    }
                }
            }
        }
    }
    None
}

fn try_fold_byte_lut_chain(expr: &Expr, op: BinOp, env: &NumEnv) -> Option<Expr> {
    let expect_eq = op == BinOp::Or;
    let mut terms: Vec<&Expr> = Vec::new();
    flatten_logical(expr, op, &mut terms);
    if terms.len() < 3 {
        return None;
    }
    let mut folded_runs: Vec<(usize, usize, Expr)> = Vec::new();
    let mut i = 0usize;
    while i < terms.len() {
        let Some((cand_x, mut bytes, mut has_range)) =
            extract_byte_set_term(terms[i], expect_eq, env)
        else {
            i += 1;
            continue;
        };
        // CRITICAL SOUNDNESS: `lut["92"]` is `1` in JS whereas `"92" === 92` is `false`!
        // Only lower when `cand_x` is provably numeric (or a slice-elem local guarded by `typeof`).
        let Some(cand_kind) = env.classify_expr(&cand_x) else {
            i += 1;
            continue;
        };
        if has_range && cand_kind.is_maybe_slice_elem() {
            i += 1;
            continue;
        }
        let mut distinct: HashSet<u8> = bytes.iter().copied().collect();
        let mut j = i + 1;
        while j < terms.len() {
            if let Some((x2, b2, is_r)) = extract_byte_set_term(terms[j], expect_eq, env) {
                if x2 == cand_x && !(is_r && cand_kind.is_maybe_slice_elem()) {
                    has_range |= is_r;
                    for b in b2 {
                        bytes.push(b);
                        distinct.insert(b);
                    }
                    j += 1;
                    continue;
                }
            }
            break;
        }
        let clause_count = j - i;
        let meets_threshold = if has_range {
            clause_count >= 3 && distinct.len() >= MIN_LUT_DISTINCT_BYTES
        } else {
            distinct.len() >= MIN_LUT_DISTINCT_BYTES
        };
        if meets_threshold {
            if let Some(lut_test) =
                build_u8_lut_test_for_kind(cand_x, &bytes, !expect_eq, cand_kind)
            {
                folded_runs.push((i, j, lut_test));
            }
        }
        i = j;
    }
    if folded_runs.is_empty() {
        return None;
    }
    let mut out_terms: Vec<Expr> = Vec::with_capacity(terms.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in folded_runs {
        for &t in &terms[cursor..start] {
            out_terms.push(t.clone());
        }
        out_terms.push(replacement);
        cursor = end;
    }
    for &t in &terms[cursor..] {
        out_terms.push(t.clone());
    }
    let mut iter = out_terms.into_iter();
    let first = iter.next()?;
    Some(iter.fold(first, |acc, next| jsast::binary(op, acc, next)))
}

/// Attempts to lower a 2-arm (or 1-arm) dense ASCII `switch (disc)` with `>= 6` distinct byte
/// constants in `0..=255` on a proven-numeric `disc` into a `Uint8Array` LUT check.
fn try_lower_ascii_switch_to_lut(
    disc: &Expr,
    cases: &[jsast::SwitchCase],
    env: &NumEnv,
) -> Option<Stmt> {
    let disc_kind = env.classify_expr(disc)?;
    if cases.is_empty() {
        return None;
    }

    // Group consecutive empty-body non-default `SwitchCase`s into combined arms without cloning
    // bodies; bail out immediately once more than 2 arms appear (e.g. giant keyword switches).
    let mut arms: Vec<(bool, Vec<&Expr>, &[Stmt])> = Vec::with_capacity(2);
    let mut pending_tests: Vec<&Expr> = Vec::new();
    for (idx, c) in cases.iter().enumerate() {
        match c {
            jsast::SwitchCase::Default { body } => {
                if !pending_tests.is_empty() || arms.len() >= 2 {
                    // Non-default case falling straight into `default:` or > 2 arms — bail out.
                    return None;
                }
                arms.push((true, Vec::new(), body.as_slice()));
            }
            jsast::SwitchCase::Cases { body, .. } => {
                pending_tests.extend(c.tests());
                let is_last = idx + 1 == cases.len();
                if !body.is_empty() || is_last {
                    if arms.len() >= 2 {
                        return None;
                    }
                    arms.push((false, std::mem::take(&mut pending_tests), body.as_slice()));
                }
            }
        }
    }
    if !pending_tests.is_empty() {
        return None;
    }

    let mut arms_iter = arms.into_iter();
    let (match_tests, match_body, default_body) =
        match (arms_iter.next(), arms_iter.next(), arms_iter.next()) {
            (Some((false, tests, body)), None, None) => (tests, body, [].as_slice()),
            (Some((false, tests, body)), Some((true, _, def_body)), None) => {
                // Matching arm comes before `default:`: ensure it CANNOT fall through!
                let exits =
                    matches!(body.last(), Some(Stmt::Break(None))) || stmts_definitely_exit(body);
                if !exits {
                    return None;
                }
                (tests, body, def_body)
            }
            (Some((true, _, def_body)), Some((false, tests, body)), None) => {
                // `default:` comes before matching arm: ensure `default:` CANNOT fall through!
                let exits = matches!(def_body.last(), Some(Stmt::Break(None)))
                    || stmts_definitely_exit(def_body);
                if !exits {
                    return None;
                }
                (tests, body, def_body)
            }
            _ => return None,
        };

    // Every case label must be an exact byte in `0..=255`, with `>= 6` distinct bytes.
    let mut bytes: Vec<u8> = Vec::with_capacity(match_tests.len());
    let mut distinct: HashSet<u8> = HashSet::new();
    for t in match_tests {
        let b = exact_u8(t)?;
        bytes.push(b);
        distinct.insert(b);
    }
    if distinct.len() < MIN_LUT_DISTINCT_BYTES {
        return None;
    }

    // Strip a single trailing unlabeled `break;` from each arm and reject any interior unlabeled
    // `break;` (which targeted this `switch` and would otherwise target an enclosing loop/switch!).
    fn strip_trailing_break(s: &[Stmt]) -> &[Stmt] {
        if matches!(s.last(), Some(Stmt::Break(None))) {
            &s[..s.len() - 1]
        } else {
            s
        }
    }
    let match_body = strip_trailing_break(match_body);
    let default_body = strip_trailing_break(default_body);
    if has_unlabeled_switch_break(match_body) || has_unlabeled_switch_break(default_body) {
        return None;
    }

    // Cleanest lowering for boolean assignment: `case ...: dst = true; break; default: dst = false;`
    if let ([Stmt::ExprStmt(Expr::Assign(l1, r1))], [Stmt::ExprStmt(Expr::Assign(l2, r2))]) =
        (match_body, default_body)
    {
        if let (AssignTarget::Ident(d1), AssignTarget::Ident(d2)) = (l1, l2) {
            if d1 == d2 {
                match (r1.as_ref(), r2.as_ref()) {
                    (Expr::Bool(true), Expr::Bool(false)) => {
                        return Some(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d1.clone()),
                            build_u8_lut_test_for_kind(disc.clone(), &bytes, false, disc_kind)?,
                        ));
                    }
                    (Expr::Bool(false), Expr::Bool(true)) => {
                        return Some(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d1.clone()),
                            build_u8_lut_test_for_kind(disc.clone(), &bytes, true, disc_kind)?,
                        ));
                    }
                    _ => {}
                }
            }
        }
    }

    if match_body.is_empty() && default_body.is_empty() {
        return None;
    }
    if match_body.is_empty() {
        return Some(Stmt::If(
            build_u8_lut_test_for_kind(disc.clone(), &bytes, true, disc_kind)?,
            default_body.to_vec(),
            None,
        ));
    }
    if default_body.is_empty() {
        return Some(Stmt::If(
            build_u8_lut_test_for_kind(disc.clone(), &bytes, false, disc_kind)?,
            match_body.to_vec(),
            None,
        ));
    }
    Some(Stmt::If(
        build_u8_lut_test_for_kind(disc.clone(), &bytes, false, disc_kind)?,
        match_body.to_vec(),
        Some(default_body.to_vec()),
    ))
}

/// Wraps a sparse small-span byte `switch (ch)` inside a loop (`3..=12` distinct `u8` cases
/// fitting within a `<= 32`-value span `[min..=min+31]`, e.g., HTML escape `34, 38, 39, 60, 62`)
/// in a 32-bit bitmask fast-reject guard so the common `default:` path executes in 1 branch.
fn try_lower_sparse_switch_bitmask(
    disc: &Expr,
    cases: &[jsast::SwitchCase],
    env: &NumEnv,
) -> Option<Stmt> {
    if !matches!(disc, Expr::Ident(_)) || cases.is_empty() {
        return None;
    }
    let kind = env.classify_expr(disc)?;

    let mut distinct: HashSet<u8> = HashSet::new();
    let mut default_idx: Option<usize> = None;
    let mut non_default_cases: Vec<jsast::SwitchCase> = Vec::with_capacity(cases.len());

    for (idx, c) in cases.iter().enumerate() {
        match c {
            jsast::SwitchCase::Default { body } => {
                if default_idx.is_some() {
                    return None;
                }
                if idx > 0 {
                    let prev_body = cases[idx - 1].body();
                    let prev_exits = matches!(prev_body.last(), Some(Stmt::Break(None)))
                        || stmts_definitely_exit(prev_body);
                    if !prev_exits {
                        return None;
                    }
                }
                if idx + 1 < cases.len() {
                    let def_exits = matches!(body.last(), Some(Stmt::Break(None)))
                        || stmts_definitely_exit(body);
                    if !def_exits {
                        return None;
                    }
                }
                default_idx = Some(idx);
            }
            jsast::SwitchCase::Cases { first, rest, body } => {
                for t in c.tests() {
                    let b = exact_u8(t)?;
                    distinct.insert(b);
                }
                non_default_cases.push(jsast::SwitchCase::Cases {
                    first: first.clone(),
                    rest: rest.clone(),
                    body: body.clone(),
                });
            }
        }
    }

    if distinct.len() < MIN_SPARSE_SWITCH_CASES || distinct.len() > MAX_SPARSE_SWITCH_CASES {
        return None;
    }
    let min_b = *distinct.iter().min()?;
    let max_b = *distinct.iter().max()?;
    let span = max_b - min_b;
    if span > 31 || distinct.len() > usize::from(span) {
        return None;
    }

    let raw_default_body: &[Stmt] = match default_idx {
        Some(idx) => cases[idx].body(),
        None => &[],
    };
    let default_body = if matches!(raw_default_body.last(), Some(Stmt::Break(None))) {
        &raw_default_body[..raw_default_body.len() - 1]
    } else {
        raw_default_body
    };
    if has_unlabeled_switch_break(default_body) {
        return None;
    }

    let mut mask: u32 = 0;
    for &b in &distinct {
        mask |= 1u32 << u32::from(b - min_b);
    }

    let delta = if min_b == 0 {
        disc.clone()
    } else {
        jsast::binary(BinOp::Sub, disc.clone(), Expr::Num(f64::from(min_b)))
    };
    let mask_bit = jsast::binary(
        BinOp::BitAnd,
        jsast::binary(BinOp::UShr, Expr::Num(f64::from(mask)), delta.clone()),
        Expr::Num(1.0),
    );
    let u32_range_miss = jsast::binary(
        BinOp::Gt,
        jsast::binary(BinOp::UShr, delta, Expr::Num(0.0)),
        Expr::Num(f64::from(span)),
    );
    let bit_miss = jsast::unary(UnOp::Not, mask_bit.clone());
    let inner_switch = vec![Stmt::Switch(disc.clone(), non_default_cases)];

    if default_body.is_empty() {
        let hit_cond = if kind.is_exact_int32_or_u32() {
            let range_hit = jsast::binary(
                BinOp::Le,
                jsast::binary(
                    BinOp::UShr,
                    if min_b == 0 {
                        disc.clone()
                    } else {
                        jsast::binary(BinOp::Sub, disc.clone(), Expr::Num(f64::from(min_b)))
                    },
                    Expr::Num(0.0),
                ),
                Expr::Num(f64::from(span)),
            );
            jsast::binary(BinOp::And, range_hit, mask_bit)
        } else if kind.is_maybe_slice_elem() {
            let is_num = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, disc.clone()),
                Expr::Str("number".to_owned()),
            );
            let le_max = jsast::binary(BinOp::Le, disc.clone(), Expr::Num(f64::from(max_b)));
            let ge_min = jsast::binary(BinOp::Ge, disc.clone(), Expr::Num(f64::from(min_b)));
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    is_num,
                    jsast::binary(BinOp::And, le_max, ge_min),
                ),
                mask_bit,
            )
        } else {
            let le_max = jsast::binary(BinOp::Le, disc.clone(), Expr::Num(f64::from(max_b)));
            let ge_min = jsast::binary(BinOp::Ge, disc.clone(), Expr::Num(f64::from(min_b)));
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, le_max, ge_min),
                mask_bit,
            )
        };
        return Some(Stmt::If(hit_cond, inner_switch, None));
    }

    let miss_cond = if kind.is_exact_int32_or_u32() {
        jsast::binary(BinOp::Or, u32_range_miss, bit_miss)
    } else if kind.is_int_or_nan_or_undef() {
        let le_max = jsast::binary(BinOp::Le, disc.clone(), Expr::Num(f64::from(max_b)));
        let ge_min = jsast::binary(BinOp::Ge, disc.clone(), Expr::Num(f64::from(min_b)));
        jsast::unary(
            UnOp::Not,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, le_max, ge_min),
                mask_bit,
            ),
        )
    } else if kind.is_maybe_slice_elem() {
        let not_num = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, disc.clone()),
            Expr::Str("number".to_owned()),
        );
        let not_i32 = jsast::binary(
            BinOp::StrictNe,
            jsast::binary(BinOp::BitOr, disc.clone(), Expr::Num(0.0)),
            disc.clone(),
        );
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::Or, not_num, not_i32),
                u32_range_miss,
            ),
            bit_miss,
        )
    } else {
        let not_i32 = jsast::binary(
            BinOp::StrictNe,
            jsast::binary(BinOp::BitOr, disc.clone(), Expr::Num(0.0)),
            disc.clone(),
        );
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Or, not_i32, u32_range_miss),
            bit_miss,
        )
    };
    Some(Stmt::If(
        miss_cond,
        default_body.to_vec(),
        Some(inner_switch),
    ))
}

/// Extracts the candidate pure byte operand from the first comparison of a labeled ASCII ladder.
fn extract_first_ladder_operand(expr: &Expr) -> Option<Expr> {
    match expr {
        Expr::Unary(UnOp::Not, inner) => extract_first_ladder_operand(inner),
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => extract_first_ladder_operand(l),
        Expr::Binary(
            BinOp::StrictEq | BinOp::StrictNe | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            l,
            r,
        ) => {
            if let Some((x, _)) = extract_u32_sub_lo(l) {
                return Some(x);
            }
            if let Some((x, _)) = extract_u32_sub_lo(r) {
                return Some(x);
            }
            if exact_u8(r).is_some() && is_pure_range_operand(l) {
                return Some((**l).clone());
            }
            if exact_u8(l).is_some() && is_pure_range_operand(r) {
                return Some((**r).clone());
            }
            None
        }
        _ => None,
    }
}

/// Evaluates a pure byte-comparison condition on `cand_x` at integer point `Some(v)` (`-1`,
/// `0..=255`, or `256`) or at `None` (representing `NaN` / `undefined`), returning `None` if any
/// subexpression is outside the exact byte-comparison grammar.
fn eval_ladder_cond(
    expr: &Expr,
    cand_x: &Expr,
    v: Option<i64>,
    budget: &mut usize,
) -> Option<bool> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    match expr {
        Expr::Unary(UnOp::Not, inner) => Some(!eval_ladder_cond(inner, cand_x, v, budget)?),
        Expr::Binary(BinOp::And, l, r) => {
            let lb = eval_ladder_cond(l, cand_x, v, budget)?;
            let rb = eval_ladder_cond(r, cand_x, v, budget)?;
            Some(lb && rb)
        }
        Expr::Binary(BinOp::Or, l, r) => {
            let lb = eval_ladder_cond(l, cand_x, v, budget)?;
            let rb = eval_ladder_cond(r, cand_x, v, budget)?;
            Some(lb || rb)
        }
        Expr::Binary(op, l, r) => {
            // Shifted unsigned range `(cand_x - lo >>> 0) <op> w` with `lo + max_match <= 255`.
            if let Some((x, lo)) = extract_u32_sub_lo(l) {
                if x == *cand_x {
                    let w = exact_u8(r)?;
                    let max_w = match op {
                        BinOp::Le | BinOp::Gt => w,
                        BinOp::Lt | BinOp::Ge if w >= 1 => w - 1,
                        _ => return None,
                    };
                    lo.checked_add(max_w)?;
                    let shifted = match v {
                        Some(iv) => (iv as i32).wrapping_sub(i32::from(lo)) as u32,
                        // In JS, `(NaN - lo) >>> 0 === 0` and `(undefined - lo) >>> 0 === 0`.
                        None => 0u32,
                    };
                    let wu = u32::from(w);
                    return Some(match op {
                        BinOp::Le => shifted <= wu,
                        BinOp::Lt => shifted < wu,
                        BinOp::Gt => shifted > wu,
                        BinOp::Ge => shifted >= wu,
                        _ => return None,
                    });
                }
            }
            if let Some((x, lo)) = extract_u32_sub_lo(r) {
                if x == *cand_x {
                    let w = exact_u8(l)?;
                    let max_w = match op {
                        BinOp::Ge | BinOp::Lt => w,
                        BinOp::Gt | BinOp::Le if w >= 1 => w - 1,
                        _ => return None,
                    };
                    lo.checked_add(max_w)?;
                    let shifted = match v {
                        Some(iv) => (iv as i32).wrapping_sub(i32::from(lo)) as u32,
                        None => 0u32,
                    };
                    let wu = u32::from(w);
                    return Some(match op {
                        BinOp::Ge => wu >= shifted,
                        BinOp::Gt => wu > shifted,
                        BinOp::Lt => wu < shifted,
                        BinOp::Le => wu <= shifted,
                        _ => return None,
                    });
                }
            }
            // Direct `cand_x <op> c` or `c <op> cand_x` where `c` is in `0..=255`.
            if l.as_ref() == cand_x {
                let c = i64::from(exact_u8(r)?);
                return Some(match (op, v) {
                    (BinOp::StrictEq, Some(iv)) => iv == c,
                    (BinOp::StrictNe, Some(iv)) => iv != c,
                    (BinOp::Lt, Some(iv)) => iv < c,
                    (BinOp::Le, Some(iv)) => iv <= c,
                    (BinOp::Gt, Some(iv)) => iv > c,
                    (BinOp::Ge, Some(iv)) => iv >= c,
                    (BinOp::StrictNe, None) => true,
                    (BinOp::StrictEq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, None) => {
                        false
                    }
                    _ => return None,
                });
            }
            if r.as_ref() == cand_x {
                let c = i64::from(exact_u8(l)?);
                return Some(match (op, v) {
                    (BinOp::StrictEq, Some(iv)) => c == iv,
                    (BinOp::StrictNe, Some(iv)) => c != iv,
                    (BinOp::Lt, Some(iv)) => c < iv,
                    (BinOp::Le, Some(iv)) => c <= iv,
                    (BinOp::Gt, Some(iv)) => c > iv,
                    (BinOp::Ge, Some(iv)) => c >= iv,
                    (BinOp::StrictNe, None) => true,
                    (BinOp::StrictEq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, None) => {
                        false
                    }
                    _ => return None,
                });
            }
            None
        }
        _ => None,
    }
}

fn validate_ladder_stmts(
    stmts: &[Stmt],
    cand_x: &Expr,
    in_switch: bool,
    budget: &mut usize,
) -> bool {
    for (idx, stmt) in stmts.iter().enumerate() {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match stmt {
            Stmt::Break(Some(_)) => {}
            Stmt::Break(None) if in_switch && idx + 1 == stmts.len() => {}
            Stmt::Block(b) => {
                if !validate_ladder_stmts(b, cand_x, in_switch && idx + 1 == stmts.len(), budget) {
                    return false;
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                if eval_ladder_cond(cond, cand_x, Some(0), budget).is_none() {
                    return false;
                }
                if !validate_ladder_stmts(then_b, cand_x, in_switch, budget) {
                    return false;
                }
                if let Some(eb) = else_b {
                    if !validate_ladder_stmts(eb, cand_x, in_switch, budget) {
                        return false;
                    }
                }
            }
            Stmt::Switch(disc, cases) if disc == cand_x && !cases.is_empty() => {
                for c in cases {
                    for t in c.tests() {
                        if exact_u8(t).is_none() {
                            return false;
                        }
                    }
                    if !validate_ladder_stmts(c.body(), cand_x, true, budget) {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LadderOutcome<'a> {
    Fallthrough,
    SwitchBreak,
    Hit,
    Miss(&'a str),
}

fn eval_ladder_stmts<'a>(
    stmts: &'a [Stmt],
    cand_x: &Expr,
    hit_labels: &HashSet<&str>,
    v: Option<i64>,
) -> Option<LadderOutcome<'a>> {
    for stmt in stmts {
        match stmt {
            Stmt::Break(Some(lbl)) => {
                return Some(if hit_labels.contains(lbl.as_str()) {
                    LadderOutcome::Hit
                } else {
                    LadderOutcome::Miss(lbl.as_str())
                });
            }
            Stmt::Break(None) => return Some(LadderOutcome::SwitchBreak),
            Stmt::Block(b) => {
                let out = eval_ladder_stmts(b, cand_x, hit_labels, v)?;
                if out != LadderOutcome::Fallthrough {
                    return Some(out);
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                let mut budget = 64usize;
                let taken = eval_ladder_cond(cond, cand_x, v, &mut budget)?;
                let branch = if taken {
                    Some(then_b.as_slice())
                } else {
                    else_b.as_deref()
                };
                if let Some(b) = branch {
                    let out = eval_ladder_stmts(b, cand_x, hit_labels, v)?;
                    if out != LadderOutcome::Fallthrough {
                        return Some(out);
                    }
                }
            }
            Stmt::Switch(disc, cases) if disc == cand_x => {
                let mut match_idx: Option<usize> = None;
                let mut default_idx: Option<usize> = None;
                for (ci, c) in cases.iter().enumerate() {
                    match c {
                        jsast::SwitchCase::Default { .. } => {
                            if default_idx.is_none() {
                                default_idx = Some(ci);
                            }
                        }
                        jsast::SwitchCase::Cases { .. } => {
                            if let Some(iv) = v {
                                for t in c.tests() {
                                    if i64::from(exact_u8(t)?) == iv {
                                        match_idx = Some(ci);
                                        break;
                                    }
                                }
                                if match_idx.is_some() {
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(start) = match_idx.or(default_idx) {
                    for c in &cases[start..] {
                        match eval_ladder_stmts(c.body(), cand_x, hit_labels, v)? {
                            LadderOutcome::Fallthrough => {}
                            LadderOutcome::SwitchBreak => break,
                            out @ (LadderOutcome::Hit | LadderOutcome::Miss(_)) => {
                                return Some(out);
                            }
                        }
                    }
                }
            }
            _ => return None,
        }
    }
    Some(LadderOutcome::Fallthrough)
}

fn count_byte_intervals(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let mut intervals = 1usize;
    for w in bytes.windows(2) {
        if w[1] > w[0] + 1 {
            intervals += 1;
        }
    }
    intervals
}

fn is_pure_switch_test_lit(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Ident(_)
    ) || matches!(
        expr,
        Expr::Unary(UnOp::Neg, inner)
            if matches!(inner.as_ref(), Expr::Num(_) | Expr::BigInt(_))
    )
}

struct AsciiLutLowerer {
    tail_label_alias: HashMap<String, String>,
    label_stack: Vec<(String, Option<String>)>,
    written_log: Vec<String>,
    write_track_depth: usize,
    loop_depth: usize,
}

impl AsciiLutLowerer {
    fn new() -> Self {
        Self {
            tail_label_alias: HashMap::new(),
            label_stack: Vec::new(),
            written_log: Vec::new(),
            write_track_depth: 0,
            loop_depth: 0,
        }
    }

    fn enter_write_tracking(&mut self) -> usize {
        self.write_track_depth += 1;
        self.written_log.len()
    }

    fn leave_write_tracking(&mut self) {
        debug_assert!(self.write_track_depth > 0);
        self.write_track_depth -= 1;
    }

    fn record_write(&mut self, name: &str) {
        if self.write_track_depth > 0 && self.written_log.last().map(String::as_str) != Some(name) {
            self.written_log.push(name.to_owned());
        }
    }

    fn record_written_in_expr(&mut self, expr: &Expr) {
        if self.write_track_depth == 0 {
            return;
        }
        visit_local_writes_expr_with(expr, WriteScanMode::ALL, |name, _kind, ctx| {
            if ctx.scope.targets_outer() {
                self.record_write(name);
            }
        });
    }

    fn record_written_in_stmt(&mut self, stmt: &Stmt) {
        if self.write_track_depth == 0 {
            return;
        }
        visit_local_writes_stmts_with(
            std::slice::from_ref(stmt),
            WriteScanMode::ALL,
            |name, _kind, ctx| {
                if ctx.scope.targets_outer() {
                    self.record_write(name);
                }
            },
        );
    }

    fn maybe_compact_written_log(&mut self, mark: usize) {
        if self.write_track_depth == 0 {
            self.written_log.truncate(mark);
        } else if self.written_log.len().saturating_sub(mark) > 32 {
            let tail = &mut self.written_log[mark..];
            tail.sort_unstable();
            let mut write = 0usize;
            for read in 0..tail.len() {
                if write == 0 || tail[read] != tail[write - 1] {
                    if write != read {
                        tail.swap(write, read);
                    }
                    write += 1;
                }
            }
            self.written_log.truncate(mark + write);
        }
    }

    fn invalidate_written_since(&mut self, mark: usize, env: &mut NumEnv) {
        for w in &self.written_log[mark..] {
            if env.vars.is_empty() {
                break;
            }
            env.invalidate(w);
        }
        self.maybe_compact_written_log(mark);
    }

    fn canonical_label<'a>(&'a self, label: &'a str) -> &'a str {
        self.tail_label_alias
            .get(label)
            .map_or(label, String::as_str)
    }

    /// Lowers a pure labeled-block ASCII byte-membership ladder (e.g. ASCII word-character checks:
    /// `g: { b: { if (b !== 95) { if (48 <= b) { if (b <= 57) break b } ... } } }`) into a single
    /// 128/256-byte `Uint8Array` LUT check when `b` is a proven exact 32-bit integer and the hit
    /// set has `>= 3` disjoint byte intervals and `>= 6` distinct bytes.
    fn try_lower_labeled_ascii_ladder(&self, stmt: &Stmt, env: &NumEnv) -> Option<Stmt> {
        if !matches!(stmt, Stmt::Labeled(..)) {
            return None;
        }
        let mut cur = stmt;
        loop {
            match cur {
                Stmt::Labeled(_, inner) => cur = inner.as_ref(),
                Stmt::Block(b) if b.len() == 1 && matches!(b[0], Stmt::Labeled(..)) => {
                    cur = &b[0];
                }
                _ => break,
            }
        }
        let inner_stmts: &[Stmt] = match cur {
            Stmt::Block(b) => b.as_slice(),
            other => std::slice::from_ref(other),
        };
        let cand_x = match inner_stmts.first()? {
            Stmt::If(c, _, _) => extract_first_ladder_operand(c)?,
            Stmt::Switch(disc, cases)
                if is_pure_range_operand(disc)
                    && cases
                        .iter()
                        .any(|c| c.tests().any(|t| exact_u8(t).is_some())) =>
            {
                disc.clone()
            }
            _ => return None,
        };
        let cand_kind = env.classify_expr(&cand_x)?;
        if !cand_kind.is_int_or_nan_or_undef() {
            return None;
        }
        let mut budget = 64usize;
        if !validate_ladder_stmts(inner_stmts, &cand_x, false, &mut budget) {
            return None;
        }

        let mut hit_labels: HashSet<&str> = HashSet::new();
        let mut lbl_cur = stmt;
        loop {
            match lbl_cur {
                Stmt::Labeled(lbl, inner) => {
                    hit_labels.insert(lbl.as_str());
                    lbl_cur = inner.as_ref();
                }
                Stmt::Block(b) if b.len() == 1 && matches!(b[0], Stmt::Labeled(..)) => {
                    lbl_cur = &b[0];
                }
                _ => break,
            }
        }

        // Exact symbolic evaluation over `{-1} ∪ (0..=255) ∪ {256}` (plus `None` for NaN/undef).
        let eval_point =
            |v: Option<i64>| match eval_ladder_stmts(inner_stmts, &cand_x, &hit_labels, v)? {
                LadderOutcome::Fallthrough | LadderOutcome::SwitchBreak | LadderOutcome::Hit => {
                    Some(None)
                }
                LadderOutcome::Miss(lbl) => Some(Some(self.canonical_label(lbl))),
            };
        let neg_miss = eval_point(Some(-1))??;
        let hi_miss = eval_point(Some(256))??;
        let mut hit_bytes: Vec<u8> = Vec::new();
        let mut miss_points: Vec<(i64, &str)> = vec![(-1, neg_miss)];
        for b in 0u8..=255u8 {
            match eval_point(Some(i64::from(b)))? {
                None => hit_bytes.push(b),
                Some(lbl) => miss_points.push((i64::from(b), lbl)),
            }
        }
        miss_points.push((256, hi_miss));

        if hit_bytes.len() < MIN_LUT_DISTINCT_BYTES || count_byte_intervals(&hit_bytes) < 3 {
            return None;
        }

        let miss_test = build_u8_lut_test_for_kind(cand_x.clone(), &hit_bytes, true, cand_kind)?;
        if miss_points.iter().all(|&(_, l)| l == neg_miss) {
            if !cand_kind.is_exact_int32_or_u32() {
                let nan_miss = eval_point(None)??;
                if nan_miss != neg_miss {
                    return None;
                }
            }
            return Some(Stmt::If(
                miss_test,
                vec![Stmt::Break(Some(neg_miss.to_owned()))],
                None,
            ));
        }

        // Two-way split `x < split ? neg_miss : hi_miss` requires exact i32/u32 (no NaN/undef).
        if !cand_kind.is_exact_int32_or_u32() || neg_miss == hi_miss {
            return None;
        }
        let first_hi_idx = miss_points.iter().position(|&(_, l)| l != neg_miss)?;
        if miss_points[first_hi_idx..]
            .iter()
            .any(|&(_, l)| l != hi_miss)
        {
            return None;
        }
        let split_val = miss_points[first_hi_idx].0;
        if !(0..=256).contains(&split_val) {
            return None;
        }
        Some(Stmt::If(
            miss_test,
            vec![Stmt::If(
                jsast::binary(BinOp::Lt, cand_x, Expr::Num(split_val as f64)),
                vec![Stmt::Break(Some(neg_miss.to_owned()))],
                Some(vec![Stmt::Break(Some(hi_miss.to_owned()))]),
            )],
            None,
        ))
    }
    fn enter_labeled(&mut self, label: &str, tail_alias: Option<&str>) {
        let prev = self.tail_label_alias.remove(label);
        self.label_stack.push((label.to_owned(), prev));
        if let Some(outer) = tail_alias {
            let canon = self.canonical_label(outer).to_owned();
            self.tail_label_alias.insert(label.to_owned(), canon);
        }
    }

    fn leave_labeled(&mut self) {
        if let Some((lbl, prev)) = self.label_stack.pop() {
            if let Some(old) = prev {
                self.tail_label_alias.insert(lbl, old);
            } else {
                self.tail_label_alias.remove(&lbl);
            }
        }
    }

    fn walk_assign_target(&mut self, target: &mut AssignTarget, env: &mut NumEnv) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: o, .. } => self.walk_expr(o, env),
            AssignTarget::Index(o, i) => {
                self.walk_expr(o, env);
                self.walk_expr(i, env);
            }
        }
    }

    fn walk_expr(&mut self, expr: &mut Expr, env: &mut NumEnv) {
        match expr {
            Expr::Assign(lhs, rhs) => {
                self.walk_expr(rhs, env);
                if let AssignTarget::Ident(id) = lhs {
                    self.record_write(id);
                    env.update_assign(id, rhs);
                } else {
                    self.walk_assign_target(lhs, env);
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                self.walk_assign_target(lhs, env);
                self.walk_expr(rhs, env);
                if let AssignTarget::Ident(id) = lhs {
                    self.record_write(id);
                    env.invalidate(id);
                }
            }
            Expr::Binary(op @ (BinOp::And | BinOp::Or), _, _) => {
                let op = *op;
                if let Some(folded) = try_fold_byte_lut_chain(expr, op, env) {
                    *expr = folded;
                    if self.write_track_depth > 0 {
                        self.record_written_in_expr(expr);
                    }
                    return;
                }
                self.walk_logical_chain_operands(expr, op, env);
            }
            Expr::Cond(c, t, e) => {
                self.walk_expr(c, env);
                let wmark = self.enter_write_tracking();
                let mark_t = env.checkpoint();
                env.apply_cond_facts(c, true);
                self.walk_expr(t, env);
                env.rollback(mark_t);
                let mark_e = env.checkpoint();
                env.apply_cond_facts(c, false);
                self.walk_expr(e, env);
                env.rollback(mark_e);
                self.leave_write_tracking();
                self.invalidate_written_since(wmark, env);
            }
            Expr::Member(o, _) | Expr::Unary(_, o) => self.walk_expr(o, env),
            Expr::Index(o, i) | Expr::Binary(_, o, i) => {
                self.walk_expr(o, env);
                self.walk_expr(i, env);
            }
            Expr::Call(c, args) | Expr::New(c, args) => {
                self.walk_expr(c, env);
                for a in args {
                    self.walk_expr(a.expr_mut(), env);
                }
            }
            Expr::Array(items) => {
                for x in items {
                    self.walk_expr(x.expr_mut(), env);
                }
            }
            Expr::Seq(items) => {
                for x in items {
                    self.walk_expr(x, env);
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.walk_expr(v, env);
                }
            }
            Expr::Arrow(_, _) => {
                if self.write_track_depth > 0 {
                    self.record_written_in_expr(expr);
                }
                let saved_depth = self.write_track_depth;
                let saved_len = self.written_log.len();
                let saved_loop = self.loop_depth;
                self.write_track_depth = 0;
                self.loop_depth = 0;
                let mut inner = NumEnv::default();
                if let Expr::Arrow(_, body) = expr {
                    match body {
                        ArrowBody::Expr(b) => self.walk_expr(b, &mut inner),
                        ArrowBody::Block(s) => self.walk_stmts(s, &mut inner, None),
                    }
                }
                self.written_log.truncate(saved_len);
                self.write_track_depth = saved_depth;
                self.loop_depth = saved_loop;
            }
            _ => {}
        }
    }

    /// Walks the operands of a maximal `op` (`&&`/`||`) chain iteratively along its left spine
    /// so long chains (e.g. giant enum discriminant `tag_chain` disjunctions) run in O(N) instead
    /// of re-scanning prefixes quadratically with `try_fold_byte_lut_chain` and `apply_cond_facts`.
    fn walk_logical_chain_operands(&mut self, expr: &mut Expr, op: BinOp, env: &mut NumEnv) {
        let mut rights_rev: Vec<&mut Expr> = Vec::new();
        let mut cur = expr;
        while matches!(cur, Expr::Binary(eop, _, _) if *eop == op) {
            let Expr::Binary(_, l, r) = cur else {
                unreachable!("matched Binary(op, _, _)");
            };
            rights_rev.push(r.as_mut());
            cur = l.as_mut();
        }
        self.walk_expr(cur, env);
        let is_and = op == BinOp::And;
        let outer_wmark = self.enter_write_tracking();
        let outer_mark = env.checkpoint();
        let mut prev: &Expr = cur;
        let total = rights_rev.len();
        for (idx, right) in rights_rev.into_iter().rev().enumerate() {
            let pre_facts_undo = env.undo.len();
            env.apply_cond_facts(prev, is_and);
            let facts_changed = env.undo.len() > pre_facts_undo;
            let is_last = idx + 1 == total;
            let inner_wmark = (!is_last).then(|| self.enter_write_tracking());
            let inner_mark = (!is_last).then(|| env.checkpoint());
            if matches!(right, Expr::Binary(eop, _, _) if *eop == op) && !facts_changed {
                self.walk_logical_chain_operands(right, op, env);
            } else {
                self.walk_expr(right, env);
            }
            if let (Some(im), Some(iw)) = (inner_mark, inner_wmark) {
                env.rollback(im);
                self.leave_write_tracking();
                self.invalidate_written_since(iw, env);
            }
            prev = right;
        }
        env.rollback(outer_mark);
        self.leave_write_tracking();
        self.invalidate_written_since(outer_wmark, env);
    }

    fn walk_if_stmt(
        &mut self,
        cond: &mut Expr,
        then_b: &mut [Stmt],
        else_b: Option<&mut [Stmt]>,
        env: &mut NumEnv,
        stmt_tail_lbl: Option<&str>,
    ) {
        self.walk_expr(cond, env);
        let mark1 = env.checkpoint();
        env.apply_cond_facts(cond, true);
        self.walk_stmts(then_b, env, stmt_tail_lbl);
        let then_exits = stmts_definitely_exit(then_b);

        if let Some(eb) = else_b {
            if then_exits {
                env.rollback(mark1);
                let mark2 = env.checkpoint();
                env.apply_cond_facts(cond, false);
                self.walk_stmts(eb, env, stmt_tail_lbl);
                if stmts_definitely_exit(eb) {
                    env.rollback(mark2);
                } else {
                    env.commit_checkpoint(mark2);
                }
            } else {
                let then_final = env.rollback_capturing_final(mark1);
                let mark2 = env.checkpoint();
                env.apply_cond_facts(cond, false);
                self.walk_stmts(eb, env, stmt_tail_lbl);
                if stmts_definitely_exit(eb) {
                    env.rollback(mark2);
                    env.apply_delta(then_final);
                } else {
                    let else_orig = env.collect_orig_and_commit(mark2);
                    env.join_branch_deltas(&then_final, else_orig);
                }
            }
        } else if then_exits {
            env.rollback(mark1);
            env.apply_cond_facts(cond, false);
        } else {
            let then_final = env.rollback_capturing_final(mark1);
            let mark2 = env.checkpoint();
            env.apply_cond_facts(cond, false);
            let fall_orig = env.collect_orig_and_commit(mark2);
            env.join_branch_deltas(&then_final, fall_orig);
        }
    }

    fn walk_switch_stmt(
        &mut self,
        disc: &mut Expr,
        cases: &mut [jsast::SwitchCase],
        env: &mut NumEnv,
    ) -> Option<Stmt> {
        self.walk_expr(disc, env);
        let switch_wmark = self.written_log.len();
        let mut body_written: HashSet<String> = HashSet::new();
        for c in cases.iter_mut() {
            for t in c.tests_mut() {
                if !is_pure_switch_test_lit(t) {
                    let mark = env.checkpoint();
                    self.walk_expr(t, env);
                    env.rollback(mark);
                }
            }
            let body_wmark = self.enter_write_tracking();
            let mark = env.checkpoint();
            self.walk_stmts(c.body_mut(), env, None);
            env.rollback(mark);
            self.leave_write_tracking();
            if body_written.len() < env.vars.len() {
                for w in &self.written_log[body_wmark..] {
                    if env.vars.contains_key(w) && !body_written.contains(w) {
                        body_written.insert(w.clone());
                        if body_written.len() == env.vars.len() {
                            break;
                        }
                    }
                }
            }
            self.maybe_compact_written_log(body_wmark);
        }
        self.maybe_compact_written_log(switch_wmark);
        let rewritten = try_lower_ascii_switch_to_lut(disc, cases, env).or_else(|| {
            (self.loop_depth > 0)
                .then(|| try_lower_sparse_switch_bitmask(disc, cases, env))
                .flatten()
        });
        for w in &body_written {
            env.invalidate(w);
        }
        rewritten
    }

    fn walk_stmts(
        &mut self,
        stmts: &mut [Stmt],
        env: &mut NumEnv,
        enclosing_tail_label: Option<&str>,
    ) {
        let mut i = 0usize;
        while i < stmts.len() {
            if let Some(rewritten) = self.try_lower_labeled_ascii_ladder(&stmts[i], env) {
                stmts[i] = rewritten;
                i += 1;
                continue;
            }
            let stmt_tail_lbl = (i + 1 == stmts.len())
                .then_some(enclosing_tail_label)
                .flatten();
            match &mut stmts[i] {
                Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
                    self.walk_expr(e, env);
                }
                Stmt::Let(n, init) => {
                    self.record_write(n);
                    if let Some(e) = init {
                        self.walk_expr(e, env);
                        env.update_assign(n, e);
                    } else {
                        env.invalidate(n);
                    }
                }
                Stmt::Const(n, e) => {
                    self.record_write(n);
                    self.walk_expr(e, env);
                    env.update_assign(n, e);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        self.record_write(n);
                        if let Some(e) = init {
                            self.walk_expr(e, env);
                            env.update_assign(n, e);
                        } else {
                            env.invalidate(n);
                        }
                    }
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.walk_if_stmt(cond, then_b, else_b.as_deref_mut(), env, stmt_tail_lbl);
                }
                Stmt::Switch(disc, cases) => {
                    if let Some(rewritten) = self.walk_switch_stmt(disc, cases, env) {
                        stmts[i] = rewritten;
                    }
                }
                Stmt::Block(b) => self.walk_stmts(b, env, stmt_tail_lbl),
                Stmt::Labeled(lbl, inner) => {
                    let inner_tail =
                        (!matches!(inner.as_ref(), Stmt::LoopForever(..) | Stmt::While(..)))
                            .then_some(lbl.as_str());
                    let wmark = self.enter_write_tracking();
                    let mark = env.checkpoint();
                    self.enter_labeled(lbl, stmt_tail_lbl);
                    self.walk_stmts(std::slice::from_mut(inner.as_mut()), env, inner_tail);
                    self.leave_labeled();
                    env.rollback(mark);
                    self.leave_write_tracking();
                    self.invalidate_written_since(wmark, env);
                }
                Stmt::LoopForever(b) => {
                    env.invalidate_written_loop_stmts(b);
                    let mark = env.checkpoint();
                    self.loop_depth += 1;
                    self.walk_stmts(b, env, None);
                    self.loop_depth -= 1;
                    env.rollback(mark);
                }
                Stmt::While(cond, b) => {
                    env.invalidate_written_expr(cond);
                    env.invalidate_written_loop_stmts(b);
                    let mark = env.checkpoint();
                    self.walk_expr(cond, env);
                    env.apply_cond_facts(cond, true);
                    self.loop_depth += 1;
                    self.walk_stmts(b, env, None);
                    self.loop_depth -= 1;
                    env.rollback(mark);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    let wmark = self.enter_write_tracking();
                    let mark = env.checkpoint();
                    self.walk_stmts(body, env, None);
                    env.rollback(mark);
                    self.leave_write_tracking();
                    self.invalidate_written_since(wmark, env);
                    self.record_write(binding);
                    env.invalidate(binding);
                    env.invalidate_written_stmts(handler);
                    let hmark = env.checkpoint();
                    self.walk_stmts(handler, env, None);
                    env.rollback(hmark);
                }
                stmt @ Stmt::FunctionDecl { .. } => {
                    if self.write_track_depth > 0 {
                        self.record_written_in_stmt(stmt);
                    }
                    let saved_depth = self.write_track_depth;
                    let saved_len = self.written_log.len();
                    let saved_loop = self.loop_depth;
                    self.write_track_depth = 0;
                    self.loop_depth = 0;
                    let mut inner = NumEnv::default();
                    if let Stmt::FunctionDecl { body, .. } = stmt {
                        self.walk_stmts(body, &mut inner, None);
                    }
                    self.written_log.truncate(saved_len);
                    self.write_track_depth = saved_depth;
                    self.loop_depth = saved_loop;
                }
                _ => {}
            }
            i += 1;
        }
    }
}

fn is_u32_sub_lo(expr: &Expr) -> bool {
    let Expr::Binary(BinOp::UShr, l, r) = expr else {
        return false;
    };
    if exact_u32(r) != Some(0) {
        return false;
    }
    let Expr::Binary(BinOp::Sub, x, lo_e) = l.as_ref() else {
        return false;
    };
    exact_u8(lo_e).is_some() && is_pure_range_operand(x)
}

fn has_first_ladder_operand(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::Unary(UnOp::Not, inner) => expr = inner,
            Expr::Binary(BinOp::And | BinOp::Or, l, _) => expr = l,
            Expr::Binary(
                BinOp::StrictEq | BinOp::StrictNe | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
                l,
                r,
            ) => {
                return is_u32_sub_lo(l)
                    || is_u32_sub_lo(r)
                    || (exact_u8(r).is_some() && is_pure_range_operand(l))
                    || (exact_u8(l).is_some() && is_pure_range_operand(r));
            }
            _ => return false,
        }
    }
}

fn has_byte_bound_shape(expr: &Expr, want_in: bool) -> bool {
    let Expr::Binary(cop, cl, cr) = expr else {
        return false;
    };
    let check = |c: u8, operand: &Expr, flipped: bool| {
        if !is_pure_range_operand(operand) {
            return false;
        }
        let op = if flipped {
            match *cop {
                BinOp::Ge => BinOp::Le,
                BinOp::Gt => BinOp::Lt,
                BinOp::Le => BinOp::Ge,
                BinOp::Lt => BinOp::Gt,
                _ => return false,
            }
        } else {
            *cop
        };
        match (op, want_in) {
            (BinOp::Ge | BinOp::Le, true) | (BinOp::Lt | BinOp::Gt, false) => true,
            (BinOp::Gt, true) | (BinOp::Le, false) => c < 255,
            (BinOp::Lt, true) | (BinOp::Ge, false) => c > 0,
            _ => false,
        }
    };
    exact_u8(cr).is_some_and(|c| check(c, cl, false))
        || exact_u8(cl).is_some_and(|c| check(c, cr, true))
}

/// Zero-allocation syntactic superset of [`extract_byte_set_term`].
fn has_byte_set_term_shape(mut expr: &Expr, mut expect_in: bool) -> bool {
    loop {
        match expr {
            Expr::Unary(UnOp::Not, inner) => {
                expr = inner;
                expect_in = !expect_in;
            }
            Expr::Binary(op, l, r) => {
                let is_eq = if expect_in {
                    *op == BinOp::StrictEq
                } else {
                    *op == BinOp::StrictNe
                };
                if is_eq {
                    return (exact_u8(r).is_some() && is_pure_range_operand(l))
                        || (exact_u8(l).is_some() && is_pure_range_operand(r));
                }
                if ((is_u32_sub_lo(l) && exact_u8(r).is_some())
                    || (is_u32_sub_lo(r) && exact_u8(l).is_some()))
                    && matches!(op, BinOp::Le | BinOp::Lt | BinOp::Gt | BinOp::Ge)
                {
                    return true;
                }
                if (*op == BinOp::And && expect_in) || (*op == BinOp::Or && !expect_in) {
                    return has_byte_bound_shape(l, expect_in)
                        && has_byte_bound_shape(r, expect_in);
                }
                return false;
            }
            _ => return false,
        }
    }
}

fn labeled_has_ascii_ladder_head(mut cur: &Stmt) -> bool {
    loop {
        match cur {
            Stmt::Labeled(_, inner) => cur = inner.as_ref(),
            Stmt::Block(b) if b.len() == 1 && matches!(b[0], Stmt::Labeled(..)) => {
                cur = &b[0];
            }
            _ => break,
        }
    }
    let first = match cur {
        Stmt::Block(b) => b.first(),
        other => Some(other),
    };
    matches!(
        first,
        Some(Stmt::If(c, _, _)) if has_first_ladder_operand(c)
    ) || matches!(
        first,
        Some(Stmt::Switch(disc, cases))
            if is_pure_range_operand(disc)
                && cases
                    .iter()
                    .any(|c| c.tests().any(|t| exact_u8(t).is_some()))
    )
}

/// Fast zero-allocation pre-scan that returns `false` only when no expression, `switch`, or
/// labeled ladder in `body` can possibly trigger [`AsciiLutLowerer`].
fn may_contain_ascii_lut(body: &[Stmt]) -> bool {
    struct PreScan {
        found: bool,
        loop_depth: usize,
    }

    impl PreScan {
        fn scan_logical_chain(&mut self, expr: &Expr, op: BinOp) {
            let expect_eq = op == BinOp::Or;
            let mut matching = 0usize;
            let mut cur = expr;
            // Iterative traversal of maximal `op` tree; we only allocate if the right branch also
            // nests `op` (rare — MIR/jsast builds left-associative logical chains).
            let mut deferred_rights: Vec<&Expr> = Vec::new();
            loop {
                if let Expr::Binary(eop, l, r) = cur {
                    if *eop == op {
                        if matches!(r.as_ref(), Expr::Binary(rop, _, _) if *rop == op) {
                            deferred_rights.push(r.as_ref());
                        } else if has_byte_set_term_shape(r.as_ref(), expect_eq) {
                            matching += 1;
                            if matching >= 3 {
                                self.found = true;
                                return;
                            }
                        } else {
                            self.visit_expr(r.as_ref());
                            if self.found {
                                return;
                            }
                        }
                        cur = l.as_ref();
                        continue;
                    }
                }
                if has_byte_set_term_shape(cur, expect_eq) {
                    matching += 1;
                    if matching >= 3 {
                        self.found = true;
                        return;
                    }
                } else {
                    self.visit_expr(cur);
                    if self.found {
                        return;
                    }
                }
                let Some(next) = deferred_rights.pop() else {
                    break;
                };
                cur = next;
            }
        }
    }

    impl jsast::Visit for PreScan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            match stmt {
                Stmt::Labeled(_, _) if labeled_has_ascii_ladder_head(stmt) => {
                    self.found = true;
                    return;
                }
                Stmt::Switch(_, cases) => {
                    let threshold = if self.loop_depth > 0 {
                        MIN_SPARSE_SWITCH_CASES
                    } else {
                        MIN_LUT_DISTINCT_BYTES
                    };
                    let mut u8_tests = 0usize;
                    for c in cases {
                        for t in c.tests() {
                            if exact_u8(t).is_some() {
                                u8_tests += 1;
                                if u8_tests >= threshold {
                                    self.found = true;
                                    return;
                                }
                            }
                        }
                    }
                }
                Stmt::LoopForever(b) => {
                    self.loop_depth += 1;
                    for s in b {
                        jsast::Visit::visit_stmt(self, s);
                        if self.found {
                            self.loop_depth -= 1;
                            return;
                        }
                    }
                    self.loop_depth -= 1;
                    return;
                }
                Stmt::While(cond, b) => {
                    jsast::Visit::visit_expr(self, cond);
                    if self.found {
                        return;
                    }
                    self.loop_depth += 1;
                    for s in b {
                        jsast::Visit::visit_stmt(self, s);
                        if self.found {
                            self.loop_depth -= 1;
                            return;
                        }
                    }
                    self.loop_depth -= 1;
                    return;
                }
                Stmt::FunctionDecl { body, .. } => {
                    let saved = self.loop_depth;
                    self.loop_depth = 0;
                    for s in body {
                        jsast::Visit::visit_stmt(self, s);
                        if self.found {
                            self.loop_depth = saved;
                            return;
                        }
                    }
                    self.loop_depth = saved;
                    return;
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Expr::Arrow(_, body) = expr {
                let saved = self.loop_depth;
                self.loop_depth = 0;
                match body {
                    ArrowBody::Expr(b) => jsast::Visit::visit_expr(self, b),
                    ArrowBody::Block(stmts) => {
                        for s in stmts {
                            jsast::Visit::visit_stmt(self, s);
                            if self.found {
                                break;
                            }
                        }
                    }
                }
                self.loop_depth = saved;
                return;
            }
            if let Expr::Binary(op @ (BinOp::And | BinOp::Or), l, r) = expr {
                let is_chain3 = matches!(l.as_ref(), Expr::Binary(lop, _, _) if lop == op)
                    || matches!(r.as_ref(), Expr::Binary(rop, _, _) if rop == op);
                if is_chain3 {
                    self.scan_logical_chain(expr, *op);
                    return;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }

    let mut scan = PreScan {
        found: false,
        loop_depth: 0,
    };
    for stmt in body {
        jsast::Visit::visit_stmt(&mut scan, stmt);
        if scan.found {
            return true;
        }
    }
    false
}

pub(super) fn lower_dense_ascii_luts(body: &mut [Stmt]) {
    if !may_contain_ascii_lut(body) {
        return;
    }
    let mut env = NumEnv::default();
    let mut lowerer = AsciiLutLowerer::new();
    lowerer.walk_stmts(body, &mut env, None);
}

// =============================================================================================
// Chained String / Integer Equality `if / else if` & Guard Chains -> `switch (x)`
// =============================================================================================

const MIN_CHAIN_SWITCH_ARMS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SwitchKey {
    Str(String),
    Int(i32),
}

impl SwitchKey {
    fn is_str(&self) -> bool {
        matches!(self, Self::Str(_))
    }

    fn to_expr(&self) -> Expr {
        match self {
            Self::Str(s) => Expr::Str(s.clone()),
            Self::Int(n) => num_expr_i32(*n),
        }
    }
}

fn extract_switch_key_lit(expr: &Expr) -> Option<SwitchKey> {
    match expr {
        Expr::Str(s) => Some(SwitchKey::Str(s.clone())),
        _ => exact_i32(expr).map(SwitchKey::Int),
    }
}

fn switch_key_lit_is_str(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Str(_) => Some(true),
        _ => exact_i32(expr).map(|_| false),
    }
}

/// Zero-allocation peek of the candidate scrutinee `(ident, key_is_str)` at the leftmost leaf of
/// `cond`. Returns `None` immediately for non-equality conditions without heap allocations.
fn peek_eq_key_scrut(mut expr: &Expr) -> Option<(&str, bool)> {
    loop {
        match expr {
            Expr::Unary(UnOp::Not, inner) => expr = inner,
            Expr::Binary(BinOp::And | BinOp::Or, l, _) => expr = l,
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let (Expr::Ident(id), Some(is_str)) = (l.as_ref(), switch_key_lit_is_str(r)) {
                    return Some((id.as_str(), is_str));
                }
                if let (Some(is_str), Expr::Ident(id)) = (switch_key_lit_is_str(l), r.as_ref()) {
                    return Some((id.as_str(), is_str));
                }
                return None;
            }
            _ => return None,
        }
    }
}

/// Extracts `(ident, is_positive, keys)` from a strict-equality disjunction
/// (`x === "A" || x === "B"`, `is_positive = true`) or negated conjunction
/// (`!(x === "A") && !(x === "B")` / `x !== "A" && x !== "B"`, `is_positive = false`).
fn extract_eq_keys(cond: &Expr) -> Option<(String, bool, Vec<SwitchKey>)> {
    // Fast path for the common single-clause condition (`x === k`, `!(x === k)`, `x !== k`):
    // avoids allocating the explicit traversal stack.
    let mut root = cond;
    let mut root_neg = false;
    while let Expr::Unary(UnOp::Not, inner) = root {
        root = inner;
        root_neg = !root_neg;
    }
    if let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = root {
        let is_pos = (*op == BinOp::StrictEq) ^ root_neg;
        if let (Expr::Ident(id), Some(k)) = (l.as_ref(), extract_switch_key_lit(r)) {
            return Some((id.clone(), is_pos, vec![k]));
        }
        if let (Some(k), Expr::Ident(id)) = (extract_switch_key_lit(l), r.as_ref()) {
            return Some((id.clone(), is_pos, vec![k]));
        }
        return None;
    }
    if !matches!(root, Expr::Binary(BinOp::And | BinOp::Or, _, _)) {
        return None;
    }

    let mut keys: Vec<SwitchKey> = Vec::new();
    let mut expected_id: Option<&str> = None;
    let mut expected_pos: Option<bool> = None;
    let mut expected_is_str: Option<bool> = None;
    // Stack entries carry `(expr, negated_polarity_from_outer_nots)`.
    let mut stack: Vec<(&Expr, bool)> = vec![(root, root_neg)];

    while let Some((cur, neg)) = stack.pop() {
        match cur {
            Expr::Unary(UnOp::Not, inner) => stack.push((inner, !neg)),
            Expr::Binary(BinOp::Or, l, r) => {
                // `!(A || B)` is equivalent to `!A && !B` (negative chain), whereas `A || B` is positive.
                let is_pos = !neg;
                if let Some(prev) = expected_pos {
                    if prev != is_pos {
                        return None;
                    }
                } else {
                    expected_pos = Some(is_pos);
                }
                stack.push((r, neg));
                stack.push((l, neg));
            }
            Expr::Binary(BinOp::And, l, r) => {
                // `!(A && B)` is equivalent to `!A || !B` (positive chain), whereas `A && B` is negative.
                let is_pos = neg;
                if let Some(prev) = expected_pos {
                    if prev != is_pos {
                        return None;
                    }
                } else {
                    expected_pos = Some(is_pos);
                }
                stack.push((r, neg));
                stack.push((l, neg));
            }
            Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
                let is_pos = (*op == BinOp::StrictEq) ^ neg;
                if let Some(prev) = expected_pos {
                    if prev != is_pos {
                        return None;
                    }
                } else {
                    expected_pos = Some(is_pos);
                }
                let (id, k) = if let (Expr::Ident(id), Some(k)) =
                    (l.as_ref(), extract_switch_key_lit(r))
                {
                    (id.as_str(), k)
                } else if let (Some(k), Expr::Ident(id)) = (extract_switch_key_lit(l), r.as_ref()) {
                    (id.as_str(), k)
                } else {
                    return None;
                };
                if let Some(prev_id) = expected_id {
                    if prev_id != id {
                        return None;
                    }
                } else {
                    expected_id = Some(id);
                }
                let k_is_str = k.is_str();
                if let Some(prev_str) = expected_is_str {
                    if prev_str != k_is_str {
                        return None;
                    }
                } else {
                    expected_is_str = Some(k_is_str);
                }
                keys.push(k);
            }
            _ => return None,
        }
    }

    Some((expected_id?.to_owned(), expected_pos?, keys))
}

/// Recursively collects switch arms dispatching on `scrut` from `slice`.
///
/// When `consume_all == true` (inside an `else` or negated-`then` sub-slice), any unmatched tail
/// becomes the `default:` body. When `consume_all == false` (at an outer statement list), returns
/// the prefix count `consumed` of statements absorbed into the `switch`.
fn collect_switch_arms<'a>(
    slice: &'a [Stmt],
    scrut: &str,
    key_is_str: bool,
    consume_all: bool,
    arms: &mut Vec<(Vec<SwitchKey>, &'a [Stmt])>,
    seen: &mut HashSet<SwitchKey>,
) -> Option<(usize, Option<&'a [Stmt]>)> {
    if slice.is_empty() {
        return Some((0, None));
    }
    if let Stmt::If(cond, then_b, else_opt) = &slice[0] {
        if let Some((id, is_pos, raw_keys)) = extract_eq_keys(cond) {
            if id == scrut && raw_keys[0].is_str() == key_is_str {
                // Deduplicate within a single arm and reject any key already matched earlier.
                let mut dedup_keys = Vec::with_capacity(raw_keys.len());
                let mut local_seen = HashSet::new();
                for k in raw_keys {
                    if seen.contains(&k) {
                        return None;
                    }
                    if local_seen.insert(k.clone()) {
                        dedup_keys.push(k);
                    }
                }
                for k in &dedup_keys {
                    seen.insert(k.clone());
                }

                match (is_pos, else_opt) {
                    // Subcase A: `if (x === "A" || ...) { then_b } else { else_b }`
                    (true, Some(else_b)) if !consume_all || slice.len() == 1 => {
                        arms.push((dedup_keys, then_b.as_slice()));
                        let (_, default) =
                            collect_switch_arms(else_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((1, default));
                    }
                    // Subcase B: `if (x === "A" || ...) { then_b }` (no `else`)
                    (true, None) => {
                        if stmts_definitely_exit(then_b) {
                            arms.push((dedup_keys, then_b.as_slice()));
                            let (rest_consumed, default) = collect_switch_arms(
                                &slice[1..],
                                scrut,
                                key_is_str,
                                consume_all,
                                arms,
                                seen,
                            )?;
                            return Some((1 + rest_consumed, default));
                        } else if !consume_all || slice.len() == 1 {
                            arms.push((dedup_keys, then_b.as_slice()));
                            return Some((1, None));
                        }
                    }
                    // Subcase C: `if (!(x === "A") && ...) { then_b } else { else_b }`
                    (false, Some(else_b)) if !consume_all || slice.len() == 1 => {
                        arms.push((dedup_keys, else_b.as_slice()));
                        let (_, default) =
                            collect_switch_arms(then_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((1, default));
                    }
                    // Subcase D: `if (!(x === "A") && ...) { then_b } tail...` where `then_b`
                    // definitely exits (negated guard chain).
                    (false, None) if slice.len() > 1 && stmts_definitely_exit(then_b) => {
                        arms.push((dedup_keys, &slice[1..]));
                        let (_, default) =
                            collect_switch_arms(then_b, scrut, key_is_str, true, arms, seen)?;
                        return Some((slice.len(), default));
                    }
                    _ => {}
                }
                // Key matched `scrut` structurally, but shape wasn't convertible; undo `seen`
                // and treat `slice` as unmatched tail if `consume_all`.
                for k in &local_seen {
                    seen.remove(k);
                }
            }
        }
    }
    if consume_all {
        Some((slice.len(), Some(slice)))
    } else {
        Some((0, None))
    }
}

fn try_build_chained_switch(slice: &[Stmt]) -> Option<(usize, Stmt)> {
    let Stmt::If(first_cond, then_b, else_opt) = slice.first()? else {
        return None;
    };
    // Any chain reaching `MIN_CHAIN_SWITCH_ARMS` (>= 4) must be able to match at least a second
    // `if` arm from `else_b`, `then_b`, or `slice[1]`.
    let can_continue = match else_opt {
        Some(else_b) => {
            matches!(then_b.first(), Some(Stmt::If(..)))
                || matches!(else_b.first(), Some(Stmt::If(..)))
        }
        None => {
            slice.len() >= 2
                && (matches!(slice[1], Stmt::If(..))
                    || matches!(then_b.first(), Some(Stmt::If(..))))
        }
    };
    if !can_continue {
        return None;
    }
    let (scrut, key_is_str) = peek_eq_key_scrut(first_cond)?;

    let mut arms: Vec<(Vec<SwitchKey>, &[Stmt])> = Vec::new();
    let mut seen: HashSet<SwitchKey> = HashSet::new();
    let (consumed, default_body) =
        collect_switch_arms(slice, scrut, key_is_str, false, &mut arms, &mut seen)?;
    if consumed == 0 || arms.len() < MIN_CHAIN_SWITCH_ARMS {
        return None;
    }

    // CRITICAL SOUNDNESS: NEVER wrap any branch body containing an unlabeled `break;` into a
    // `switch`, because the new `switch` would capture the `break;` intended for an outer loop
    // or outer `switch`!
    for (_, body) in &arms {
        if has_unlabeled_switch_break(body) {
            return None;
        }
    }
    if let Some(def) = default_body {
        if has_unlabeled_switch_break(def) {
            return None;
        }
    }

    let has_default = default_body.is_some_and(|d| !d.is_empty());
    let total_arms = arms.len();
    let mut cases: Vec<jsast::SwitchCase> =
        Vec::with_capacity(total_arms + usize::from(has_default));
    for (idx, (keys, body_slice)) in arms.into_iter().enumerate() {
        let mut body = body_slice.to_vec();
        let is_last_case = !has_default && idx + 1 == total_arms;
        if !is_last_case && !stmts_definitely_exit(&body) {
            body.push(Stmt::Break(None));
        }
        let mut exprs = keys.into_iter().map(|k| k.to_expr());
        let first = exprs.next().expect("switch arm has at least one key");
        cases.push(jsast::SwitchCase::cases(first, exprs.collect(), body));
    }
    if let Some(def) = default_body {
        if !def.is_empty() {
            cases.push(jsast::SwitchCase::default(def.to_vec()));
        }
    }

    Some((consumed, Stmt::Switch(jsast::id(scrut), cases)))
}

struct ChainedSwitchLowerer;

impl VisitMut for ChainedSwitchLowerer {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        let mut i = 0usize;
        while i < stmts.len() {
            // Top-down: first convert the outermost matching chain at `stmts[i..]`, then recurse
            // into the resulting `switch` arms (or child blocks of any non-matching statement).
            if let Some((consumed, switch_stmt)) = try_build_chained_switch(&stmts[i..]) {
                stmts.splice(i..i + consumed, std::iter::once(switch_stmt));
            }
            self.visit_stmt_mut(&mut stmts[i]);
            i += 1;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::Labeled(_, inner) = stmt {
            // Handle `lbl: if (x === "A") ...` directly while preserving the label `lbl:`.
            if matches!(inner.as_ref(), Stmt::If(..)) {
                if let Some((consumed, switch_stmt)) =
                    try_build_chained_switch(std::slice::from_ref(inner.as_ref()))
                {
                    debug_assert_eq!(consumed, 1);
                    *inner.as_mut() = switch_stmt;
                }
            }
            self.visit_stmt_mut(inner.as_mut());
            return;
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, _expr: &mut Expr) {}
}

pub(super) fn lower_chained_eq_to_switch(stmts: &mut Vec<Stmt>) {
    ChainedSwitchLowerer.visit_block_mut(stmts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::post_opt::run_speed_post_opts;

    fn make_ascii_word_char_ladder() -> Stmt {
        // Nested labeled-block ASCII word-char membership ladder:
        // `g: { b: { if (b !== 95) { if (48 <= b) { if (b <= 57) break b }
        //   if (97 <= b) { if (b <= 122) break b }
        //   if (65 <= b) { if (b <= 90) break g; else break f } else break a } } }`
        Stmt::Labeled(
            "g".to_owned(),
            Box::new(Stmt::Block(vec![Stmt::Labeled(
                "b".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::If(
                    jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(95.0)),
                    vec![
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(48.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(57.0)),
                                vec![Stmt::Break(Some("b".to_owned()))],
                                None,
                            )],
                            None,
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(97.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(122.0)),
                                vec![Stmt::Break(Some("b".to_owned()))],
                                None,
                            )],
                            None,
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::Le, Expr::Num(65.0), jsast::id("b")),
                            vec![Stmt::If(
                                jsast::binary(BinOp::Le, jsast::id("b"), Expr::Num(90.0)),
                                vec![Stmt::Break(Some("g".to_owned()))],
                                Some(vec![Stmt::Break(Some("f".to_owned()))]),
                            )],
                            Some(vec![Stmt::Break(Some("a".to_owned()))]),
                        ),
                    ],
                    None,
                )])),
            )])),
        )
    }

    #[test]
    fn ascii_word_char_ladder_lowers_to_128_byte_lut() {
        // Case 1: `f:` is in tail position of `a:` -> single `if (new Uint8Array(...)[b] !== 1) break a;`.
        let mut tail_fn = Stmt::FunctionDecl {
            name: "is_word_tail".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("g".to_owned(), None),
                    ("e".to_owned(), None),
                    ("b".to_owned(), None),
                    ("n".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![Stmt::Labeled(
                        "f".to_owned(),
                        Box::new(Stmt::Block(vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("g"),
                                jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(255.0)),
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident("e"),
                                    Expr::Null,
                                )],
                                Some(vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident("e"),
                                    jsast::binary(BinOp::BitAnd, jsast::id("g"), Expr::Num(255.0)),
                                )]),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("b"),
                                        jsast::id("e"),
                                    ),
                                    make_ascii_word_char_ladder(),
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("n"),
                                        Expr::Bool(true),
                                    ),
                                    Stmt::Return(Some(jsast::id("n"))),
                                ],
                                None,
                            ),
                        ])),
                    )])),
                ),
                Stmt::Return(Some(Expr::Bool(false))),
            ],
        };
        run_speed_post_opts(&mut tail_fn);
        let tail_js = jsast::stmt_to_string(&tail_fn);
        assert!(
            tail_js.contains("new Uint8Array([")
                && tail_js.contains(" !== 1)")
                && tail_js.contains("break a;")
                && !tail_js.contains("!== 95"),
            "expected ASCII word-char ladder to lower into 128-byte Uint8Array LUT:\n{tail_js}"
        );
        assert!(
            !tail_js.contains("break f"),
            "tail-equivalent f: inside a: should collapse miss branch to break a:\n{tail_js}"
        );

        // Case 2: distinct non-tail miss labels `a` and `f` -> LUT fast path + 2-way miss dispatch.
        let mut split_fn = Stmt::FunctionDecl {
            name: "is_word_split".to_owned(),
            params: vec!["a".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("g".to_owned(), None),
                    ("e".to_owned(), None),
                    ("b".to_owned(), None),
                ]),
                Stmt::Labeled(
                    "a".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::Labeled(
                            "f".to_owned(),
                            Box::new(Stmt::Block(vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident("g"),
                                    jsast::binary(BinOp::UShr, jsast::id("a"), Expr::Num(0.0)),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(255.0)),
                                    vec![jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        Expr::Null,
                                    )],
                                    Some(vec![jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        jsast::binary(
                                            BinOp::BitAnd,
                                            jsast::id("g"),
                                            Expr::Num(255.0),
                                        ),
                                    )]),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::StrictNe, jsast::id("e"), Expr::Null),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("b"),
                                            jsast::id("e"),
                                        ),
                                        make_ascii_word_char_ladder(),
                                        Stmt::Return(Some(Expr::Num(1.0))),
                                    ],
                                    None,
                                ),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Num(2.0))),
                    ])),
                ),
                Stmt::Return(Some(Expr::Num(3.0))),
            ],
        };
        run_speed_post_opts(&mut split_fn);
        let split_js = jsast::stmt_to_string(&split_fn);
        assert!(
            split_js.contains("new Uint8Array([")
                && split_js.contains("< 91")
                && split_js.contains("break a;")
                && split_js.contains("break f;")
                && !split_js.contains("!== 95"),
            "expected distinct miss labels to emit LUT + < 91 miss dispatch:\n{split_js}"
        );

        // Negative soundness: unconstrained parameter `b` (could be float/string/NaN) must NOT lower.
        let mut neg_body = vec![make_ascii_word_char_ladder()];
        lower_dense_ascii_luts(&mut neg_body);
        let neg_js = jsast::stmt_to_string(&jsast::function("neg", vec!["b".into()], neg_body));
        assert!(
            !neg_js.contains("Uint8Array") && neg_js.contains("b !== 95"),
            "unconstrained param must NOT lower to Uint8Array LUT:\n{neg_js}"
        );
    }

    #[test]
    fn multi_range_logical_chain_lowers_to_lut_only_for_three_plus_clauses() {
        let mut hex_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(48.0)),
                            Expr::Num(0.0),
                        ),
                        Expr::Num(9.0),
                    ),
                    jsast::binary(
                        BinOp::Le,
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(65.0)),
                            Expr::Num(0.0),
                        ),
                        Expr::Num(5.0),
                    ),
                ),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Sub, jsast::id("b"), Expr::Num(97.0)),
                        Expr::Num(0.0),
                    ),
                    Expr::Num(5.0),
                ),
            ))),
        ];
        lower_dense_ascii_luts(&mut hex_body);
        let hex_js = jsast::stmt_to_string(&jsast::function("is_hex", vec!["x".into()], hex_body));
        assert!(
            hex_js.contains("new Uint8Array([") && hex_js.contains("])[b] === 1"),
            "3-range hex check on proven NonNegI31 must lower to 128-byte LUT:\n{hex_js}"
        );
    }

    fn make_six_byte_or_chain(var: &str) -> Expr {
        let mut expr = jsast::binary(BinOp::StrictEq, jsast::id(var), Expr::Num(40.0));
        for b in [41.0, 44.0, 58.0, 59.0, 91.0] {
            expr = jsast::binary(
                BinOp::Or,
                expr,
                jsast::binary(BinOp::StrictEq, jsast::id(var), Expr::Num(b)),
            );
        }
        expr
    }

    #[test]
    fn num_env_rollback_tracks_labeled_switch_and_if_invalidation_precisely() {
        // `b` and `c` are both initialized to `x & 255` (NonNegI31).
        // Inside a nested labeled block containing a switch, `b` is overwritten with an unknown
        // call in one case, while `c` is untouched. After the block:
        // - `b` MUST be invalidated (so 6-byte chain on `b` does NOT lower to a LUT).
        // - `c` MUST remain proven numeric (so 6-byte chain on `c` DOES lower to a LUT).
        // Also tests `if/else` branch joining where both branches preserve numeric status on `d`
        // while one branch invalidates `e`.
        let mut cases = Vec::new();
        for k in 0..32 {
            let body = if k == 17 {
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("b"),
                        jsast::call(jsast::id("unknown"), vec![]),
                    ),
                    Stmt::Break(None),
                ]
            } else {
                vec![Stmt::Break(None)]
            };
            cases.push(jsast::SwitchCase::single(Expr::Num(f64::from(k)), body));
        }
        let mut inner = Stmt::Block(vec![Stmt::Switch(jsast::id("tag"), cases)]);
        for depth in 0..16 {
            inner = Stmt::Labeled(format!("l{depth}"), Box::new(inner));
        }
        let mut body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("b"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            inner,
            Stmt::If(
                jsast::id("flag"),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("d"),
                        jsast::binary(BinOp::UShr, jsast::id("x"), Expr::Num(0.0)),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("e"),
                        jsast::call(jsast::id("unknown"), vec![]),
                    ),
                ],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("d"),
                    jsast::binary(BinOp::BitOr, jsast::id("x"), Expr::Num(0.0)),
                )]),
            ),
            jsast::assign_stmt(AssignTarget::ident("r_b"), make_six_byte_or_chain("b")),
            jsast::assign_stmt(AssignTarget::ident("r_c"), make_six_byte_or_chain("c")),
            jsast::assign_stmt(AssignTarget::ident("r_d"), make_six_byte_or_chain("d")),
            jsast::assign_stmt(AssignTarget::ident("r_e"), make_six_byte_or_chain("e")),
        ];
        lower_dense_ascii_luts(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "f",
            vec!["x".into(), "tag".into(), "flag".into()],
            body,
        ));
        assert!(
            js.contains("r_b = b === 40") && !js.contains("])[b]"),
            "b overwritten in switch case must NOT lower to LUT:\n{js}"
        );
        assert!(
            js.contains("])[c] === 1"),
            "unwritten c must stay proven numeric across labeled switch:\n{js}"
        );
        assert!(
            js.contains("])[d] === 1"),
            "d assigned numeric in both if/else branches must stay numeric:\n{js}"
        );
        assert!(
            js.contains("r_e = e === 40") && !js.contains("])[e]"),
            "e overwritten with unknown in then-branch must NOT lower to LUT:\n{js}"
        );
    }

    #[test]
    fn chained_eq_handles_labeled_if_and_nested_labeled_blocks() {
        let mk_chain = |var: &str| -> Stmt {
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id(var), jsast::string("a")),
                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                Some(vec![Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id(var), jsast::string("b")),
                    vec![Stmt::Return(Some(Expr::Num(2.0)))],
                    Some(vec![Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id(var), jsast::string("c")),
                        vec![Stmt::Return(Some(Expr::Num(3.0)))],
                        Some(vec![Stmt::If(
                            jsast::binary(BinOp::StrictEq, jsast::id(var), jsast::string("d")),
                            vec![Stmt::Return(Some(Expr::Num(4.0)))],
                            Some(vec![Stmt::Return(Some(Expr::Num(0.0)))]),
                        )]),
                    )]),
                )]),
            )
        };
        let mut stmts = vec![
            Stmt::Labeled("lbl_if".to_owned(), Box::new(mk_chain("x"))),
            Stmt::Labeled(
                "outer".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::Labeled(
                    "inner".to_owned(),
                    Box::new(Stmt::Block(vec![mk_chain("y")])),
                )])),
            ),
        ];
        lower_chained_eq_to_switch(&mut stmts);
        let js = jsast::stmt_to_string(&jsast::function("f", vec!["x".into(), "y".into()], stmts));
        assert!(
            js.contains("lbl_if: switch (x)") && js.contains("switch (y)"),
            "both direct labeled `if` and nested labeled block chain must lower to switch:\n{js}"
        );
    }

    #[test]
    fn bigint_bitwise_and_unary_neg_are_not_classified_as_numeric_for_luts() {
        let env = NumEnv::default();
        for expr in [
            Expr::Unary(UnOp::BitNot, Box::new(jsast::id("a"))),
            Expr::Unary(UnOp::Neg, Box::new(jsast::id("a"))),
            jsast::binary(BinOp::BitAnd, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::BitOr, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::BitXor, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Shl, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Shr, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Sub, jsast::id("a"), jsast::id("b")),
            jsast::binary(BinOp::Mul, jsast::id("a"), jsast::id("b")),
        ] {
            assert_eq!(
                env.classify_expr(&expr),
                None,
                "potentially-BigInt op must not classify as numeric: {}",
                jsast::expr_to_string(&expr)
            );
        }
        assert_eq!(
            env.classify_expr(&jsast::binary(BinOp::BitOr, jsast::id("a"), Expr::Num(0.0))),
            Some(NumKind::I32)
        );
        assert_eq!(
            env.classify_expr(&jsast::binary(
                BinOp::BitAnd,
                jsast::id("a"),
                Expr::Num(255.0)
            )),
            Some(NumKind::NonNegI31)
        );

        let mut body = vec![
            jsast::assign_stmt(
                AssignTarget::ident("b"),
                jsast::binary(BinOp::BitAnd, jsast::id("a"), jsast::id("mask")),
            ),
            jsast::assign_stmt(AssignTarget::ident("r"), make_six_byte_or_chain("b")),
        ];
        lower_dense_ascii_luts(&mut body);
        let js =
            jsast::stmt_to_string(&jsast::function("f", vec!["a".into(), "mask".into()], body));
        assert!(
            js.contains("r = b === 40") && !js.contains("Uint8Array"),
            "unknown-operand bitwise value could be BigInt and must not lower to LUT:\n{js}"
        );
    }

    #[test]
    fn typed_array_and_slice_param_byte_switches_and_ladders_lower_soundly() {
        let mk_six_switch = |disc: Expr| -> Stmt {
            Stmt::Switch(
                disc,
                vec![
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(9.0),
                        rest: vec![
                            Expr::Num(10.0),
                            Expr::Num(13.0),
                            Expr::Num(32.0),
                            Expr::Num(34.0),
                            Expr::Num(38.0),
                        ],
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("hit"), Expr::Bool(true)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Default {
                        body: vec![jsast::assign_stmt(
                            AssignTarget::ident("hit"),
                            Expr::Bool(false),
                        )],
                    },
                ],
            )
        };

        // 1. Known `Uint8Array` load `ch = buf[i]` lowers `switch (ch)` with `+ch` (immune to
        //    `Object.prototype.undefined = 1` under `--polluted-proto`) and lowers positive ranges,
        //    while rejecting `(ch - 48 >>> 0) <= 9` on unrefined `NonNegI31OrUndef`!
        let mut ta_body = vec![
            Stmt::Let(
                "buf".to_owned(),
                Some(jsast::new(jsast::id("Uint8Array"), vec![jsast::id("raw")])),
            ),
            Stmt::Let(
                "ch".to_owned(),
                Some(jsast::index(
                    jsast::id("buf"),
                    jsast::binary(BinOp::BitOr, jsast::id("i"), Expr::Num(0.0)),
                )),
            ),
            mk_six_switch(jsast::id("ch")),
            jsast::assign_stmt(
                AssignTarget::ident("pos_rng"),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(65.0)),
                            jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(90.0)),
                        ),
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(97.0)),
                            jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(122.0)),
                        ),
                    ),
                    jsast::binary(BinOp::StrictEq, jsast::id("ch"), Expr::Num(95.0)),
                ),
            ),
            // Unrefined `OrUndef` must NOT lower `(ch - 48 >>> 0) <= 9` (since `(undefined - 48) >>> 0 === 0`).
            jsast::assign_stmt(
                AssignTarget::ident("ushr_bad"),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::Le,
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Sub, jsast::id("ch"), Expr::Num(48.0)),
                                Expr::Num(0.0),
                            ),
                            Expr::Num(9.0),
                        ),
                        jsast::binary(
                            BinOp::Le,
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Sub, jsast::id("ch"), Expr::Num(65.0)),
                                Expr::Num(0.0),
                            ),
                            Expr::Num(25.0),
                        ),
                    ),
                    jsast::binary(BinOp::StrictEq, jsast::id("ch"), Expr::Num(95.0)),
                ),
            ),
        ];
        lower_dense_ascii_luts(&mut ta_body);
        let ta_js = jsast::stmt_to_string(&jsast::function(
            "f_ta",
            vec!["raw".into(), "i".into()],
            ta_body,
        ));
        assert!(
            ta_js.contains("hit = new Uint8Array([") && ta_js.contains("[+ch] === 1"),
            "TypedArray switch must lower to LUT indexed by +ch:\n{ta_js}"
        );
        assert!(
            ta_js.contains("pos_rng = new Uint8Array(["),
            "TypedArray positive 3-clause range chain must lower to LUT:\n{ta_js}"
        );
        assert!(
            ta_js.contains("ushr_bad = ch - 48 >>> 0 <= 9"),
            "unrefined OrUndef must NOT lower >>> 0 range chain:\n{ta_js}"
        );

        // 2. Slice parameter `a$buf[i]` lowers equality-only `switch` with `typeof ch === "number"`
        //    guard (safe for strings/BigInts/polluted-proto), and rejects range chains!
        let mut param_body = vec![
            Stmt::Let(
                "ch".to_owned(),
                Some(jsast::index(jsast::id("a$buf"), jsast::id("i"))),
            ),
            mk_six_switch(jsast::id("ch")),
            jsast::assign_stmt(
                AssignTarget::ident("rng_no"),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(65.0)),
                            jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(90.0)),
                        ),
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(97.0)),
                            jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(122.0)),
                        ),
                    ),
                    jsast::binary(BinOp::StrictEq, jsast::id("ch"), Expr::Num(95.0)),
                ),
            ),
        ];
        lower_dense_ascii_luts(&mut param_body);
        let param_js = jsast::stmt_to_string(&jsast::function(
            "f_param",
            vec!["a$buf".into(), "i".into()],
            param_body,
        ));
        assert!(
            param_js.contains("hit = typeof ch === \"number\" && new Uint8Array(["),
            "slice param equality switch must lower with typeof number guard:\n{param_js}"
        );
        assert!(
            param_js.contains("rng_no = ch >= 65"),
            "untracked slice param must NOT lower range chains (strings coerce in >=):\n{param_js}"
        );

        // 3. Labeled `(range || range || switch)` ASCII ladder folds into a single `Uint8Array` LUT!
        let mut ladder_body = vec![
            Stmt::Let(
                "buf".to_owned(),
                Some(jsast::new(jsast::id("Uint8Array"), vec![jsast::id("raw")])),
            ),
            Stmt::Let(
                "ch".to_owned(),
                Some(jsast::index(
                    jsast::id("buf"),
                    jsast::binary(BinOp::BitOr, jsast::id("i"), Expr::Num(0.0)),
                )),
            ),
            Stmt::Labeled(
                "miss".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::Labeled(
                        "hit".to_owned(),
                        Box::new(Stmt::Block(vec![
                            Stmt::If(
                                jsast::binary(
                                    BinOp::And,
                                    jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(65.0)),
                                    jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(90.0)),
                                ),
                                vec![Stmt::Break(Some("hit".to_owned()))],
                                None,
                            ),
                            Stmt::If(
                                jsast::binary(
                                    BinOp::And,
                                    jsast::binary(BinOp::Ge, jsast::id("ch"), Expr::Num(97.0)),
                                    jsast::binary(BinOp::Le, jsast::id("ch"), Expr::Num(122.0)),
                                ),
                                vec![Stmt::Break(Some("hit".to_owned()))],
                                None,
                            ),
                            Stmt::Switch(
                                jsast::id("ch"),
                                vec![
                                    jsast::SwitchCase::Cases {
                                        first: Expr::Num(45.0),
                                        rest: vec![Expr::Num(95.0)],
                                        body: vec![Stmt::Break(Some("hit".to_owned()))],
                                    },
                                    jsast::SwitchCase::Default {
                                        body: vec![Stmt::Break(Some("miss".to_owned()))],
                                    },
                                ],
                            ),
                        ])),
                    ),
                    Stmt::Return(Some(Expr::Bool(true))),
                ])),
            ),
            Stmt::Return(Some(Expr::Bool(false))),
        ];
        lower_dense_ascii_luts(&mut ladder_body);
        let ladder_js = jsast::stmt_to_string(&jsast::function(
            "f_ladder",
            vec!["raw".into(), "i".into()],
            ladder_body,
        ));
        assert!(
            ladder_js.contains("new Uint8Array([") && !ladder_js.contains("switch (ch)"),
            "(range || range || switch) ladder on Uint8Array load must fold into LUT:\n{ladder_js}"
        );
    }

    #[test]
    fn sparse_small_span_switch_in_loop_emits_bitmask_fast_reject_and_matches_node() {
        let mk_html_escape_switch = || -> Stmt {
            Stmt::Switch(
                jsast::id("ch"),
                vec![
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(34.0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), Expr::Num(1.0)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(38.0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), Expr::Num(2.0)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(39.0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), Expr::Num(3.0)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(60.0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), Expr::Num(4.0)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Cases {
                        first: Expr::Num(62.0),
                        rest: Vec::new(),
                        body: vec![
                            jsast::assign_stmt(AssignTarget::ident("out"), Expr::Num(5.0)),
                            Stmt::Break(None),
                        ],
                    },
                    jsast::SwitchCase::Default {
                        body: vec![jsast::assign_stmt(
                            AssignTarget::ident("out"),
                            Expr::Num(0.0),
                        )],
                    },
                ],
            )
        };

        // 1. Inside a loop on exact NonNegI31 (`ch = x & 255`): emits `>>> 0` + bitmask guard.
        let mut exact_body = vec![
            Stmt::Let("out".to_owned(), Some(Expr::Num(0.0))),
            Stmt::While(
                Expr::Bool(true),
                vec![
                    Stmt::Let(
                        "ch".to_owned(),
                        Some(jsast::binary(
                            BinOp::BitAnd,
                            jsast::id("x"),
                            Expr::Num(255.0),
                        )),
                    ),
                    mk_html_escape_switch(),
                    Stmt::Break(None),
                ],
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        lower_dense_ascii_luts(&mut exact_body);
        let exact_js =
            jsast::stmt_to_string(&jsast::function("esc_exact", vec!["x".into()], exact_body));
        assert!(
            exact_js.contains("> 28") && exact_js.contains(">>> ch - 34")
                || exact_js.contains(">>> (ch - 34)"),
            "exact NonNegI31 sparse switch must emit 32-bit bitmask guard:\n{exact_js}"
        );

        // 2. Inside a loop on slice param `ch = a$buf[i]`: emits typeof + `(ch | 0) !== ch` + bitmask.
        let mut slice_body = vec![
            Stmt::Let("out".to_owned(), Some(Expr::Num(0.0))),
            Stmt::While(
                Expr::Bool(true),
                vec![
                    Stmt::Let(
                        "ch".to_owned(),
                        Some(jsast::index(jsast::id("a$buf"), jsast::id("i"))),
                    ),
                    mk_html_escape_switch(),
                    Stmt::Break(None),
                ],
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        lower_dense_ascii_luts(&mut slice_body);
        let slice_js = jsast::stmt_to_string(&jsast::function(
            "esc_slice",
            vec!["a$buf".into(), "i".into()],
            slice_body,
        ));
        assert!(
            slice_js.contains("typeof ch !== \"number\"") && slice_js.contains("(ch | 0) !== ch"),
            "slice param sparse switch must include typeof + i32 guard:\n{slice_js}"
        );

        // 3. Negative: outside a loop, sparse switch must NOT be wrapped.
        let mut outside_body = vec![
            Stmt::Let("out".to_owned(), Some(Expr::Num(0.0))),
            Stmt::Let(
                "ch".to_owned(),
                Some(jsast::binary(
                    BinOp::BitAnd,
                    jsast::id("x"),
                    Expr::Num(255.0),
                )),
            ),
            mk_html_escape_switch(),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        lower_dense_ascii_luts(&mut outside_body);
        let outside_js =
            jsast::stmt_to_string(&jsast::function("esc_out", vec!["x".into()], outside_body));
        assert!(
            !outside_js.contains(">>>"),
            "sparse switch outside loop must not emit bitmask wrapper:\n{outside_js}"
        );

        // 4. Exhaustive Node verification including floats, strings, BigInt, undefined, and polluted-proto!
        let script = format!(
            "Object.prototype.undefined = 1; Object.prototype.NaN = 1;\n\
             {exact_js}\n{slice_js}\n\
             const exp = (v) => v === 34 ? 1 : v === 38 ? 2 : v === 39 ? 3 : v === 60 ? 4 : v === 62 ? 5 : 0;\n\
             for (let i = 0; i < 256; i++) {{\n\
               if (esc_exact(i) !== exp(i)) throw new Error('exact mismatch at ' + i);\n\
             }}\n\
             const vals = [0, 33, 34, 35, 38, 39, 40, 60, 61, 62, 63, 255, -1, 256, 34.5, NaN, undefined, null, '34', 34n];\n\
             for (let k = 0; k < vals.length; k++) {{\n\
               if (esc_slice(vals, k) !== exp(vals[k])) throw new Error('slice mismatch at ' + k);\n\
             }}\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
