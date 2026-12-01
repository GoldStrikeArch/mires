//! Wrapping-Int32 loop-carried register demotion (`x + z >>> 0` -> `x + z | 0`).

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    any_local_expr_in_stmts, exact_i32, math_member, visit_local_writes_stmts_with,
    FunctionSafetyScan, LocalWrite, WriteScanMode,
};

/// Integer TypedArray constructors whose element stores perform exact modulo-2^N bit truncation
/// (`ToUint32` / `ToInt32` / `ToUint16` / `ToInt16` / `ToUint8` / `ToInt8`), making signed
/// `Int32` and unsigned `Uint32` inputs bit-identical. Excludes `Float32Array`, `Float64Array`,
/// and `Uint8ClampedArray`.
const INT_TA_CTORS: [&str; 6] = [
    "Uint32Array",
    "Int32Array",
    "Uint16Array",
    "Int16Array",
    "Uint8Array",
    "Int8Array",
];

fn is_unshadowed_int_ta_ctor(name: &str, shadowed: &HashSet<&str>) -> bool {
    INT_TA_CTORS.contains(&name) && !shadowed.contains(name)
}

fn is_new_ctor(expr: &Expr, pred: impl Fn(&str) -> bool) -> bool {
    matches!(expr, Expr::New(callee, _) if matches!(callee.as_ref(), Expr::Ident(c) if pred(c)))
}

fn is_new_ctor_fill(expr: &Expr, pred: impl Fn(&str) -> bool) -> bool {
    matches!(
        expr,
        Expr::Call(callee, _)
            if matches!(
                callee.as_ref(),
                Expr::Member(obj, prop) if prop == "fill" && is_new_ctor(obj, &pred)
            )
    )
}

fn ta_subview_source(expr: &Expr) -> Option<&str> {
    let Expr::Call(callee, _) = expr else {
        return None;
    };
    let Expr::Member(obj, prop) = callee.as_ref() else {
        return None;
    };
    if !matches!(prop.as_str(), "subarray" | "slice") {
        return None;
    }
    match obj.as_ref() {
        Expr::Ident(src) => Some(src.as_str()),
        _ => None,
    }
}

/// Demotes `... >>> 0` to `... | 0` (or bare expression when already `Int32`) on declared locals
/// whose EVERY read across the function transitively feeds bit-exact 32-bit consumers (`|`, `&`,
/// `^`, `~`, `<<`, `>>`, `>>>`, `Math.imul`, `Math.clz32`, wrapping `+`/`-`, non-escaping local
/// arrays and their copy aliases like SHA-256's `aH = [j,p,q,x,k,r,s,y]; aF = aH; aE = aF;`, or
/// element stores into proven integer TypedArrays like `Uint32Array`/`Int32Array` in
/// `sha3$permute`).
///
/// Array indices and relational/equality comparisons are NEVER treated as bit-exact sinks so
/// V8 TurboFan keeps `Range(0, 2^32 - 1)` non-negativity proofs on index expressions.
pub(in super::super) fn demote_bitexact_u32_wraps(body: &mut [Stmt], params: &[String]) {
    let Some((mut var_cands, mut arr_cands, ta_cands)) = collect_demote_candidates(body, params)
    else {
        return;
    };

    loop {
        let mut removed = false;
        PruneWalk {
            var_cands: &mut var_cands,
            arr_cands: &mut arr_cands,
            ta_cands: &ta_cands,
            removed: &mut removed,
        }
        .visit_stmts(body);
        if !removed || (var_cands.is_empty() && arr_cands.is_empty()) {
            break;
        }
    }
    if var_cands.is_empty() && arr_cands.is_empty() && ta_cands.is_empty() {
        return;
    }

    DemoteRewriter {
        var_cands: &var_cands,
        arr_cands: &arr_cands,
        ta_cands: &ta_cands,
    }
    .visit_stmts_mut(body);
}

#[derive(Clone)]
enum InitShape {
    DirectIntTa,
    DirectArray,
    Alias(String),
    TaSubview(String),
    Other,
}

fn classify_init_shape(rhs: &Expr, shadowed: &HashSet<&str>) -> InitShape {
    let is_int_ta = |c: &str| is_unshadowed_int_ta_ctor(c, shadowed);
    let is_plain_arr = |c: &str| c == "Array" && !shadowed.contains("Array");
    if is_new_ctor(rhs, is_int_ta) || is_new_ctor_fill(rhs, is_int_ta) {
        return InitShape::DirectIntTa;
    }
    if let Some(src) = ta_subview_source(rhs) {
        return InitShape::TaSubview(src.to_owned());
    }
    if matches!(rhs, Expr::Array(_))
        || is_new_ctor(rhs, is_plain_arr)
        || is_new_ctor_fill(rhs, is_plain_arr)
    {
        return InitShape::DirectArray;
    }
    if let Expr::Ident(src) = rhs {
        return InitShape::Alias(src.clone());
    }
    InitShape::Other
}

fn collect_demote_candidates(
    body: &[Stmt],
    params: &[String],
) -> Option<(HashSet<String>, HashSet<String>, HashSet<String>)> {
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    let mut safety = FunctionSafetyScan::default();
    safety.visit_stmts(body);
    if safety.has_raw || safety.decl_counts.is_empty() {
        return None;
    }

    let has_ushr_zero = any_local_expr_in_stmts(
        body,
        |expr| matches!(expr, Expr::Binary(BinOp::UShr, _, r) if exact_i32(r) == Some(0)),
    );
    if !has_ushr_zero {
        return None;
    }

    let FunctionSafetyScan {
        decl_counts,
        declared,
        disqualified: forbidden,
        ..
    } = safety;

    let mut shadowed_globals: HashSet<&str> = param_set.clone();
    for d in &declared {
        shadowed_globals.insert(d.as_str());
    }
    for f in &forbidden {
        shadowed_globals.insert(f.as_str());
    }

    let mut writes: HashMap<String, Vec<InitShape>> = HashMap::new();
    visit_local_writes_stmts_with(
        body,
        WriteScanMode::LOCAL_ONLY,
        |name, kind, _ctx| match kind {
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                writes
                    .entry(name.to_owned())
                    .or_default()
                    .push(classify_init_shape(rhs, &shadowed_globals));
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                writes
                    .entry(name.to_owned())
                    .or_default()
                    .push(InitShape::Other);
            }
            LocalWrite::LetUninit => {}
        },
    );

    let eligible: Vec<String> = decl_counts
        .into_iter()
        .filter_map(|(name, count)| {
            (count == 1 && !param_set.contains(name.as_str()) && !forbidden.contains(&name))
                .then_some(name)
        })
        .collect();

    // Inductively identify proven integer TypedArray locals (`new Uint32Array(...)`, copy aliases,
    // and `.subarray`/`.slice` views of proven integer TypedArrays).
    let mut ta_cands: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for name in &eligible {
            if ta_cands.contains(name) {
                continue;
            }
            let Some(shapes) = writes.get(name) else {
                continue;
            };
            if shapes.is_empty() {
                continue;
            }
            let all_ta = shapes.iter().all(|s| match s {
                InitShape::DirectIntTa => true,
                InitShape::Alias(src) | InitShape::TaSubview(src) => ta_cands.contains(src),
                InitShape::DirectArray | InitShape::Other => false,
            });
            if all_ta {
                ta_cands.insert(name.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    // Inductively identify local plain-array candidates (`[...]`, `new Array(...)`, and trivial
    // local copy chains like `aH = [j,p,q,...]; aF = aH; aE = aF;`).
    let mut arr_cands: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for name in &eligible {
            if ta_cands.contains(name) || arr_cands.contains(name) {
                continue;
            }
            let Some(shapes) = writes.get(name) else {
                continue;
            };
            if shapes.is_empty() {
                continue;
            }
            let all_arr = shapes.iter().all(|s| match s {
                InitShape::DirectArray => true,
                InitShape::Alias(src) => arr_cands.contains(src),
                InitShape::DirectIntTa | InitShape::TaSubview(_) | InitShape::Other => false,
            });
            if all_arr {
                arr_cands.insert(name.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let mut var_cands: HashSet<String> = HashSet::new();
    for name in eligible {
        if !ta_cands.contains(&name) && !arr_cands.contains(&name) {
            var_cands.insert(name);
        }
    }
    (!var_cands.is_empty() || !arr_cands.is_empty() || !ta_cands.is_empty())
        .then_some((var_cands, arr_cands, ta_cands))
}

fn is_safe_int_add_sub_operand(e: &Expr) -> bool {
    match e {
        Expr::Ident(_) | Expr::Member(_, _) | Expr::Index(_, _) => true,
        Expr::Num(n) => {
            n.is_finite()
                && n.fract() == 0.0
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(u32::MAX)
        }
        Expr::RawNum(s) => s
            .parse::<i64>()
            .ok()
            .is_some_and(|v| v >= i64::from(i32::MIN) && v <= i64::from(u32::MAX)),
        Expr::Unary(UnOp::BitNot | UnOp::Neg, inner) => is_safe_int_add_sub_operand(inner),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_safe_int_add_sub_operand(l) && is_safe_int_add_sub_operand(r)
        }
        Expr::Call(callee, _) => matches!(math_member(callee), Some("imul" | "clz32")),
        Expr::Cond(_, t, f) => is_safe_int_add_sub_operand(t) && is_safe_int_add_sub_operand(f),
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct PruneCtx {
    bit32: bool,
    add_depth: u8,
    val_discarded: bool,
}

impl PruneCtx {
    const NON_BIT32: Self = Self {
        bit32: false,
        add_depth: 0,
        val_discarded: false,
    };
    const BIT32: Self = Self {
        bit32: true,
        add_depth: 0,
        val_discarded: false,
    };
    const DISCARDED: Self = Self {
        bit32: false,
        add_depth: 0,
        val_discarded: true,
    };

    fn next_add(self) -> Self {
        Self {
            bit32: true,
            add_depth: self.add_depth + 1,
            val_discarded: false,
        }
    }

    fn value_used(self) -> Self {
        Self {
            val_discarded: false,
            ..self
        }
    }
}

struct PruneWalk<'a> {
    var_cands: &'a mut HashSet<String>,
    arr_cands: &'a mut HashSet<String>,
    ta_cands: &'a HashSet<String>,
    removed: &'a mut bool,
}

impl PruneWalk<'_> {
    fn drop_var(&mut self, name: &str) {
        if self.var_cands.remove(name) {
            *self.removed = true;
        }
    }

    fn drop_arr(&mut self, name: &str) {
        if self.arr_cands.remove(name) {
            *self.removed = true;
        }
    }

    fn prune_ctor_or_fill(&mut self, rhs: &Expr) -> bool {
        if let Expr::New(_, args) = rhs {
            for a in args {
                self.prune_expr(a, PruneCtx::NON_BIT32);
            }
            return true;
        }
        if let Expr::Call(callee, fill_args) = rhs {
            if let Expr::Member(obj, prop) = callee.as_ref() {
                if prop == "fill" {
                    if let Expr::New(_, new_args) = obj.as_ref() {
                        for a in new_args {
                            self.prune_expr(a, PruneCtx::NON_BIT32);
                        }
                        if let Some((val, range_args)) = fill_args.split_first() {
                            self.prune_expr(val, PruneCtx::BIT32);
                            for r in range_args {
                                self.prune_expr(r, PruneCtx::NON_BIT32);
                            }
                        }
                        return true;
                    }
                }
            }
        }
        false
    }

    fn prune_binding(&mut self, name: &str, rhs: &Expr) {
        if self.var_cands.contains(name) {
            self.prune_expr(rhs, PruneCtx::BIT32);
        } else if self.ta_cands.contains(name) {
            if self.prune_ctor_or_fill(rhs) {
                return;
            }
            if let Expr::Ident(src) = rhs {
                if self.ta_cands.contains(src) {
                    return;
                }
            }
            if let Expr::Call(callee, args) = rhs {
                if ta_subview_source(rhs).is_some_and(|src| self.ta_cands.contains(src)) {
                    let _ = callee;
                    for a in args {
                        self.prune_expr(a, PruneCtx::NON_BIT32);
                    }
                    return;
                }
            }
            self.prune_expr(rhs, PruneCtx::NON_BIT32);
        } else if self.arr_cands.contains(name) {
            if let Expr::Array(items) = rhs {
                for item in items {
                    self.prune_expr(item, PruneCtx::BIT32);
                }
            } else if self.prune_ctor_or_fill(rhs) {
                // `new Array(n)` or `new Array(n).fill(v)` stays an array candidate.
            } else if matches!(rhs, Expr::Ident(src) if self.arr_cands.contains(src)) {
                // Trivial copy alias (`aF = aH; aE = aF;`) keeps both array candidates alive.
            } else {
                self.drop_arr(name);
                self.prune_expr(rhs, PruneCtx::NON_BIT32);
            }
        } else {
            self.prune_expr(rhs, PruneCtx::NON_BIT32);
        }
    }

    fn prune_assign(&mut self, lhs: &Expr, rhs: &Expr, ctx: PruneCtx) {
        if let Expr::Ident(dst) = lhs {
            if !ctx.val_discarded {
                self.drop_arr(dst);
                if !ctx.bit32 {
                    self.drop_var(dst);
                }
            }
            self.prune_binding(dst, rhs);
        } else if let Expr::Index(obj, idx) = lhs {
            // Index expressions are ALWAYS non-bit32 (V8 Typer needs `>>> 0` non-negativity).
            self.prune_expr(idx, PruneCtx::NON_BIT32);
            if let Expr::Ident(arr) = obj.as_ref() {
                if self.ta_cands.contains(arr) {
                    let rhs_ctx = if ctx.val_discarded || ctx.bit32 {
                        PruneCtx::BIT32
                    } else {
                        PruneCtx::NON_BIT32
                    };
                    self.prune_expr(rhs, rhs_ctx);
                    return;
                }
                if self.arr_cands.contains(arr) {
                    if ctx.val_discarded {
                        self.prune_expr(rhs, PruneCtx::BIT32);
                        return;
                    }
                    self.drop_arr(arr);
                }
            }
            self.prune_expr(obj, PruneCtx::NON_BIT32);
            self.prune_expr(rhs, PruneCtx::NON_BIT32);
        } else {
            self.prune_expr(lhs, PruneCtx::NON_BIT32);
            self.prune_expr(rhs, PruneCtx::NON_BIT32);
        }
    }

    fn prune_compound_assign(&mut self, lhs: &Expr, rhs: &Expr) {
        if let Expr::Ident(dst) = lhs {
            self.drop_var(dst);
            self.drop_arr(dst);
        }
        if let Expr::Index(obj, _) = lhs {
            if let Expr::Ident(arr) = obj.as_ref() {
                self.drop_arr(arr);
            }
        }
        self.prune_expr(lhs, PruneCtx::NON_BIT32);
        self.prune_expr(rhs, PruneCtx::NON_BIT32);
    }

    fn prune_seq(&mut self, items: &[Expr], ctx: PruneCtx) {
        let last_idx = items.len().saturating_sub(1);
        for (idx, item) in items.iter().enumerate() {
            let item_ctx = if idx == last_idx && !ctx.val_discarded {
                ctx
            } else {
                PruneCtx::DISCARDED
            };
            self.prune_expr(item, item_ctx);
        }
    }

    fn prune_expr(&mut self, e: &Expr, ctx: PruneCtx) {
        match e {
            Expr::Ident(id) => {
                self.drop_arr(id);
                if !ctx.bit32 {
                    self.drop_var(id);
                }
            }
            Expr::Index(obj, idx) => {
                self.prune_expr(idx, PruneCtx::NON_BIT32);
                if let Expr::Ident(arr) = obj.as_ref() {
                    if self.arr_cands.contains(arr) {
                        if !ctx.bit32 {
                            self.drop_arr(arr);
                        }
                        return;
                    }
                }
                self.prune_expr(obj, PruneCtx::NON_BIT32);
            }
            Expr::Member(obj, prop) => {
                if prop == "length" {
                    if let Expr::Ident(arr) = obj.as_ref() {
                        if self.arr_cands.contains(arr) {
                            return;
                        }
                    }
                }
                self.prune_expr(obj, PruneCtx::NON_BIT32);
            }
            Expr::Binary(op, l, r) => match op {
                BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr => {
                    self.prune_expr(l, PruneCtx::BIT32);
                    self.prune_expr(r, PruneCtx::BIT32);
                }
                BinOp::Add | BinOp::Sub
                    if ctx.bit32
                        && ctx.add_depth < 8
                        && is_safe_int_add_sub_operand(l)
                        && is_safe_int_add_sub_operand(r) =>
                {
                    let next = ctx.next_add();
                    self.prune_expr(l, next);
                    self.prune_expr(r, next);
                }
                _ => {
                    self.prune_expr(l, PruneCtx::NON_BIT32);
                    self.prune_expr(r, PruneCtx::NON_BIT32);
                }
            },
            Expr::Unary(op, inner) => match op {
                UnOp::BitNot => self.prune_expr(inner, PruneCtx::BIT32),
                UnOp::Neg
                    if ctx.bit32 && ctx.add_depth < 8 && is_safe_int_add_sub_operand(inner) =>
                {
                    self.prune_expr(inner, ctx.next_add());
                }
                _ => self.prune_expr(inner, PruneCtx::NON_BIT32),
            },
            Expr::Call(callee, args) => {
                let is_bit32_math = matches!(
                    (math_member(callee), args.len()),
                    (Some("imul"), 2) | (Some("clz32"), 1)
                );
                if is_bit32_math {
                    for a in args {
                        self.prune_expr(a, PruneCtx::BIT32);
                    }
                } else {
                    self.prune_expr(callee, PruneCtx::NON_BIT32);
                    for a in args {
                        self.prune_expr(a, PruneCtx::NON_BIT32);
                    }
                }
            }
            Expr::New(callee, args) => {
                self.prune_expr(callee, PruneCtx::NON_BIT32);
                for a in args {
                    self.prune_expr(a, PruneCtx::NON_BIT32);
                }
            }
            Expr::Cond(c, t, f) => {
                self.prune_expr(c, PruneCtx::NON_BIT32);
                let branch_ctx = ctx.value_used();
                self.prune_expr(t, branch_ctx);
                self.prune_expr(f, branch_ctx);
            }
            Expr::Assign(lhs, rhs) => self.prune_assign(lhs, rhs, ctx),
            Expr::CompoundAssign(_, lhs, rhs) => self.prune_compound_assign(lhs, rhs),
            Expr::Array(items) => {
                for item in items {
                    self.prune_expr(item, PruneCtx::NON_BIT32);
                }
            }
            Expr::Seq(items) => self.prune_seq(items, ctx),
            Expr::Object(entries) => {
                for (_, v) in entries {
                    self.prune_expr(v, PruneCtx::NON_BIT32);
                }
            }
            Expr::Raw(_) if !self.var_cands.is_empty() || !self.arr_cands.is_empty() => {
                self.var_cands.clear();
                self.arr_cands.clear();
                *self.removed = true;
            }
            _ => {}
        }
    }
}

impl Visit for PruneWalk<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ExprStmt(e) => self.prune_expr(e, PruneCtx::DISCARDED),
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => self.prune_binding(n, rhs),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        self.prune_binding(n, rhs);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        self.prune_expr(expr, PruneCtx::NON_BIT32);
    }
}

fn demote_rhs(expr: &mut Expr) {
    match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => {
            if super::super::post_opt::is_already_i32_expr(l) {
                *expr = (**l).clone();
            } else if !matches!(l.as_ref(), Expr::Binary(BinOp::UShr, _, _)) {
                *expr = Expr::Binary(BinOp::BitOr, l.clone(), Box::new(Expr::Num(0.0)));
            }
        }
        Expr::Cond(_, t, f) => {
            demote_rhs(t);
            demote_rhs(f);
        }
        Expr::Seq(items) => {
            if let Some(last) = items.last_mut() {
                demote_rhs(last);
            }
        }
        _ => {}
    }
}

struct DemoteRewriter<'a> {
    var_cands: &'a HashSet<String>,
    arr_cands: &'a HashSet<String>,
    ta_cands: &'a HashSet<String>,
}

impl DemoteRewriter<'_> {
    fn demote_fill_arg(rhs: &mut Expr) {
        if let Expr::Call(callee, args) = rhs {
            if matches!(
                callee.as_ref(),
                Expr::Member(obj, prop) if prop == "fill" && matches!(obj.as_ref(), Expr::New(..))
            ) {
                if let Some(first) = args.first_mut() {
                    demote_rhs(first);
                }
            }
        }
    }

    fn demote_target(&self, name: &str, rhs: &mut Expr) {
        if self.var_cands.contains(name) {
            demote_rhs(rhs);
        } else if self.arr_cands.contains(name) {
            if let Expr::Array(items) = rhs {
                for it in items {
                    demote_rhs(it);
                }
            } else {
                Self::demote_fill_arg(rhs);
            }
        } else if self.ta_cands.contains(name) {
            Self::demote_fill_arg(rhs);
        }
    }

    fn demote_assign(&self, lhs: &Expr, rhs: &mut Expr) {
        match lhs {
            Expr::Ident(dst) => self.demote_target(dst, rhs),
            Expr::Index(obj, _) => {
                if let Expr::Ident(arr) = obj.as_ref() {
                    if self.ta_cands.contains(arr) || self.arr_cands.contains(arr) {
                        demote_rhs(rhs);
                    }
                }
            }
            _ => {}
        }
    }
}

impl VisitMut for DemoteRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => self.demote_assign(lhs, rhs),
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(lhs, rhs) = item {
                        self.demote_assign(lhs, rhs);
                    }
                }
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => self.demote_target(n, rhs),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        self.demote_target(n, rhs);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, _: &mut Expr) {}
}
