//! Wrapping-Int32 loop-carried register demotion (`x + z >>> 0` -> `x + z | 0`).

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    any_local_expr_in_stmts, exact_i32, exact_u32, ident_member, math_member,
    visit_local_writes_stmts_with, FunctionSafetyScan, LocalWrite, WriteScanMode,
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
/// arrays and their copy aliases, proven integer TypedArrays, or MIR-known `&mut [u32; N]`/`[u32]`
/// parameters), and converts non-escaping bit32-only local `new Uint32Array(N)` allocations to
/// `new Int32Array(N)`.
///
/// Array indices and relational/equality comparisons are NEVER treated as bit-exact sinks so
/// V8 TurboFan keeps `Range(0, 2^32 - 1)` non-negativity proofs on index expressions.
pub(in super::super) fn demote_bitexact_u32_wraps(body: &mut [Stmt], params: &[String]) {
    let Some(mut cands) = collect_demote_candidates(body, params) else {
        return;
    };

    loop {
        let mut removed = false;
        PruneWalk {
            var_cands: &mut cands.var_cands,
            arr_cands: &mut cands.arr_cands,
            ta_cands: &cands.ta_cands,
            ta_vec_params: &cands.ta_vec_params,
            guarded_u32_cands: &mut cands.guarded_u32_cands,
            u32_to_i32_ta_cands: &mut cands.u32_to_i32_ta_cands,
            removed: &mut removed,
        }
        .visit_stmts(body);
        if !removed
            || (cands.var_cands.is_empty()
                && cands.arr_cands.is_empty()
                && cands.guarded_u32_cands.is_empty()
                && cands.u32_to_i32_ta_cands.is_empty())
        {
            break;
        }
    }
    if cands.var_cands.is_empty()
        && cands.arr_cands.is_empty()
        && cands.ta_cands.is_empty()
        && cands.ta_vec_params.is_empty()
        && cands.guarded_u32_cands.is_empty()
        && cands.u32_to_i32_ta_cands.is_empty()
    {
        return;
    }

    let mut demoted_guarded: HashSet<String> = HashSet::new();
    let mut demoted_var_ushr = false;
    DemoteRewriter {
        var_cands: &cands.var_cands,
        arr_cands: &cands.arr_cands,
        ta_cands: &cands.ta_cands,
        ta_vec_params: &cands.ta_vec_params,
        guarded_u32_cands: &cands.guarded_u32_cands,
        u32_to_i32_ta_cands: &cands.u32_to_i32_ta_cands,
        demoted_guarded: &mut demoted_guarded,
        demoted_var_ushr: &mut demoted_var_ushr,
    }
    .visit_stmts_mut(body);

    // When a bit32-only local had `>>> 0` demoted to signed `| 0`, any `Uint32Array` load
    // assigned into a bit32-only local (e.g. loop state initialized from `a[0]`) would otherwise
    // merge unsigned `Uint32` on loop entry with signed `Int32` on the back-edge, forcing V8
    // TurboFan to widen the loop Phi to Float64. Coerce such loads with `| 0` (free on ARM64/x64
    // and sound since every consumer of `var_cands` is strictly bit32-only).
    if demoted_var_ushr && !cands.u32_read_bufs.is_empty() {
        CoerceU32LoadsToI32 {
            var_cands: &cands.var_cands,
            u32_read_bufs: &cands.u32_read_bufs,
        }
        .visit_stmts_mut(body);
    }

    if !demoted_guarded.is_empty() {
        let mut guarded_sorted: Vec<String> = demoted_guarded.into_iter().collect();
        guarded_sorted.sort();
        insert_plain_array_u32_exit_guards(body, &guarded_sorted, &cands.all_idents);
    }
}

struct DemoteCandidates {
    var_cands: HashSet<String>,
    arr_cands: HashSet<String>,
    ta_cands: HashSet<String>,
    ta_vec_params: HashSet<String>,
    guarded_u32_cands: HashSet<String>,
    u32_to_i32_ta_cands: HashSet<String>,
    u32_read_bufs: HashSet<String>,
    all_idents: HashSet<String>,
}

#[derive(Clone)]
enum InitShape {
    DirectIntTa,
    DirectU32ConstLenTa,
    DirectArray,
    Alias(String),
    TaSubview(String),
    VecBufOf(String),
    FatBufOf(String),
    Other,
}

fn is_new_u32_const_len_ta(expr: &Expr, shadowed: &HashSet<&str>) -> bool {
    if shadowed.contains("Uint32Array") {
        return false;
    }
    matches!(
        expr,
        Expr::New(callee, args)
            if matches!(callee.as_ref(), Expr::Ident(c) if c == "Uint32Array")
                && args.len() == 1
                && exact_u32(&args[0]).is_some()
    )
}

fn classify_init_shape(rhs: &Expr, shadowed: &HashSet<&str>) -> InitShape {
    let is_int_ta = |c: &str| is_unshadowed_int_ta_ctor(c, shadowed);
    let is_plain_arr = |c: &str| c == "Array" && !shadowed.contains("Array");
    if is_new_u32_const_len_ta(rhs, shadowed) {
        return InitShape::DirectU32ConstLenTa;
    }
    if is_new_ctor(rhs, is_int_ta) || is_new_ctor_fill(rhs, is_int_ta) {
        return InitShape::DirectIntTa;
    }
    if let Some(src) = ta_subview_source(rhs) {
        return InitShape::TaSubview(src.to_owned());
    }
    if let Some(vec_id) = ident_member(rhs, "buf") {
        return InitShape::VecBufOf(vec_id.to_owned());
    }
    if let Some(fat_id) = ident_member(rhs, rcgjs_object::ptr::BUF) {
        return InitShape::FatBufOf(fat_id.to_owned());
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

fn collect_demote_candidates(body: &[Stmt], params: &[String]) -> Option<DemoteCandidates> {
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    let mut safety = FunctionSafetyScan::default();
    safety.visit_stmts(body);
    if safety.has_raw {
        return None;
    }

    let has_ushr_zero = any_local_expr_in_stmts(
        body,
        |expr| matches!(expr, Expr::Binary(BinOp::UShr, _, r) if exact_i32(r) == Some(0)),
    );
    let has_new_u32_ta = any_local_expr_in_stmts(body, |expr| {
        matches!(
            expr,
            Expr::New(callee, args)
                if matches!(callee.as_ref(), Expr::Ident(c) if c == "Uint32Array")
                    && args.len() == 1
                    && exact_u32(&args[0]).is_some()
        )
    });
    if !has_ushr_zero && !has_new_u32_ta {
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

    let mut all_idents: HashSet<String> = params.iter().cloned().collect();
    for s in body {
        jsast::visit_idents(s, &mut |id| {
            all_idents.insert(id.to_owned());
        });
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

    let (
        u32_slice_params,
        i32_slice_params,
        u32_fat_slice_params,
        i32_fat_slice_params,
        ta_i32_u32_vec_params,
    ) = super::super::function::with_current_lowering_facts(|f| {
        (
            f.u32_slice_params.clone(),
            f.i32_slice_params.clone(),
            f.u32_fat_slice_params.clone(),
            f.i32_fat_slice_params.clone(),
            f.ta_i32_u32_vec_params.clone(),
        )
    });

    let eligible: Vec<String> = decl_counts
        .into_iter()
        .filter_map(|(name, count)| {
            (count == 1 && !param_set.contains(name.as_str()) && !forbidden.contains(&name))
                .then_some(name)
        })
        .collect();

    let ta_vec_params: HashSet<String> = ta_i32_u32_vec_params
        .into_iter()
        .filter(|p| {
            param_set.contains(p.as_str()) && !forbidden.contains(p) && !writes.contains_key(p)
        })
        .collect();

    // Inductively identify proven integer TypedArray locals and MIR-known i32 slice/array params.
    let mut ta_cands: HashSet<String> = i32_slice_params
        .into_iter()
        .filter(|p| {
            param_set.contains(p.as_str()) && !forbidden.contains(p) && !writes.contains_key(p)
        })
        .collect();
    let i32_fat_params: HashSet<String> = i32_fat_slice_params
        .into_iter()
        .filter(|p| {
            param_set.contains(p.as_str()) && !forbidden.contains(p) && !writes.contains_key(p)
        })
        .collect();

    let mut u32_to_i32_ta_cands: HashSet<String> = HashSet::new();
    let can_convert_to_i32_ta = !shadowed_globals.contains("Int32Array");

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
                InitShape::DirectIntTa | InitShape::DirectU32ConstLenTa => true,
                InitShape::Alias(src) | InitShape::TaSubview(src) => ta_cands.contains(src),
                InitShape::VecBufOf(v) => ta_vec_params.contains(v),
                InitShape::FatBufOf(f) => i32_fat_params.contains(f),
                InitShape::DirectArray | InitShape::Other => false,
            });
            if all_ta {
                ta_cands.insert(name.clone());
                if can_convert_to_i32_ta
                    && shapes.len() == 1
                    && matches!(shapes[0], InitShape::DirectU32ConstLenTa)
                {
                    u32_to_i32_ta_cands.insert(name.clone());
                }
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    // MIR-known `&mut [u32; N]` / `&mut [u32]` params (and their local `.$b` extractions), which
    // may be backed by either `Uint32Array` or plain JS `Array` and therefore require both
    // bit32-only read verification and a cold `!ArrayBuffer.isView(p)` exit guard if demoted.
    // Skip guarded-write demotion when the function has many `return`/`throw` exits to avoid
    // duplicating exit normalization loops across dozens of cold `throw` sites, while always
    // recording `u32_read_bufs` so `Uint32Array` loads into demoted `var_cands` stay Int32.
    let mut u32_read_bufs: HashSet<String> = HashSet::new();
    for p in &u32_slice_params {
        if param_set.contains(p.as_str()) && !forbidden.contains(p) && !writes.contains_key(p) {
            u32_read_bufs.insert(p.clone());
        }
    }
    let u32_fat_params: HashSet<String> = u32_fat_slice_params
        .into_iter()
        .filter(|p| {
            param_set.contains(p.as_str()) && !forbidden.contains(p) && !writes.contains_key(p)
        })
        .collect();
    for name in &eligible {
        if let Some(shapes) = writes.get(name) {
            if shapes.len() == 1
                && matches!(&shapes[0], InitShape::FatBufOf(f) if u32_fat_params.contains(f))
            {
                u32_read_bufs.insert(name.clone());
            }
        }
    }

    let mut guarded_u32_cands: HashSet<String> = HashSet::new();
    if !shadowed_globals.contains("ArrayBuffer") && count_fn_exits(body) <= 4 {
        for p in &u32_read_bufs {
            if !ta_cands.contains(p) {
                guarded_u32_cands.insert(p.clone());
            }
        }
    }

    // Inductively identify local plain-array candidates (`[...]`, `new Array(...)`, and trivial
    // local copy chains like `aH = [j,p,q,...]; aF = aH; aE = aF;`).
    let mut arr_cands: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for name in &eligible {
            if ta_cands.contains(name)
                || arr_cands.contains(name)
                || guarded_u32_cands.contains(name)
            {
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
                _ => false,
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
        if !ta_cands.contains(&name)
            && !arr_cands.contains(&name)
            && !guarded_u32_cands.contains(&name)
        {
            var_cands.insert(name);
        }
    }
    (!var_cands.is_empty()
        || !arr_cands.is_empty()
        || !ta_cands.is_empty()
        || !ta_vec_params.is_empty()
        || !guarded_u32_cands.is_empty()
        || !u32_to_i32_ta_cands.is_empty())
    .then_some(DemoteCandidates {
        var_cands,
        arr_cands,
        ta_cands,
        ta_vec_params,
        guarded_u32_cands,
        u32_to_i32_ta_cands,
        u32_read_bufs,
        all_idents,
    })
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
    ta_vec_params: &'a HashSet<String>,
    guarded_u32_cands: &'a mut HashSet<String>,
    u32_to_i32_ta_cands: &'a mut HashSet<String>,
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

    fn drop_guarded(&mut self, name: &str) {
        if self.guarded_u32_cands.remove(name) {
            *self.removed = true;
        }
    }

    fn drop_u32_ta(&mut self, name: &str) {
        if self.u32_to_i32_ta_cands.remove(name) {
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
                    // Aliasing a `Uint32Array` prevents converting its constructor to `Int32Array`.
                    self.drop_u32_ta(src);
                    self.drop_u32_ta(name);
                    return;
                }
            }
            if let Expr::Call(_, args) = rhs {
                if let Some(src) = ta_subview_source(rhs) {
                    if self.ta_cands.contains(src) {
                        self.drop_u32_ta(src);
                        self.drop_u32_ta(name);
                        for a in args {
                            self.prune_expr(a, PruneCtx::NON_BIT32);
                        }
                        return;
                    }
                }
            }
            if ident_member(rhs, "buf").is_some_and(|v| self.ta_vec_params.contains(v)) {
                return;
            }
            self.drop_u32_ta(name);
            self.prune_expr(rhs, PruneCtx::NON_BIT32);
        } else if self.guarded_u32_cands.contains(name) {
            if ident_member(rhs, rcgjs_object::ptr::BUF).is_some() {
                return;
            }
            self.drop_guarded(name);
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
                self.drop_guarded(dst);
                self.drop_u32_ta(dst);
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
                if self.guarded_u32_cands.contains(arr) {
                    if ctx.val_discarded {
                        self.prune_expr(rhs, PruneCtx::BIT32);
                        return;
                    }
                    self.drop_guarded(arr);
                }
                if self.arr_cands.contains(arr) {
                    if ctx.val_discarded {
                        self.prune_expr(rhs, PruneCtx::BIT32);
                        return;
                    }
                    self.drop_arr(arr);
                }
            } else if ident_member(obj, "buf").is_some_and(|v| self.ta_vec_params.contains(v)) {
                let rhs_ctx = if ctx.val_discarded || ctx.bit32 {
                    PruneCtx::BIT32
                } else {
                    PruneCtx::NON_BIT32
                };
                self.prune_expr(rhs, rhs_ctx);
                return;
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
            self.drop_guarded(dst);
            self.drop_u32_ta(dst);
        }
        if let Expr::Index(obj, _) = lhs {
            if let Expr::Ident(arr) = obj.as_ref() {
                self.drop_arr(arr);
                self.drop_guarded(arr);
                self.drop_u32_ta(arr);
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
                self.drop_guarded(id);
                self.drop_u32_ta(id);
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
                    if self.guarded_u32_cands.contains(arr) {
                        if !ctx.bit32 {
                            self.drop_guarded(arr);
                        }
                        return;
                    }
                    if self.u32_to_i32_ta_cands.contains(arr) {
                        if !ctx.bit32 {
                            self.drop_u32_ta(arr);
                        }
                        return;
                    }
                }
                self.prune_expr(obj, PruneCtx::NON_BIT32);
            }
            Expr::Member(obj, prop) => {
                if prop == "length" {
                    if let Expr::Ident(arr) = obj.as_ref() {
                        if self.arr_cands.contains(arr)
                            || self.guarded_u32_cands.contains(arr)
                            || self.u32_to_i32_ta_cands.contains(arr)
                        {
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
            Expr::Raw(_)
                if !self.var_cands.is_empty()
                    || !self.arr_cands.is_empty()
                    || !self.guarded_u32_cands.is_empty()
                    || !self.u32_to_i32_ta_cands.is_empty() =>
            {
                self.var_cands.clear();
                self.arr_cands.clear();
                self.guarded_u32_cands.clear();
                self.u32_to_i32_ta_cands.clear();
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

fn demote_rhs(expr: &mut Expr) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => {
            if super::super::post_opt::is_already_i32_expr(l) {
                *expr = (**l).clone();
                true
            } else if !matches!(l.as_ref(), Expr::Binary(BinOp::UShr, _, _)) {
                *expr = Expr::Binary(BinOp::BitOr, l.clone(), Box::new(Expr::Num(0.0)));
                true
            } else {
                false
            }
        }
        Expr::Cond(_, t, f) => {
            let a = demote_rhs(t);
            let b = demote_rhs(f);
            a || b
        }
        Expr::Seq(items) => items.last_mut().is_some_and(demote_rhs),
        _ => false,
    }
}

struct DemoteRewriter<'a> {
    var_cands: &'a HashSet<String>,
    arr_cands: &'a HashSet<String>,
    ta_cands: &'a HashSet<String>,
    ta_vec_params: &'a HashSet<String>,
    guarded_u32_cands: &'a HashSet<String>,
    u32_to_i32_ta_cands: &'a HashSet<String>,
    demoted_guarded: &'a mut HashSet<String>,
    demoted_var_ushr: &'a mut bool,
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

    fn demote_target(&mut self, name: &str, rhs: &mut Expr) {
        if self.u32_to_i32_ta_cands.contains(name) {
            if let Expr::New(callee, _) = rhs {
                if let Expr::Ident(ctor) = callee.as_mut() {
                    if ctor == "Uint32Array" {
                        *ctor = "Int32Array".to_owned();
                    }
                }
            }
            return;
        }
        if self.var_cands.contains(name) {
            if demote_rhs(rhs) {
                *self.demoted_var_ushr = true;
            } else if let Some(u) = exact_u32(rhs) {
                if u >= 0x8000_0000 {
                    *rhs = Expr::Num(f64::from(u as i32));
                }
            }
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

    fn rhs_may_be_signed_i32(&self, expr: &Expr) -> bool {
        if matches!(expr, Expr::Binary(BinOp::UShr, _, r) if exact_i32(r) == Some(0)) {
            return false;
        }
        let mut hit = false;
        struct Scan<'a> {
            var_cands: &'a HashSet<String>,
            arr_cands: &'a HashSet<String>,
            u32_to_i32_ta_cands: &'a HashSet<String>,
            guarded_u32_cands: &'a HashSet<String>,
            hit: &'a mut bool,
        }
        impl Visit for Scan<'_> {
            fn visit_expr(&mut self, e: &Expr) {
                if *self.hit || matches!(e, Expr::Arrow(..)) {
                    return;
                }
                if let Expr::Ident(id) = e {
                    if self.var_cands.contains(id)
                        || self.arr_cands.contains(id)
                        || self.u32_to_i32_ta_cands.contains(id)
                        || self.guarded_u32_cands.contains(id)
                    {
                        *self.hit = true;
                        return;
                    }
                }
                jsast::walk_expr(self, e);
            }
        }
        Scan {
            var_cands: self.var_cands,
            arr_cands: self.arr_cands,
            u32_to_i32_ta_cands: self.u32_to_i32_ta_cands,
            guarded_u32_cands: self.guarded_u32_cands,
            hit: &mut hit,
        }
        .visit_expr(expr);
        hit
    }

    fn demote_assign(&mut self, lhs: &Expr, rhs: &mut Expr) {
        match lhs {
            Expr::Ident(dst) => self.demote_target(dst, rhs),
            Expr::Index(obj, _) => {
                if let Expr::Ident(arr) = obj.as_ref() {
                    if self.ta_cands.contains(arr) || self.arr_cands.contains(arr) {
                        demote_rhs(rhs);
                    } else if self.guarded_u32_cands.contains(arr) {
                        let demoted = demote_rhs(rhs);
                        if demoted || self.rhs_may_be_signed_i32(rhs) {
                            self.demoted_guarded.insert(arr.clone());
                        }
                    }
                } else if ident_member(obj, "buf").is_some_and(|v| self.ta_vec_params.contains(v)) {
                    demote_rhs(rhs);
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

struct CoerceU32LoadsToI32<'a> {
    var_cands: &'a HashSet<String>,
    u32_read_bufs: &'a HashSet<String>,
}

impl CoerceU32LoadsToI32<'_> {
    fn coerce_target(&self, name: &str, rhs: &mut Expr) {
        if !self.var_cands.contains(name) {
            return;
        }
        let is_u32_load = matches!(
            rhs,
            Expr::Index(obj, _)
                if matches!(obj.as_ref(), Expr::Ident(arr) if self.u32_read_bufs.contains(arr))
                    || matches!(
                        obj.as_ref(),
                        Expr::New(ctor, _) if matches!(ctor.as_ref(), Expr::Ident(c) if c == "Uint32Array")
                    )
        );
        if is_u32_load {
            let orig = std::mem::replace(rhs, Expr::Num(0.0));
            *rhs = Expr::Binary(BinOp::BitOr, Box::new(orig), Box::new(Expr::Num(0.0)));
        }
    }
}

impl VisitMut for CoerceU32LoadsToI32<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(dst) = lhs.as_ref() {
                    self.coerce_target(dst, rhs);
                }
            }
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items {
                    if let Expr::Assign(lhs, rhs) = item {
                        if let Expr::Ident(dst) = lhs.as_ref() {
                            self.coerce_target(dst, rhs);
                        }
                    }
                }
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => self.coerce_target(n, rhs),
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        self.coerce_target(n, rhs);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, _: &mut Expr) {}
}

/// Inserts a cold `!ArrayBuffer.isView(p)` normalization guard before every `return`/`throw` (and
/// implicit function exit) for each demoted `&mut [u32; N]`/`&mut [u32]` buffer `p`.
/// On `Uint32Array` (the hot path), `ArrayBuffer.isView(p)` is true and this compiles to a single
/// predicted not-taken branch; on a plain JS `Array`, negative `Int32` stores are normalized back
/// to unsigned `u32` before returning to the caller.
fn count_fn_exits(body: &[Stmt]) -> usize {
    struct ExitCounter(usize);
    impl Visit for ExitCounter {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Return(_) | Stmt::Throw(_) => {
                    self.0 += 1;
                }
                Stmt::FunctionDecl { .. } => {}
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _: &Expr) {}
    }
    let mut c = ExitCounter(0);
    c.visit_stmts(body);
    c.0
}

fn insert_plain_array_u32_exit_guards(
    body: &mut [Stmt],
    guarded_names: &[String],
    all_idents: &HashSet<String>,
) {
    let mut idx_var = "$ta".to_owned();
    let mut suffix = 1usize;
    while all_idents.contains(&idx_var) {
        idx_var = format!("$ta{suffix}");
        suffix += 1;
    }

    let build_guards = || -> Vec<Stmt> {
        guarded_names
            .iter()
            .map(|p| {
                let is_not_view = Expr::Unary(
                    UnOp::Not,
                    Box::new(jsast::method_call(
                        jsast::id("ArrayBuffer"),
                        "isView",
                        vec![jsast::id(p)],
                    )),
                );
                let cond = Expr::Binary(BinOp::And, Box::new(jsast::id(p)), Box::new(is_not_view));
                let elem = Expr::Index(Box::new(jsast::id(p)), Box::new(jsast::id(&idx_var)));
                let fix_elem = Stmt::If(
                    Expr::Binary(BinOp::Lt, Box::new(elem.clone()), Box::new(Expr::Num(0.0))),
                    vec![jsast::assign_stmt(
                        elem.clone(),
                        Expr::Binary(BinOp::UShr, Box::new(elem), Box::new(Expr::Num(0.0))),
                    )],
                    None,
                );
                let step = Stmt::ExprStmt(Expr::CompoundAssign(
                    jsast::CompoundOp::Add,
                    Box::new(jsast::id(&idx_var)),
                    Box::new(Expr::Num(1.0)),
                ));
                let loop_stmt = Stmt::While(
                    Expr::Binary(
                        BinOp::Lt,
                        Box::new(jsast::id(&idx_var)),
                        Box::new(jsast::member(jsast::id(p), "length")),
                    ),
                    vec![fix_elem, step],
                );
                Stmt::If(
                    cond,
                    vec![Stmt::Let(idx_var.clone(), Some(Expr::Num(0.0))), loop_stmt],
                    None,
                )
            })
            .collect()
    };

    struct ExitGuardInserter<F: Fn() -> Vec<Stmt>> {
        build_guards: F,
    }
    impl<F: Fn() -> Vec<Stmt>> VisitMut for ExitGuardInserter<F> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Return(_) | Stmt::Throw(_) => {
                    let orig = std::mem::replace(stmt, Stmt::Block(Vec::new()));
                    let mut block = (self.build_guards)();
                    block.push(orig);
                    *stmt = Stmt::Block(block);
                }
                _ => jsast::walk_stmt_mut(self, stmt),
            }
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }

    ExitGuardInserter {
        build_guards: &build_guards,
    }
    .visit_stmts_mut(body);

    // If control can fall off the end of the function without hitting `return`/`throw`, attach
    // the cold normalization guard after the final statement.
    let ends_with_exit = match body.last() {
        Some(Stmt::Return(_) | Stmt::Throw(_)) => true,
        Some(Stmt::Block(b)) => matches!(b.last(), Some(Stmt::Return(_) | Stmt::Throw(_))),
        _ => false,
    };
    if !ends_with_exit {
        if let Some(last) = body.last_mut() {
            let orig = std::mem::replace(last, Stmt::Block(Vec::new()));
            let mut block = vec![orig];
            block.extend(build_guards());
            *last = Stmt::Block(block);
        }
    }
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::lower::js::function::{with_lowering_facts, LoweringFacts};

    #[test]
    fn keccak_u32_param_demotes_writes_converts_local_ta_to_i32_and_guards_plain_arrays_in_node() {
        let mut body = vec![
            jsast::lets(vec![
                ("b".into(), None),
                ("t".into(), None),
                ("m".into(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("b"),
                jsast::new(jsast::id("Uint32Array"), vec![jsast::num(10.0)]),
            ),
            // V8 Guardrail #1: index `m = k + 1 >>> 0` MUST NOT be demoted to `| 0`!
            jsast::assign_stmt(
                jsast::id("m"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, jsast::id("k"), jsast::num(1.0)),
                    jsast::num(0.0),
                ),
            ),
            jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id("b")), Box::new(jsast::num(0.0))),
                jsast::binary(
                    BinOp::BitXor,
                    Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(0.0))),
                    Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::id("m"))),
                ),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(
                            BinOp::Shl,
                            Expr::Index(Box::new(jsast::id("b")), Box::new(jsast::num(0.0))),
                            jsast::num(1.0),
                        ),
                        jsast::binary(
                            BinOp::UShr,
                            Expr::Index(Box::new(jsast::id("b")), Box::new(jsast::num(0.0))),
                            jsast::num(31.0),
                        ),
                    ),
                    jsast::num(0.0),
                ),
            ),
            jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(0.0))),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::BitXor,
                        Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(0.0))),
                        jsast::id("t"),
                    ),
                    jsast::num(0.0),
                ),
            ),
            Stmt::Return(None),
        ];

        let mut facts = LoweringFacts::default();
        facts.u32_slice_params.insert("a".into());
        with_lowering_facts(facts, || {
            demote_bitexact_u32_wraps(&mut body, &["a".into(), "k".into()]);
        });

        let js = jsast::stmt_to_string(&jsast::function("kec", vec!["a".into(), "k".into()], body));
        assert!(
            js.contains("new Int32Array(10)"),
            "non-escaping bit32 local Uint32Array(10) should become Int32Array(10):\n{js}"
        );
        assert!(
            js.contains("a[0] = a[0] ^ t;"),
            "u32 slice param store should drop redundant >>> 0:\n{js}"
        );
        assert!(
            js.contains("m = k + 1 >>> 0"),
            "V8 Guardrail #1: array index >>> 0 must NEVER be demoted:\n{js}"
        );
        assert!(
            js.contains("!ArrayBuffer.isView(a)"),
            "plain-Array soundness exit guard must be emitted for demoted u32 slice param:\n{js}"
        );

        // Execute in Node on BOTH `Uint32Array` AND plain JS `Array` with high-bit u32 values.
        let script = format!(
            "{js}\n\
            const ta = new Uint32Array([0x80000001, 0x40000000]);\n\
            const pa = [0x80000001, 0x40000000];\n\
            kec(ta, 0);\n\
            kec(pa, 0);\n\
            if (ta[0] !== pa[0] || pa[0] < 0) throw new Error('mismatch: ta=' + ta[0] + ' pa=' + pa[0]);"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node check failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn u32_slice_loads_into_demoted_var_cands_are_coerced_to_i32_to_prevent_phi_widening() {
        let mut body = vec![
            jsast::lets(vec![("h".into(), None), ("t".into(), None)]),
            jsast::assign_stmt(
                jsast::id("h"),
                Expr::Index(Box::new(jsast::id("a")), Box::new(jsast::num(0.0))),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, jsast::id("h"), jsast::num(1.0)),
                    jsast::num(0.0),
                ),
            ),
            jsast::assign_stmt(jsast::id("h"), jsast::id("t")),
            Stmt::Return(Some(jsast::binary(
                BinOp::UShr,
                jsast::id("h"),
                jsast::num(0.0),
            ))),
        ];
        let mut facts = LoweringFacts::default();
        facts.u32_slice_params.insert("a".into());
        with_lowering_facts(facts, || {
            demote_bitexact_u32_wraps(&mut body, &["a".into()]);
        });
        let js = jsast::stmt_to_string(&jsast::function("f", vec!["a".into()], body));
        assert!(
            js.contains("h = a[0] | 0;"),
            "u32 slice load feeding demoted bit32 local must be coerced to Int32:\n{js}"
        );
        assert!(
            js.contains("t = h + 1 | 0;"),
            "bit32 add wrap should be demoted to | 0:\n{js}"
        );
    }
}
