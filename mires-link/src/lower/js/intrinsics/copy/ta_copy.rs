//! Tier-A TypedArray and byte-array inline copy fast paths.

use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::{ast_util::TA_COPY_LOOP_MAX, shim_call, value, JsCx, Res};
use super::super::{Intrinsic, Outcome};
use super::fresh_array::{
    build_direct_array_stores, capture_nondroppable_elems, extract_fresh_array_literal,
    extract_ssa_fresh_array_elems,
};
use super::slot_analysis::{is_plain_unscaled_slot_val, unwrap_ident_offset_slot};

impl Intrinsic<'_, '_> {
    /// Whether a non-volatile `copy` / `copy_nonoverlapping` on numeric scalar `pointee`
    /// can emit an inline Tier-A same-type `TypedArray` fast path (avoiding `{ buf, off }` slot
    /// allocations and `$rt_copy` / `$rt_copy_nonoverlapping` dispatch on small copies).
    pub(super) fn can_inline_ta_copy(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        let src_w = self.cx.ptr_world_of_val(self.args.get(source).copied());
        let dst_w = self.cx.ptr_world_of_val(self.args.get(target).copied());
        if src_w.is_world2_linear()
            || dst_w.is_world2_linear()
            || src_w.needs_w2_guard()
            || dst_w.needs_w2_guard()
        {
            return false;
        }
        let table = self.cx.table;
        let heap = self.cx.heap();
        if !(heap.has_typed_heap()
            && !self.cx.plans.byte_views.raw_byte_derefs()
            && self.cx.plans.byte_views.elide_scale_scalar())
        {
            return false;
        }
        if table.is_zst(pointee)
            || table.needs_clone(pointee)
            || !value::is_slot_pointee(table, pointee)
        {
            return false;
        }
        if crate::analysis::heap::peeled_typed_array_kind(table, self.cx.interns, pointee).is_none()
        {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        if !(table.pointer_form(src_ty) == Some(mires_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(mires_object::jir::types::PointerForm::Slot))
        {
            return false;
        }
        if self.cx.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize)
            && self.constant_u32(2) != Some(0)
            && !self.can_elide_ta_copy_fallback(source, target, pointee)
        {
            return false;
        }
        true
    }

    /// Strict fail-closed check: returns `true` iff both endpoints are provably plain unscaled
    /// numeric scalar slots of exact `pointee` under unregistered Tier-A typed heap (no `_blk`
    /// registration, no raw allocator, no raw byte derefs, and no scalar byte-view proxies), so
    /// `inline_ta_copy_nonoverlapping` can omit the `__rt.copy_nonoverlapping` fallback entirely.
    fn can_elide_ta_copy_fallback(&self, source: usize, target: usize, pointee: TypeId) -> bool {
        let heap = self.cx.heap();
        if !(heap.has_typed_heap()
            && !heap.is_blk_registered_typed_heap()
            && !heap.raw_alloc_reachable()
            && !self.cx.plans.byte_views.raw_byte_derefs()
            && self.cx.plans.byte_views.elide_scale_scalar())
        {
            return false;
        }
        let Some(count_val) = self.args.get(2).copied() else {
            return false;
        };
        let dst_ok = self
            .args
            .get(target)
            .copied()
            .is_some_and(|v| is_plain_unscaled_slot_val(self.cx, v, count_val, pointee, true));
        let src_ok = self
            .args
            .get(source)
            .copied()
            .is_some_and(|v| is_plain_unscaled_slot_val(self.cx, v, count_val, pointee, true));
        dst_ok && src_ok
    }

    pub(super) fn inline_ta_copy(
        &mut self,
        source: usize,
        target: usize,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        overlapping: bool,
    ) -> Res<Outcome> {
        let const_count = self.constant_u32(2);
        if const_count == Some(0) {
            return Ok(Outcome::Done(Vec::new()));
        }
        let count = self.arg(2)?;
        let count_val = self.args.get(2).copied();
        let dst_exact_plain = self
            .args
            .get(target)
            .copied()
            .zip(count_val)
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, true));
        let src_exact_plain = self
            .args
            .get(source)
            .copied()
            .zip(count_val)
            .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, true));
        let dst_is_plain = dst_exact_plain
            || self
                .args
                .get(target)
                .copied()
                .zip(count_val)
                .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, false));
        let src_is_plain = src_exact_plain
            || self
                .args
                .get(source)
                .copied()
                .zip(count_val)
                .is_some_and(|(v, c)| is_plain_unscaled_slot_val(self.cx, v, c, pointee, false));
        let mut body = Vec::new();
        let (db, doff, dst_fallback, dst_scale_guard) =
            extract_ta_copy_slot(self.cx, dst, dst_is_plain, &mut body);
        let n = if is_ta_copy_atom(&count) {
            count
        } else {
            self.temp(count)
        };

        let heap = self.cx.heap();
        let needs_blk_check = heap.is_blk_registered_typed_heap() || heap.raw_alloc_reachable();
        let elide_fallback_env = heap.has_typed_heap()
            && !needs_blk_check
            && !self.cx.plans.byte_views.raw_byte_derefs()
            && self.cx.plans.byte_views.elide_scale_scalar();
        let is_byte_scalar = value::size_of(self.cx.table, pointee) == Some(1);

        let fresh_elems = if !overlapping {
            if let Some(c) = const_count.filter(|&c| c <= 8) {
                let signed_byte = matches!(
                    value::kind(self.cx.table, self.cx.table.peeled(pointee)),
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    })
                );
                let byte_signed = is_byte_scalar.then_some(signed_byte);
                extract_fresh_array_literal(&src, c, byte_signed)
                    .or_else(|| {
                        self.take_prelude_fresh_array_elems(&src, &dst_fallback, &n, c, byte_signed)
                    })
                    .or_else(|| {
                        is_byte_scalar
                            .then(|| {
                                self.args.get(source).and_then(|&sv| {
                                    extract_ssa_fresh_array_elems(
                                        self.cx,
                                        self.args,
                                        sv,
                                        &src,
                                        c,
                                        signed_byte,
                                        &mut body,
                                    )
                                })
                            })
                            .flatten()
                    })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(elems) = fresh_elems {
            let direct_elide = elide_fallback_env
                && dst_exact_plain
                && src_exact_plain
                && dst_scale_guard.is_none();
            emit_fresh_ta_copy_stores(
                self.cx,
                FreshTaStorePlan {
                    db: &db,
                    doff: &doff,
                    dst_fallback,
                    dst_scale_guard,
                    n,
                    direct_elide,
                    needs_blk_check,
                    is_byte_scalar,
                },
                elems,
                &mut body,
            );
            return Ok(Outcome::Done(body));
        }

        let (sb, soff, src_fallback, src_scale_guard) =
            extract_ta_copy_slot(self.cx, src, src_is_plain, &mut body);
        let bufs = CopyBufs {
            db: &db,
            doff: &doff,
            sb: &sb,
            soff: &soff,
            n: &n,
            overlapping,
        };
        let elide_fallback = elide_fallback_env
            && dst_exact_plain
            && src_exact_plain
            && dst_scale_guard.is_none()
            && src_scale_guard.is_none();

        if elide_fallback {
            let is_size = self.cx.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize);
            emit_elided_ta_copy(self.cx, &bufs, const_count, is_size, &mut body);
        } else {
            emit_guarded_ta_copy(
                self.cx,
                &bufs,
                GuardedTaCopyPlan {
                    const_count,
                    dst_fallback,
                    src_fallback,
                    dst_scale_guard,
                    src_scale_guard,
                    needs_blk_check,
                    is_byte_scalar,
                },
                &mut body,
            );
        }

        if const_count.is_some() {
            Ok(Outcome::Done(body))
        } else {
            Ok(Outcome::Done(vec![jsast::if_(
                jsast::binary(BinOp::Gt, n, jsast::num(0)),
                body,
            )]))
        }
    }
}

pub(super) struct CopyBufs<'a> {
    pub(super) db: &'a Expr,
    pub(super) doff: &'a Expr,
    pub(super) sb: &'a Expr,
    pub(super) soff: &'a Expr,
    pub(super) n: &'a Expr,
    pub(super) overlapping: bool,
}

impl CopyBufs<'_> {
    pub(super) fn build_unrolled(&self, cx: &mut JsCx<'_>, c: u32) -> Vec<Stmt> {
        if !self.overlapping {
            return (0..c)
                .map(|k| {
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(self.db.clone(), add_const_off(self.doff, k)),
                        jsast::index(self.sb.clone(), add_const_off(self.soff, k)),
                    )
                })
                .collect();
        }
        // Overlapping small copy (`slice::copy_within` etc.): read every source element into
        // temps before writing any destination slot so arbitrary forward/backward overlap and
        // aliased `ArrayBuffer` views produce exact `memmove` semantics.
        let mut stmts = Vec::with_capacity((c as usize) * 2);
        let mut temps = Vec::with_capacity(c as usize);
        for k in 0..c {
            let (bind, val) = cx.temp(jsast::index(self.sb.clone(), add_const_off(self.soff, k)));
            stmts.push(bind);
            temps.push(val);
        }
        for (k, val) in temps.into_iter().enumerate() {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(self.db.clone(), add_const_off(self.doff, k as u32)),
                val,
            ));
        }
        stmts
    }

    pub(super) fn build_loop(&self, cx: &mut JsCx<'_>) -> Vec<Stmt> {
        build_copy_loop(
            cx,
            self.db,
            self.doff,
            self.sb,
            self.soff,
            self.n,
            self.overlapping,
        )
    }

    fn build_ta_bulk_set(&self) -> Stmt {
        let end = if is_zero_expr(self.soff) {
            self.n.clone()
        } else {
            jsast::binary(BinOp::Add, self.soff.clone(), self.n.clone())
        };
        let copy_within = jsast::expr_stmt(jsast::method_call(
            self.db.clone(),
            "copyWithin",
            vec![self.doff.clone(), self.soff.clone(), end.clone()],
        ));
        let sub = jsast::method_call(self.sb.clone(), "subarray", vec![self.soff.clone(), end]);
        let src_view = if is_zero_expr(self.soff) {
            jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    self.n.clone(),
                    jsast::member(self.sb.clone(), "length"),
                ),
                self.sb.clone(),
                sub,
            )
        } else {
            sub
        };
        let set_stmt = jsast::expr_stmt(jsast::method_call(
            self.db.clone(),
            "set",
            vec![src_view, self.doff.clone()],
        ));
        jsast::if_else(
            jsast::binary(BinOp::StrictEq, self.db.clone(), self.sb.clone()),
            vec![copy_within],
            vec![set_stmt],
        )
    }
}

struct FreshTaStorePlan<'a> {
    db: &'a Expr,
    doff: &'a Expr,
    dst_fallback: Expr,
    dst_scale_guard: Option<Expr>,
    n: Expr,
    direct_elide: bool,
    needs_blk_check: bool,
    is_byte_scalar: bool,
}

fn emit_fresh_ta_copy_stores(
    cx: &mut JsCx<'_>,
    plan: FreshTaStorePlan<'_>,
    elems: Vec<Expr>,
    body: &mut Vec<Stmt>,
) {
    let elems = capture_nondroppable_elems(cx, elems, body);
    if plan.direct_elide {
        body.extend(build_direct_array_stores(cx, plan.db, plan.doff, &elems));
        return;
    }
    let db_blk = if plan.needs_blk_check {
        let (db_blk_bind, db_blk) = cx.temp(shim_call(ShimHelper::BlkGet, vec![plan.db.clone()]));
        body.push(db_blk_bind);
        Some(db_blk)
    } else {
        None
    };
    let fast_cond =
        build_ta_copy_dst_only_cond(plan.db, plan.dst_scale_guard.clone(), db_blk.as_ref(), true);
    let fast_branch = build_direct_array_stores(cx, plan.db, plan.doff, &elems);
    let fallback_branch = vec![jsast::expr_stmt(shim_call(
        ShimHelper::CopyNonoverlapping,
        vec![
            plan.dst_fallback,
            ptr::slot(jsast::array(elems.clone()), jsast::num(0)),
            plan.n,
        ],
    ))];
    let else_branch = if plan.is_byte_scalar {
        let plain_cond =
            build_ta_copy_dst_only_cond(plan.db, plan.dst_scale_guard, db_blk.as_ref(), false);
        let plain_branch = build_direct_array_stores(cx, plan.db, plan.doff, &elems);
        vec![jsast::if_else(plain_cond, plain_branch, fallback_branch)]
    } else {
        fallback_branch
    };
    body.push(jsast::if_else(fast_cond, fast_branch, else_branch));
}

struct GuardedTaCopyPlan {
    const_count: Option<u32>,
    dst_fallback: Expr,
    src_fallback: Expr,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    needs_blk_check: bool,
    is_byte_scalar: bool,
}

fn emit_guarded_ta_copy(
    cx: &mut JsCx<'_>,
    bufs: &CopyBufs<'_>,
    plan: GuardedTaCopyPlan,
    body: &mut Vec<Stmt>,
) {
    let fallback_helper = if bufs.overlapping {
        ShimHelper::Copy
    } else {
        ShimHelper::CopyNonoverlapping
    };
    let blk_guards = if plan.needs_blk_check {
        let (db_blk_bind, db_blk) = cx.temp(shim_call(ShimHelper::BlkGet, vec![bufs.db.clone()]));
        let (sb_blk_bind, sb_blk) = cx.temp(shim_call(ShimHelper::BlkGet, vec![bufs.sb.clone()]));
        body.push(db_blk_bind);
        body.push(sb_blk_bind);
        Some((db_blk, sb_blk))
    } else {
        None
    };

    let fast_cond = build_ta_copy_fast_cond(
        bufs.db,
        bufs.sb,
        bufs.n,
        plan.const_count,
        plan.dst_scale_guard.clone(),
        plan.src_scale_guard.clone(),
        blk_guards.as_ref(),
    );

    let fast_branch = match plan.const_count {
        Some(c) if c <= 4 => bufs.build_unrolled(cx, c),
        Some(c) if c <= TA_COPY_LOOP_MAX => bufs.build_loop(cx),
        Some(_) => vec![bufs.build_ta_bulk_set()],
        None => vec![jsast::if_else(
            jsast::binary(BinOp::Le, bufs.n.clone(), jsast::num(TA_COPY_LOOP_MAX)),
            bufs.build_loop(cx),
            vec![bufs.build_ta_bulk_set()],
        )],
    };
    let fallback_branch = vec![jsast::expr_stmt(shim_call(
        fallback_helper,
        vec![plan.dst_fallback, plan.src_fallback, bufs.n.clone()],
    ))];
    let else_branch = if plan.is_byte_scalar {
        let plain_cond = build_plain_byte_array_copy_cond(
            bufs.db,
            bufs.sb,
            plan.dst_scale_guard,
            plan.src_scale_guard,
            blk_guards.as_ref(),
        );
        let plain_branch = match plan.const_count {
            Some(c) if c <= 4 => bufs.build_unrolled(cx, c),
            _ => bufs.build_loop(cx),
        };
        vec![jsast::if_else(plain_cond, plain_branch, fallback_branch)]
    } else {
        fallback_branch
    };
    body.push(jsast::if_else(fast_cond, fast_branch, else_branch));
}

pub(super) fn is_zero_expr(e: &Expr) -> bool {
    matches!(e, Expr::Num(n) if *n == 0.0)
}

pub(super) fn emit_typed_array_bulk_set(
    db: &Expr,
    doff: &Expr,
    sb: &Expr,
    soff: &Expr,
    n: &Expr,
) -> Stmt {
    let end = if is_zero_expr(soff) {
        n.clone()
    } else {
        jsast::binary(BinOp::Add, soff.clone(), n.clone())
    };
    let copy_within = jsast::expr_stmt(jsast::method_call(
        db.clone(),
        "copyWithin",
        vec![doff.clone(), soff.clone(), end.clone()],
    ));
    let sub = jsast::method_call(sb.clone(), "subarray", vec![soff.clone(), end]);
    let full_cond = if is_zero_expr(soff) {
        jsast::binary(
            BinOp::StrictEq,
            n.clone(),
            jsast::member(sb.clone(), "length"),
        )
    } else {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, soff.clone(), jsast::num(0)),
            jsast::binary(
                BinOp::StrictEq,
                n.clone(),
                jsast::member(sb.clone(), "length"),
            ),
        )
    };
    let src_view = jsast::cond(full_cond, sb.clone(), sub);
    let set_stmt = jsast::expr_stmt(jsast::method_call(
        db.clone(),
        "set",
        vec![src_view, doff.clone()],
    ));
    jsast::if_else(
        jsast::binary(BinOp::StrictEq, db.clone(), sb.clone()),
        vec![copy_within],
        vec![set_stmt],
    )
}

pub(super) fn add_const_off(base: &Expr, k: u32) -> Expr {
    if is_zero_expr(base) {
        jsast::num(f64::from(k))
    } else if k == 0 {
        base.clone()
    } else {
        jsast::binary(BinOp::Add, base.clone(), jsast::num(f64::from(k)))
    }
}

fn build_ta_copy_dst_only_cond(
    db: &Expr,
    dst_scale_guard: Option<Expr>,
    db_blk: Option<&Expr>,
    typed_array: bool,
) -> Expr {
    let mut cond = if typed_array {
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()])
    } else {
        jsast::method_call(jsast::id("Array"), "isArray", vec![db.clone()])
    };
    if let Some(blk) = db_blk {
        let blk_ok = if typed_array {
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined()),
                jsast::binary(
                    BinOp::And,
                    jsast::unary(UnOp::Not, jsast::member(blk.clone(), "fresh")),
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk.clone(), "typed"),
                            jsast::undefined(),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk.clone(), "typed"),
                            db.clone(),
                        ),
                    ),
                ),
            )
        } else {
            jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined())
        };
        cond = jsast::binary(BinOp::And, cond, blk_ok);
    }
    if let Some(slot) = dst_scale_guard {
        cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            cond,
        );
    }
    cond
}

pub(super) fn is_ta_copy_atom(e: &Expr) -> bool {
    matches!(e, Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_))
}

fn extract_ta_copy_slot(
    cx: &mut JsCx<'_>,
    expr: Expr,
    is_plain_slot: bool,
    body: &mut Vec<Stmt>,
) -> (Expr, Expr, Expr, Option<Expr>) {
    let unwrapped = super::super::unwrap_safe_slot(&expr).or_else(|| {
        is_plain_slot
            .then(|| unwrap_ident_offset_slot(&expr))
            .flatten()
    });
    if let Some(super::super::super::ptr::SlotParts {
        buf: b_raw,
        off: o_raw,
    }) = unwrapped
    {
        let b = if matches!(b_raw, Expr::Ident(_)) {
            b_raw
        } else {
            let (bind, id) = cx.temp(b_raw);
            body.push(bind);
            id
        };
        let o = if is_ta_copy_atom(&o_raw) {
            o_raw
        } else {
            let (bind, id) = cx.temp(o_raw);
            body.push(bind);
            id
        };
        let fallback = ptr::slot(b.clone(), o.clone());
        return (b, o, fallback, None);
    }
    let slot = if matches!(expr, Expr::Ident(_)) {
        expr
    } else {
        let (bind, id) = cx.temp(expr);
        body.push(bind);
        id
    };
    let (b_bind, b) = cx.temp(jsast::member(slot.clone(), ptr::BUF));
    let (o_bind, o) = cx.temp(jsast::member(slot.clone(), ptr::OFF));
    body.push(b_bind);
    body.push(o_bind);
    if is_plain_slot {
        (b.clone(), o.clone(), ptr::slot(b, o), None)
    } else {
        (b, o, slot.clone(), Some(slot))
    }
}

fn build_ta_copy_fast_cond(
    db: &Expr,
    sb: &Expr,
    n: &Expr,
    const_count: Option<u32>,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    blk_guards: Option<&(Expr, Expr)>,
) -> Expr {
    let is_view = |buf: Expr| jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf]);
    let is_array = |buf: Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![buf]);
    let same_ta_src = jsast::binary(
        BinOp::And,
        is_view(sb.clone()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(db.clone(), "constructor"),
            jsast::member(sb.clone(), "constructor"),
        ),
    );
    let same_ta_src = if let Some((_, sb_blk)) = blk_guards {
        let sb_ok = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(sb_blk.clone(), "typed"),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(sb_blk.clone(), "typed"),
                    sb.clone(),
                ),
            ),
        );
        jsast::binary(BinOp::And, same_ta_src, sb_ok)
    } else {
        same_ta_src
    };
    let arr_src = if let Some((_, sb_blk)) = blk_guards {
        jsast::binary(
            BinOp::And,
            is_array(sb.clone()),
            jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
        )
    } else {
        is_array(sb.clone())
    };
    let src_ok = match const_count {
        Some(c) if c <= TA_COPY_LOOP_MAX => jsast::binary(BinOp::Or, same_ta_src, arr_src),
        Some(_) => same_ta_src,
        None => jsast::binary(
            BinOp::Or,
            same_ta_src,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Le, n.clone(), jsast::num(TA_COPY_LOOP_MAX)),
                arr_src,
            ),
        ),
    };
    let mut dst_ok = is_view(db.clone());
    if let Some((db_blk, _)) = blk_guards {
        let db_ok = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, db_blk.clone(), jsast::undefined()),
            jsast::binary(
                BinOp::And,
                jsast::unary(jsast::UnOp::Not, jsast::member(db_blk.clone(), "fresh")),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(db_blk.clone(), "typed"),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(db_blk.clone(), "typed"),
                        db.clone(),
                    ),
                ),
            ),
        );
        dst_ok = jsast::binary(BinOp::And, dst_ok, db_ok);
    }
    let mut fast_cond = jsast::binary(BinOp::And, dst_ok, src_ok);
    if let Some(slot) = src_scale_guard {
        fast_cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            fast_cond,
        );
    }
    if let Some(slot) = dst_scale_guard {
        fast_cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            fast_cond,
        );
    }
    fast_cond
}

/// Condition for the inline non-`_blk` plain JS byte-array copy fast path (`[MaybeUninit<u8>; N]` /
/// `[u8; N]` stack buffers).
fn build_plain_byte_array_copy_cond(
    db: &Expr,
    sb: &Expr,
    dst_scale_guard: Option<Expr>,
    src_scale_guard: Option<Expr>,
    blk_guards: Option<&(Expr, Expr)>,
) -> Expr {
    let is_array = |buf: Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![buf]);
    let mut cond = jsast::binary(BinOp::And, is_array(db.clone()), is_array(sb.clone()));
    if let Some((db_blk, sb_blk)) = blk_guards {
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, db_blk.clone(), jsast::undefined()),
                jsast::binary(BinOp::StrictEq, sb_blk.clone(), jsast::undefined()),
            ),
        );
    }
    if let Some(slot) = src_scale_guard {
        cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            cond,
        );
    }
    if let Some(slot) = dst_scale_guard {
        cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(slot, ptr::SCALE),
                jsast::undefined(),
            ),
            cond,
        );
    }
    cond
}

pub(super) fn build_copy_loop(
    cx: &mut JsCx<'_>,
    db: &Expr,
    doff: &Expr,
    sb: &Expr,
    soff: &Expr,
    n: &Expr,
    overlapping: bool,
) -> Vec<Stmt> {
    let forward = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
        let (bind_i, idx_name) = cx.temp_var(jsast::num(0));
        let idx = jsast::id(idx_name.clone());
        let d_idx = if is_zero_expr(doff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, doff.clone(), idx.clone())
        };
        let s_idx = if is_zero_expr(soff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, soff.clone(), idx.clone())
        };
        vec![
            bind_i,
            jsast::while_(
                jsast::binary(BinOp::Lt, idx, n.clone()),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(db.clone(), d_idx),
                        jsast::index(sb.clone(), s_idx),
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(idx_name),
                        jsast::num(1),
                    )),
                ],
            ),
        ]
    };
    if !overlapping {
        return forward(cx);
    }
    let backward = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
        let (bind_i, idx_name) = cx.temp_var(n.clone());
        let idx = jsast::id(idx_name.clone());
        let d_idx = if is_zero_expr(doff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, doff.clone(), idx.clone())
        };
        let s_idx = if is_zero_expr(soff) {
            idx.clone()
        } else {
            jsast::binary(BinOp::Add, soff.clone(), idx.clone())
        };
        vec![
            bind_i,
            jsast::while_(
                jsast::binary(BinOp::Gt, idx, jsast::num(0)),
                vec![
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(idx_name),
                        jsast::num(1),
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(db.clone(), d_idx),
                        jsast::index(sb.clone(), s_idx),
                    ),
                ],
            ),
        ]
    };
    let dst_byte_pos = if is_zero_expr(doff) {
        jsast::member(db.clone(), "byteOffset")
    } else {
        jsast::binary(
            BinOp::Add,
            jsast::member(db.clone(), "byteOffset"),
            jsast::binary(
                BinOp::Mul,
                doff.clone(),
                jsast::member(db.clone(), "BYTES_PER_ELEMENT"),
            ),
        )
    };
    let src_byte_pos = if is_zero_expr(soff) {
        jsast::member(sb.clone(), "byteOffset")
    } else {
        jsast::binary(
            BinOp::Add,
            jsast::member(sb.clone(), "byteOffset"),
            jsast::binary(
                BinOp::Mul,
                soff.clone(),
                jsast::member(sb.clone(), "BYTES_PER_ELEMENT"),
            ),
        )
    };
    let same_buf_gt = jsast::binary(
        BinOp::And,
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()]),
        jsast::binary(
            BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(db.clone(), "buffer"),
                    jsast::member(sb.clone(), "buffer"),
                ),
                jsast::binary(BinOp::Gt, dst_byte_pos, src_byte_pos),
            ),
        ),
    );
    let overlap_backward = jsast::cond(
        jsast::binary(BinOp::StrictEq, db.clone(), sb.clone()),
        jsast::binary(BinOp::Gt, doff.clone(), soff.clone()),
        same_buf_gt,
    );
    let bwd = backward(cx);
    let fwd = forward(cx);
    vec![jsast::if_else(overlap_backward, bwd, fwd)]
}

fn emit_elided_ta_copy(
    cx: &mut JsCx<'_>,
    bufs: &CopyBufs<'_>,
    const_count: Option<u32>,
    is_size: bool,
    body: &mut Vec<Stmt>,
) {
    let same_ta_cond = || {
        let is_view = |buf: Expr| jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf]);
        jsast::binary(
            BinOp::And,
            is_view(bufs.db.clone()),
            jsast::binary(
                BinOp::And,
                is_view(bufs.sb.clone()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(bufs.db.clone(), "constructor"),
                    jsast::member(bufs.sb.clone(), "constructor"),
                ),
            ),
        )
    };
    match const_count {
        Some(c) if c <= 4 => body.extend(bufs.build_unrolled(cx, c)),
        Some(c) if c <= TA_COPY_LOOP_MAX => body.extend(bufs.build_loop(cx)),
        Some(_) if is_size => body.extend(bufs.build_loop(cx)),
        Some(_) => body.push(jsast::if_else(
            same_ta_cond(),
            vec![bufs.build_ta_bulk_set()],
            bufs.build_loop(cx),
        )),
        None if is_size => body.extend(bufs.build_loop(cx)),
        None => body.push(jsast::if_else(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Gt, bufs.n.clone(), jsast::num(TA_COPY_LOOP_MAX)),
                same_ta_cond(),
            ),
            vec![bufs.build_ta_bulk_set()],
            bufs.build_loop(cx),
        )),
    }
}
