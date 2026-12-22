//! Runtime-guarded inline byte-buffer copy lowering and slice/offset wrapper unwrapping.

use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, ArgOrElem, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::semantic::{BinaryOp, CastKind};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::{shim_call, value, JsCx, Res};
use super::super::{Intrinsic, Outcome};
use super::fresh_array::{
    build_direct_array_stores, capture_nondroppable_elems, extract_fresh_array_literal,
    extract_ssa_fresh_array_elems, is_fresh_local_byte_array_val, is_mem_free_pure,
};
use super::ta_copy::{emit_typed_array_bulk_set, is_ta_copy_atom, is_zero_expr, CopyBufs};

impl Intrinsic<'_, '_> {
    /// Whether a 1-byte (`u8`/`i8`) `copy` / `copy_nonoverlapping` that could not use the
    /// proxy-free Tier-A fast path can emit a fail-closed runtime-guarded inline byte-buffer copy.
    pub(super) fn can_inline_guarded_byte_copy(
        &self,
        source: usize,
        target: usize,
        pointee: TypeId,
    ) -> bool {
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
        if !self.cx.opts.is_optimized() {
            return false;
        }
        if self.cx.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize)
            && self.constant_u32(2) != Some(0)
        {
            return false;
        }
        if table.is_zst(pointee)
            || table.needs_clone(pointee)
            || !value::is_slot_pointee(table, pointee)
        {
            return false;
        }
        if !matches!(
            value::kind(table, table.peeled(pointee)),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        ) {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        table.pointer_form(src_ty) == Some(mires_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(mires_object::jir::types::PointerForm::Slot)
    }

    pub(super) fn inline_guarded_byte_copy(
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
        let signed = matches!(
            value::kind(self.cx.table, self.cx.table.peeled(pointee)),
            Some(TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            })
        );
        let ta_ctor = if signed { "Int8Array" } else { "Uint8Array" };
        let heap = self.cx.heap();
        let needs_blk_check = heap.is_blk_registered_typed_heap()
            || heap.raw_alloc_reachable()
            || !heap.has_typed_heap();

        let n = if is_ta_copy_atom(&count) {
            count
        } else {
            self.temp(count)
        };
        let cfg = GuardedByteCfg {
            n: &n,
            const_count,
            signed,
            ta_ctor,
            needs_blk_check,
        };
        let mut body = Vec::new();
        let (dst_unwrapped, dst_wrapper) = self.unwrap_dst_slice_wrapper(
            dst,
            target,
            &src,
            &n,
            DstSliceUnwrapCfg {
                const_count,
                signed,
                needs_blk_check,
            },
        );
        let dst_input = if dst_wrapper.is_none() {
            self.unwrap_byte_offset_input(dst_unwrapped, target, &[&src, &n])
        } else {
            dst_unwrapped
        };
        let mut dst_ep = build_guarded_byte_endpoint(
            self.cx,
            dst_input,
            cfg,
            EndpointRole::Dst {
                check_elem_size: dst_wrapper.is_some(),
            },
            &mut body,
        );
        if let Some(wrapper) = dst_wrapper {
            dst_ep.fallback = wrapper.rewrap(dst_ep.fallback);
        }

        let clear_fresh_stmt = |blk_id: &Option<Expr>| -> Option<Stmt> {
            let blk = blk_id.as_ref()?;
            Some(jsast::if_(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, blk.clone(), jsast::undefined()),
                    jsast::member(blk.clone(), "fresh"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(blk.clone(), "fresh"),
                    Expr::Bool(false),
                )],
            ))
        };

        let fresh_elems = if !overlapping {
            if let Some(c) = const_count.filter(|&c| c <= 8) {
                extract_fresh_array_literal(&src, c, Some(signed))
                    .or_else(|| {
                        self.take_prelude_fresh_array_elems(
                            &src,
                            &dst_ep.fallback,
                            &n,
                            c,
                            Some(signed),
                        )
                    })
                    .or_else(|| {
                        self.args.get(source).and_then(|&sv| {
                            extract_ssa_fresh_array_elems(
                                self.cx, self.args, sv, &src, c, signed, &mut body,
                            )
                        })
                    })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(elems) = fresh_elems {
            let elems = capture_nondroppable_elems(self.cx, elems, &mut body);
            let mut fast_branch = Vec::new();
            if let Some(stmt) = clear_fresh_stmt(&dst_ep.blk_id) {
                fast_branch.push(stmt);
            }
            fast_branch.extend(build_direct_array_stores(
                self.cx,
                &dst_ep.buf,
                &dst_ep.off,
                &elems,
            ));
            let fallback_branch = vec![jsast::expr_stmt(shim_call(
                ShimHelper::CopyNonoverlapping,
                vec![
                    dst_ep.fallback,
                    ptr::slot(jsast::array(elems), jsast::num(0)),
                    n,
                ],
            ))];
            body.push(jsast::if_else(dst_ep.guard, fast_branch, fallback_branch));
            return Ok(Outcome::Done(body));
        }

        let (sb, soff, src_fallback, src_guard) =
            self.lower_guarded_byte_src(source, src, &dst_ep.fallback, cfg, &mut body);

        let mut fast_cond = match src_guard {
            Some(sg) => jsast::binary(BinOp::And, dst_ep.guard, sg),
            None => dst_ep.guard,
        };
        if self.cx.plans.byte_views.raw_byte_derefs() {
            fast_cond = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id("__rt"), "_opaque_bytes"),
                    jsast::null(),
                ),
                fast_cond,
            );
        }

        let db = dst_ep.buf;
        let doff = dst_ep.off;
        let mut fast_branch = Vec::new();
        if let Some(stmt) = clear_fresh_stmt(&dst_ep.blk_id) {
            fast_branch.push(stmt);
        }
        let bufs = CopyBufs {
            db: &db,
            doff: &doff,
            sb: &sb,
            soff: &soff,
            n: &n,
            overlapping,
        };
        let build_bulk_set = || -> Stmt { emit_typed_array_bulk_set(&db, &doff, &sb, &soff, &n) };
        let both_views = jsast::binary(
            BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![db.clone()]),
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
        );

        match const_count {
            Some(c) if c <= 8 => fast_branch.extend(bufs.build_unrolled(self.cx, c)),
            Some(c) if c <= 32 => fast_branch.extend(bufs.build_loop(self.cx)),
            Some(_) => fast_branch.push(jsast::if_else(
                both_views,
                vec![build_bulk_set()],
                bufs.build_loop(self.cx),
            )),
            None => fast_branch.push(jsast::if_else(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Gt, n.clone(), jsast::num(32)),
                    both_views,
                ),
                vec![build_bulk_set()],
                bufs.build_loop(self.cx),
            )),
        }

        let fallback_helper = if overlapping {
            ShimHelper::Copy
        } else {
            ShimHelper::CopyNonoverlapping
        };
        let fallback_branch = vec![jsast::expr_stmt(shim_call(
            fallback_helper,
            vec![dst_ep.fallback, src_fallback, n.clone()],
        ))];
        body.push(jsast::if_else(fast_cond, fast_branch, fallback_branch));

        if const_count.is_some() {
            Ok(Outcome::Done(body))
        } else {
            Ok(Outcome::Done(vec![jsast::if_(
                jsast::binary(BinOp::Gt, n, jsast::num(0)),
                body,
            )]))
        }
    }

    fn lower_guarded_byte_src(
        &mut self,
        source: usize,
        src: Expr,
        dst_fallback: &Expr,
        cfg: GuardedByteCfg<'_>,
        body: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr, Option<Expr>) {
        let ssa_fresh_src = cfg.const_count.is_some_and(|c| {
            self.args
                .get(source)
                .is_some_and(|&v| is_fresh_local_byte_array_val(self.cx, v, c, cfg.signed))
        });
        if ssa_fresh_src {
            if let Some(slot) =
                super::super::unwrap_safe_slot(&src).filter(|s| is_zero_expr(&s.off))
            {
                let sb_raw = slot.buf;
                let sb = if matches!(sb_raw, Expr::Ident(_)) {
                    sb_raw
                } else {
                    let (bind, id) = self.cx.temp(sb_raw);
                    body.push(bind);
                    id
                };
                let fb = ptr::slot(sb.clone(), jsast::num(0));
                return (sb, jsast::num(0), fb, None);
            }
            if matches!(&src, Expr::Ident(_)) {
                let (bind, sb) = self.cx.temp(ptr::slot_buf(src));
                body.push(bind);
                let fb = ptr::slot(sb.clone(), jsast::num(0));
                return (sb, jsast::num(0), fb, None);
            }
        }
        let src_input = self.unwrap_byte_offset_input(
            GuardedByteInput::Slot(src),
            source,
            &[dst_fallback, cfg.n],
        );
        let src_ep = build_guarded_byte_endpoint(self.cx, src_input, cfg, EndpointRole::Src, body);
        (src_ep.buf, src_ep.off, src_ep.fallback, Some(src_ep.guard))
    }

    fn unwrap_dst_slice_wrapper(
        &mut self,
        dst: Expr,
        target: usize,
        src: &Expr,
        n: &Expr,
        cfg: DstSliceUnwrapCfg,
    ) -> (GuardedByteInput, Option<DstSliceWrapper>) {
        let DstSliceUnwrapCfg {
            const_count,
            signed,
            needs_blk_check,
        } = cfg;
        // Soundness: when `const_count` is `None`, the outer `if (n > 0)` skips both fast and
        // fallback branches on `n === 0`. Only bypass `slice_from_parts(p, len, tag)` when either
        // `const_count > 0` (body always executes, so invalid `p` enters fallback) or
        // `byte_slice_ref` is absent and `len == n` (so `n === 0` implies `len === 0`, where
        // `slice_from_parts(p, 0, tag)` never throws or mutates block state).
        let len_safe = |w: &DstSliceWrapper| {
            const_count.is_some_and(|c| c > 0)
                || (w.byte_slice_ref_signed.is_none()
                    && w.len == *n
                    && w.pod_field_byte_len.as_ref().is_none_or(|l| l == n))
        };
        let target_is_byte_offset = self
            .args
            .get(target)
            .is_some_and(|&v| ssa_is_one_byte_offset(self.cx, v));
        if let Some((inner_p, wrapper)) = match_slice_wrapper_expr(&dst, signed, needs_blk_check) {
            if len_safe(&wrapper)
                && jsast::is_droppable(&wrapper.len)
                && wrapper
                    .pod_field_byte_len
                    .as_ref()
                    .is_none_or(jsast::is_droppable)
            {
                let input = if target_is_byte_offset {
                    if let Some((base, delta, keep_scale)) = match_one_byte_ptr_add_expr(&inner_p) {
                        GuardedByteInput::ByteOffset(DeferredByteOffset {
                            base,
                            delta,
                            keep_scale,
                        })
                    } else {
                        GuardedByteInput::Slot(inner_p)
                    }
                } else {
                    GuardedByteInput::Slot(inner_p)
                };
                return (input, Some(wrapper));
            }
            return (GuardedByteInput::Slot(dst), None);
        }
        let Expr::Ident(ref t_name) = dst else {
            return (GuardedByteInput::Slot(dst), None);
        };
        let Some(idx) = find_unique_prelude_temp(&self.prelude, t_name) else {
            return (GuardedByteInput::Slot(dst), None);
        };
        if expr_mentions_ident(src, t_name) || expr_mentions_ident(n, t_name) {
            return (GuardedByteInput::Slot(dst), None);
        }
        let Some(rhs) = match_prelude_temp_assign(&self.prelude[idx], t_name) else {
            return (GuardedByteInput::Slot(dst), None);
        };
        let Some((inner_p, mut wrapper)) = match_slice_wrapper_expr(rhs, signed, needs_blk_check)
        else {
            return (GuardedByteInput::Slot(dst), None);
        };
        if !len_safe(&wrapper) {
            return (GuardedByteInput::Slot(dst), None);
        }
        let has_trailing = idx + 1 < self.prelude.len();
        let mut replacement = Vec::new();
        let input = if target_is_byte_offset && match_one_byte_ptr_add_expr(&inner_p).is_some() {
            let (base_raw, delta_raw, keep_scale) =
                match_one_byte_ptr_add_expr(&inner_p).expect("checked above");
            let base = if matches!(&base_raw, Expr::Ident(_)) {
                base_raw
            } else {
                let (bind, id) = self.cx.temp(base_raw);
                replacement.push(bind);
                id
            };
            let delta =
                if is_ta_copy_atom(&delta_raw) && (!has_trailing || is_mem_free_pure(&delta_raw)) {
                    delta_raw
                } else {
                    let (bind, id) = self.cx.temp(delta_raw);
                    replacement.push(bind);
                    id
                };
            GuardedByteInput::ByteOffset(DeferredByteOffset {
                base,
                delta,
                keep_scale,
            })
        } else {
            let p_expr = if matches!(&inner_p, Expr::Ident(_))
                || (!has_trailing
                    && super::super::unwrap_safe_slot(&inner_p).is_some_and(|s| {
                        matches!(s.buf, Expr::Ident(_)) && is_ta_copy_atom(&s.off)
                    })) {
                inner_p
            } else {
                let (bind, id) = self.cx.temp(inner_p);
                replacement.push(bind);
                id
            };
            GuardedByteInput::Slot(p_expr)
        };
        if !is_ta_copy_atom(&wrapper.len)
            && (!jsast::is_droppable(&wrapper.len)
                || (has_trailing && !is_mem_free_pure(&wrapper.len)))
        {
            let (bind, id) = self.cx.temp(wrapper.len);
            replacement.push(bind);
            wrapper.len = id;
        }
        if let Some(pfb_len) = wrapper.pod_field_byte_len.take() {
            let pfb_len = if !is_ta_copy_atom(&pfb_len)
                && (!jsast::is_droppable(&pfb_len) || (has_trailing && !is_mem_free_pure(&pfb_len)))
            {
                let (bind, id) = self.cx.temp(pfb_len);
                replacement.push(bind);
                id
            } else {
                pfb_len
            };
            wrapper.pod_field_byte_len = Some(pfb_len);
        }
        self.prelude.splice(idx..=idx, replacement);
        (input, Some(wrapper))
    }

    /// When SSA proves `arg_idx` originates from a 1-byte `BinaryOp::Offset` (`ptr.add(delta)`),
    /// unwraps the eagerly lowered `{ $b: p.$b, $o: p.$o + d [, $s: p.$s] }` wrapper (inline or
    /// unique prelude temp) so `build_guarded_byte_endpoint` validates `p` directly and only
    /// allocates the offset object in the cold fallback branch.
    fn unwrap_byte_offset_input(
        &mut self,
        input: GuardedByteInput,
        arg_idx: usize,
        others: &[&Expr],
    ) -> GuardedByteInput {
        let GuardedByteInput::Slot(expr) = input else {
            return input;
        };
        if !self
            .args
            .get(arg_idx)
            .is_some_and(|&v| ssa_is_one_byte_offset(self.cx, v))
        {
            return GuardedByteInput::Slot(expr);
        }
        if let Some((base, delta, keep_scale)) = match_one_byte_ptr_add_expr(&expr) {
            return GuardedByteInput::ByteOffset(DeferredByteOffset {
                base,
                delta,
                keep_scale,
            });
        }
        let Expr::Ident(ref t_name) = expr else {
            return GuardedByteInput::Slot(expr);
        };
        let Some(idx) = find_unique_prelude_temp(&self.prelude, t_name) else {
            return GuardedByteInput::Slot(expr);
        };
        if others.iter().any(|e| expr_mentions_ident(e, t_name)) {
            return GuardedByteInput::Slot(expr);
        }
        let Some(rhs) = match_prelude_temp_assign(&self.prelude[idx], t_name) else {
            return GuardedByteInput::Slot(expr);
        };
        let Some((base_raw, delta_raw, keep_scale)) = match_one_byte_ptr_add_expr(rhs) else {
            return GuardedByteInput::Slot(expr);
        };
        let has_trailing = idx + 1 < self.prelude.len();
        let mut replacement = Vec::new();
        let base = if matches!(&base_raw, Expr::Ident(_)) {
            base_raw
        } else {
            let (bind, id) = self.cx.temp(base_raw);
            replacement.push(bind);
            id
        };
        let delta =
            if is_ta_copy_atom(&delta_raw) && (!has_trailing || is_mem_free_pure(&delta_raw)) {
                delta_raw
            } else {
                let (bind, id) = self.cx.temp(delta_raw);
                replacement.push(bind);
                id
            };
        self.prelude.splice(idx..=idx, replacement);
        GuardedByteInput::ByteOffset(DeferredByteOffset {
            base,
            delta,
            keep_scale,
        })
    }
}

struct DstSliceUnwrapCfg {
    const_count: Option<u32>,
    signed: bool,
    needs_blk_check: bool,
}

struct DeferredByteOffset {
    base: Expr,
    delta: Expr,
    keep_scale: bool,
}

impl DeferredByteOffset {
    fn materialize(&self) -> Expr {
        let mut fields = vec![
            (ptr::BUF, jsast::member(self.base.clone(), ptr::BUF)),
            (
                ptr::OFF,
                jsast::binary(
                    BinOp::Add,
                    jsast::member(self.base.clone(), ptr::OFF),
                    self.delta.clone(),
                ),
            ),
        ];
        if self.keep_scale {
            fields.push((ptr::SCALE, jsast::member(self.base.clone(), ptr::SCALE)));
        }
        let obj = jsast::object_of(fields);
        if matches!(self.delta, Expr::Num(n) if n != 0.0) {
            obj
        } else {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, self.delta.clone(), jsast::num(0)),
                self.base.clone(),
                obj,
            )
        }
    }
}

enum GuardedByteInput {
    Slot(Expr),
    ByteOffset(DeferredByteOffset),
}

fn ssa_is_one_byte_offset(cx: &JsCx<'_>, mut val: ValueId) -> bool {
    let table = cx.table;
    for _ in 0..8 {
        let Some(op) = cx.def_of(val) else {
            return false;
        };
        let cur_ty = cx.func.values[val].ty;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => val = *u,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v,
                ..
            } => val = *v,
            OpKind::Aggregate { ty, fields, .. }
                if table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|tf| {
                        fields.get(tf.field.as_usize()).is_some()
                            && table.peeled(*ty)
                                == table.peeled(cx.func.values[fields[tf.field.as_usize()]].ty)
                    }) =>
            {
                let fi = table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .unwrap()
                    .field
                    .as_usize();
                val = fields[fi];
            }
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                val = fields[0];
            }
            OpKind::Field { base, field, .. }
                if (*field == 0
                    || table
                        .get(cx.func.values[*base].ty)
                        .and_then(|d| d.js.transparent)
                        .is_some_and(|tf| tf.field.as_u32() == *field))
                    && table.peeled(cur_ty) == table.peeled(cx.func.values[*base].ty) =>
            {
                val = *base;
            }
            OpKind::SliceView { ptr, .. } => val = *ptr,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                let ptr_ty = table.peeled(cx.func.values[*l].ty);
                let r_ty = cx.func.values[*r].ty;
                return value::pointee_of(table, ptr_ty).and_then(|pt| value::size_of(table, pt))
                    == Some(1)
                    && !table.is_indirect(r_ty)
                    && table.int_info(r_ty).is_some_and(|(_, bits)| bits <= 32);
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                    && args.len() >= 2 =>
            {
                let ptr_ty = table.peeled(cx.func.values[args[0]].ty);
                let r_ty = cx.func.values[args[1]].ty;
                return value::pointee_of(table, ptr_ty).and_then(|pt| value::size_of(table, pt))
                    == Some(1)
                    && !table.is_indirect(r_ty)
                    && table.int_info(r_ty).is_some_and(|(_, bits)| bits <= 32);
            }
            _ => return false,
        }
    }
    false
}

fn is_pure_offset_base(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_pure_offset_base(obj),
        _ => false,
    }
}

fn match_one_byte_ptr_add_obj<'a>(
    fields: &'a [(jsast::PropKey, Expr)],
    expected_base: Option<&Expr>,
    expected_delta: Option<&Expr>,
) -> Option<(&'a Expr, &'a Expr, bool)> {
    let keep_scale = match fields.len() {
        2 => false,
        3 => true,
        _ => return None,
    };
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let Expr::Member(base, b_prop) = buf else {
        return None;
    };
    if b_prop != ptr::BUF || !is_pure_offset_base(base) {
        return None;
    }
    if let Some(exp) = expected_base {
        if base.as_ref() != exp {
            return None;
        }
    }
    let Expr::Binary(BinOp::Add, off_lhs, delta) = off else {
        return None;
    };
    if !matches!(off_lhs.as_ref(), Expr::Member(o_base, o_prop) if o_prop == ptr::OFF && o_base == base)
    {
        return None;
    }
    if let Some(exp_d) = expected_delta {
        if delta.as_ref() != exp_d {
            return None;
        }
    } else if !matches!(delta.as_ref(), Expr::Num(n) if n.is_finite() && *n != 0.0) {
        return None;
    }
    if keep_scale {
        let scale = fields
            .iter()
            .find(|(k, _)| k == ptr::SCALE)
            .map(|(_, v)| v)?;
        if !matches!(scale, Expr::Member(s_base, s_prop) if s_prop == ptr::SCALE && s_base == base)
        {
            return None;
        }
    }
    Some((base.as_ref(), delta.as_ref(), keep_scale))
}

fn match_one_byte_ptr_add_expr(expr: &Expr) -> Option<(Expr, Expr, bool)> {
    match expr {
        Expr::Cond(cond, then_expr, else_expr) => {
            let Expr::Binary(BinOp::StrictEq, delta_cond, zero) = cond.as_ref() else {
                return None;
            };
            if !is_zero_expr(zero)
                || !is_pure_offset_base(then_expr)
                || !is_mem_free_pure(delta_cond)
            {
                return None;
            }
            let Expr::Object(fields) = else_expr.as_ref() else {
                return None;
            };
            let (base, delta, keep_scale) =
                match_one_byte_ptr_add_obj(fields, Some(then_expr), Some(delta_cond))?;
            Some((base.clone(), delta.clone(), keep_scale))
        }
        Expr::Object(fields) => {
            let (base, delta, keep_scale) = match_one_byte_ptr_add_obj(fields, None, None)?;
            Some((base.clone(), delta.clone(), keep_scale))
        }
        _ => None,
    }
}

enum SliceCallKind {
    Sfp,
    SliceFromParts { byte_tag: Option<i32> },
}

struct DstSliceWrapper {
    kind: SliceCallKind,
    len: Expr,
    pod_field_byte_len: Option<Expr>,
    byte_slice_ref_signed: Option<bool>,
}

impl DstSliceWrapper {
    fn rewrap(self, p: Expr) -> Expr {
        let p = match self.pod_field_byte_len {
            Some(pfb_len) => shim_call(ShimHelper::PodFieldByte, vec![p, pfb_len]),
            None => p,
        };
        let slice = match self.kind {
            SliceCallKind::Sfp => shim_call(ShimHelper::Sfp, vec![p, self.len]),
            SliceCallKind::SliceFromParts { byte_tag } => {
                let mut args = vec![p, self.len];
                if let Some(tag) = byte_tag {
                    args.push(jsast::num(f64::from(tag)));
                }
                shim_call(ShimHelper::SliceFromParts, args)
            }
        };
        match self.byte_slice_ref_signed {
            None => slice,
            Some(false) => shim_call(ShimHelper::ByteSliceRef, vec![slice]),
            Some(true) => shim_call(ShimHelper::ByteSliceRef, vec![slice, Expr::Bool(true)]),
        }
    }
}

fn exact_small_int(expr: &Expr) -> Option<i32> {
    match expr {
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= -1.0 && *n <= 1.0 => {
            Some(*n as i32)
        }
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) if *n == 1.0 => Some(-1),
            _ => None,
        },
        _ => None,
    }
}

fn match_slice_wrapper_expr(
    expr: &Expr,
    signed: bool,
    needs_blk_check: bool,
) -> Option<(Expr, DstSliceWrapper)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    let expected_tag = if signed { -1 } else { 1 };
    let (inner_call, byte_slice_ref_signed) = if super::super::super::match_shim_member(callee)
        == Some(ShimHelper::ByteSliceRef)
    {
        if !needs_blk_check {
            return None;
        }
        match args.as_slice() {
            [ArgOrElem::Value(inner)] if !signed => (inner, Some(false)),
            [ArgOrElem::Value(inner), ArgOrElem::Value(Expr::Bool(flag))] if *flag == signed => {
                (inner, Some(*flag))
            }
            _ => return None,
        }
    } else {
        (expr, None)
    };
    let Expr::Call(inner_callee, inner_args) = inner_call else {
        return None;
    };
    let peel_pod_field_byte = |p: &Expr| -> (Expr, Option<Expr>) {
        if let Expr::Call(p_callee, p_args) = p {
            if super::super::super::match_shim_member(p_callee) == Some(ShimHelper::PodFieldByte) {
                if let [ArgOrElem::Value(inner_p), ArgOrElem::Value(pfb_len)] = p_args.as_slice() {
                    return (inner_p.clone(), Some(pfb_len.clone()));
                }
            }
        }
        (p.clone(), None)
    };
    match super::super::super::match_shim_member(inner_callee) {
        Some(ShimHelper::Sfp) => {
            let [ArgOrElem::Value(p), ArgOrElem::Value(len)] = inner_args.as_slice() else {
                return None;
            };
            let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
            Some((
                p_unwrapped,
                DstSliceWrapper {
                    kind: SliceCallKind::Sfp,
                    len: len.clone(),
                    pod_field_byte_len,
                    byte_slice_ref_signed,
                },
            ))
        }
        Some(ShimHelper::SliceFromParts) => match inner_args.as_slice() {
            [ArgOrElem::Value(p), ArgOrElem::Value(len)] => {
                let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
                Some((
                    p_unwrapped,
                    DstSliceWrapper {
                        kind: SliceCallKind::SliceFromParts { byte_tag: None },
                        len: len.clone(),
                        pod_field_byte_len,
                        byte_slice_ref_signed,
                    },
                ))
            }
            [ArgOrElem::Value(p), ArgOrElem::Value(len), ArgOrElem::Value(tag)]
                if exact_small_int(tag) == Some(expected_tag) =>
            {
                let (p_unwrapped, pod_field_byte_len) = peel_pod_field_byte(p);
                Some((
                    p_unwrapped,
                    DstSliceWrapper {
                        kind: SliceCallKind::SliceFromParts {
                            byte_tag: Some(expected_tag),
                        },
                        len: len.clone(),
                        pod_field_byte_len,
                        byte_slice_ref_signed,
                    },
                ))
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn match_prelude_temp_assign<'a>(stmt: &'a Stmt, target_name: &str) -> Option<&'a Expr> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), rhs))
            if name == target_name =>
        {
            Some(rhs)
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) if name == target_name => Some(rhs),
        _ => None,
    }
}

pub(super) fn find_unique_prelude_temp(prelude: &[Stmt], target_name: &str) -> Option<usize> {
    let mut found = None;
    for (idx, stmt) in prelude.iter().enumerate() {
        let (lhs_name, rhs) = match stmt {
            Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), rhs)) => {
                (name, rhs.as_ref())
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => (name, rhs),
            _ => return None,
        };
        if lhs_name == target_name {
            if found.replace(idx).is_some() || expr_mentions_ident(rhs, target_name) {
                return None;
            }
        } else if expr_mentions_ident(rhs, target_name) {
            return None;
        }
    }
    found
}

pub(super) fn expr_mentions_ident(root: &Expr, target: &str) -> bool {
    let mut stack = vec![root];
    while let Some(expr) = stack.pop() {
        match expr {
            Expr::Ident(name) if name == target => return true,
            Expr::Unary(_, inner) => stack.push(inner),
            Expr::Binary(_, l, r) | Expr::Index(l, r) => {
                stack.push(l);
                stack.push(r);
            }
            Expr::Member(obj, _) => stack.push(obj),
            Expr::Cond(c, t, f) => {
                stack.push(c);
                stack.push(t);
                stack.push(f);
            }
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                stack.push(callee);
                for arg in args {
                    stack.push(arg.expr());
                }
            }
            Expr::Object(entries) => {
                for (_, v) in entries {
                    stack.push(v);
                }
            }
            Expr::Array(items) => {
                for item in items {
                    stack.push(item.expr());
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            Expr::Assign(t, rhs) | Expr::CompoundAssign(_, t, rhs) => {
                match t {
                    jsast::AssignTarget::Ident(n) if n == target => return true,
                    jsast::AssignTarget::Ident(_) => {}
                    jsast::AssignTarget::Member { object: obj, .. } => stack.push(obj),
                    jsast::AssignTarget::Index(obj, idx) => {
                        stack.push(obj);
                        stack.push(idx);
                    }
                }
                stack.push(rhs);
            }
            Expr::Arrow(params, jsast::ArrowBody::Expr(body)) => {
                if !params.iter().any(|p| p == target) {
                    stack.push(body);
                }
            }
            Expr::Arrow(_, jsast::ArrowBody::Block(_)) | Expr::Raw(_) => return true,
            _ => {}
        }
    }
    false
}

struct GuardedByteEndpoint {
    buf: Expr,
    off: Expr,
    fallback: Expr,
    guard: Expr,
    blk_id: Option<Expr>,
}

fn build_guarded_slot_obj_check(slot: &Expr, check_elem_size: bool) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let mut no_tags = and(
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(slot.clone(), ptr::SCALE),
            jsast::undefined(),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(slot.clone(), ptr::WINDOW),
            jsast::undefined(),
        ),
    );
    if check_elem_size {
        no_tags = and(
            no_tags,
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(slot.clone(), ptr::PtrProp::ElemSize),
                jsast::undefined(),
            ),
        );
    }
    and(
        and(
            jsast::binary(BinOp::StrictNe, slot.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, slot.clone()),
                jsast::string("object"),
            ),
        ),
        no_tags,
    )
}

fn build_guarded_blk_check(
    cx: &mut JsCx<'_>,
    buf: &Expr,
    needs_blk_check: bool,
) -> (Expr, Option<Expr>) {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    if !needs_blk_check {
        let not_retyped = jsast::binary(
            BinOp::StrictNe,
            jsast::index(buf.clone(), rt_prop("_retyped")),
            Expr::Bool(true),
        );
        return (not_retyped, None);
    }
    let blk_var = cx.alloc_temp();
    let blk = jsast::id(blk_var.clone());
    let not_freed_or_retyped = and(
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(buf.clone(), rt_prop("_freed")),
            Expr::Bool(true),
        ),
        jsast::binary(
            BinOp::StrictNe,
            jsast::index(buf.clone(), rt_prop("_retyped")),
            Expr::Bool(true),
        ),
    );
    let blk_live = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(blk.clone(), "es"),
                jsast::num(1),
            ),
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
                    buf.clone(),
                ),
            ),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(blk.clone(), "split"),
            jsast::undefined(),
        ),
    );
    let blk_check = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(blk_var),
            shim_call(ShimHelper::BlkGet, vec![buf.clone()]),
        ),
        jsast::cond(
            jsast::binary(BinOp::StrictEq, blk.clone(), jsast::undefined()),
            not_freed_or_retyped,
            blk_live,
        ),
    ]);
    (blk_check, Some(blk))
}

#[derive(Clone, Copy)]
struct GuardedByteCfg<'a> {
    n: &'a Expr,
    const_count: Option<u32>,
    signed: bool,
    ta_ctor: &'a str,
    needs_blk_check: bool,
}

#[derive(Clone, Copy)]
enum EndpointRole {
    Dst { check_elem_size: bool },
    Src,
}

impl EndpointRole {
    const fn is_dst(self) -> bool {
        matches!(self, EndpointRole::Dst { .. })
    }

    const fn check_elem_size(self) -> bool {
        matches!(
            self,
            EndpointRole::Dst {
                check_elem_size: true
            }
        )
    }
}

fn build_guarded_byte_endpoint(
    cx: &mut JsCx<'_>,
    input: GuardedByteInput,
    cfg: GuardedByteCfg<'_>,
    role: EndpointRole,
    body: &mut Vec<Stmt>,
) -> GuardedByteEndpoint {
    let GuardedByteCfg {
        n,
        const_count,
        ta_ctor,
        needs_blk_check,
        ..
    } = cfg;
    let is_dst = role.is_dst();
    let check_elem_size = role.check_elem_size();
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);

    let (buf, off, fallback, slot_prefix) = match input {
        GuardedByteInput::Slot(expr) => {
            if let Some(super::super::super::ptr::SlotParts {
                buf: b_raw,
                off: o_raw,
            }) = super::super::unwrap_safe_slot(&expr)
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
                let fb = ptr::slot(b.clone(), o.clone());
                (b, o, fb, None)
            } else {
                let slot = if matches!(expr, Expr::Ident(_)) {
                    expr
                } else {
                    let (bind, id) = cx.temp(expr);
                    body.push(bind);
                    id
                };
                let buf_var = cx.alloc_temp();
                let off_var = cx.alloc_temp();
                let is_slot_obj = build_guarded_slot_obj_check(&slot, check_elem_size);
                (
                    jsast::id(buf_var.clone()),
                    jsast::id(off_var.clone()),
                    slot.clone(),
                    Some((slot, buf_var, off_var, is_slot_obj, None)),
                )
            }
        }
        GuardedByteInput::ByteOffset(deferred) => {
            let slot = if matches!(deferred.base, Expr::Ident(_)) {
                deferred.base
            } else {
                let (bind, id) = cx.temp(deferred.base);
                body.push(bind);
                id
            };
            let delta = if is_ta_copy_atom(&deferred.delta) {
                deferred.delta
            } else {
                let (bind, id) = cx.temp(deferred.delta);
                body.push(bind);
                id
            };
            let buf_var = cx.alloc_temp();
            let off_var = cx.alloc_temp();
            let is_slot_obj = build_guarded_slot_obj_check(&slot, check_elem_size);
            let fb = DeferredByteOffset {
                base: slot.clone(),
                delta: delta.clone(),
                keep_scale: deferred.keep_scale,
            }
            .materialize();
            (
                jsast::id(buf_var.clone()),
                jsast::id(off_var.clone()),
                fb,
                Some((slot, buf_var, off_var, is_slot_obj, Some(delta))),
            )
        }
    };

    let is_ta = and(
        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf.clone()]),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(buf.clone(), "constructor"),
            jsast::id(ta_ctor),
        ),
    );
    let mut is_arr = jsast::method_call(jsast::id("Array"), "isArray", vec![buf.clone()]);
    if is_dst && const_count.is_none_or(|c| c <= 1) {
        is_arr = and(
            is_arr,
            jsast::binary(
                BinOp::Gt,
                jsast::member(buf.clone(), "length"),
                jsast::num(1),
            ),
        );
    }
    let buf_ok = and(
        jsast::binary(BinOp::Or, is_ta, is_arr),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf.clone(), rt_prop("_view_sym")),
            jsast::undefined(),
        ),
    );

    let off_plus_n = if is_zero_expr(&off) {
        n.clone()
    } else {
        jsast::binary(BinOp::Add, off.clone(), n.clone())
    };
    let range_ok = and(
        jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)),
        jsast::binary(
            BinOp::Le,
            off_plus_n.clone(),
            jsast::member(buf.clone(), "length"),
        ),
    );
    let bounds_ok = if is_zero_expr(&off) {
        jsast::binary(BinOp::Le, off_plus_n, jsast::member(buf.clone(), "length"))
    } else {
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off.clone()),
                jsast::string("number"),
            ),
            range_ok.clone(),
        )
    };

    let mut guard = if let Some((slot, buf_var, off_var, is_slot_obj, deferred_delta)) = slot_prefix
    {
        let bind_buf = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(buf_var),
                jsast::member(slot.clone(), ptr::BUF),
            ),
            buf_ok,
        ]);
        let bind_off = if let Some(delta) = deferred_delta {
            // Check `typeof base.$o === "number"` BEFORE adding `delta` so non-numeric `$o`
            // (`null + 4 === 4`, `true + 4 === 5`, `"k" + 4 === "k4"`) fails closed to fallback.
            let add_and_check = jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var.clone()),
                    jsast::binary(BinOp::Add, off.clone(), delta),
                ),
                range_ok,
            ]);
            jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var),
                    jsast::member(slot, ptr::OFF),
                ),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, off.clone()),
                        jsast::string("number"),
                    ),
                    add_and_check,
                ),
            ])
        } else {
            jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(off_var),
                    jsast::member(slot, ptr::OFF),
                ),
                bounds_ok,
            ])
        };
        and(and(is_slot_obj, bind_buf), bind_off)
    } else {
        and(buf_ok, bounds_ok)
    };

    let (blk_guard, blk_id) = build_guarded_blk_check(cx, &buf, needs_blk_check);
    guard = and(guard, blk_guard);

    GuardedByteEndpoint {
        buf,
        off,
        fallback,
        guard,
        blk_id,
    }
}
