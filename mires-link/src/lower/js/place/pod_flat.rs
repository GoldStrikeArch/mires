//! `PodFlat` dynamic bounds guards and flat byte-subslice read/write helpers.

use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::types::TypeId;
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, JsCx};
use super::{flat_offset_const, flat_offset_expr};

impl<'a> JsCx<'a> {
    pub(in crate::lower::js) fn pod_flat_guard_buf_expr(
        &mut self,
        buf: Expr,
        expected_len: Option<u64>,
        off: Expr,
        width: u64,
        detail: &str,
    ) -> super::super::ptr::SlotParts {
        let (mut seq, b_id) = if matches!(&buf, Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(&off)
        {
            (Vec::new(), buf)
        } else {
            let tmp = self.alloc_temp();
            (
                vec![jsast::assign(jsast::AssignTarget::ident(tmp.clone()), buf)],
                jsast::id(tmp),
            )
        };
        let o_id = self.bind_atom_seq(&mut seq, off);
        let mut cond = jsast::binary(BinOp::Ne, b_id.clone(), Expr::Null);
        let b_len = jsast::member(b_id.clone(), "length");
        if let Some(len) = expected_len {
            cond = jsast::binary(
                BinOp::And,
                cond,
                jsast::binary(BinOp::StrictEq, b_len.clone(), jsast::num(len as f64)),
            );
        }
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::binary(BinOp::Ge, o_id.to_expr(), jsast::num(0.0)),
        );
        let upper_ok = if width <= 1 {
            jsast::binary(BinOp::Lt, o_id.to_expr(), b_len)
        } else {
            let end = flat_offset_const(o_id.to_expr(), width);
            jsast::binary(BinOp::Le, end, b_len)
        };
        cond = jsast::binary(BinOp::And, cond, upper_ok);
        seq.push(dynamic_witness::js_shadow_abort_expr(
            WitnessPass::PodFlat,
            detail,
            cond,
        ));
        seq.push(b_id);
        super::super::ptr::SlotParts::new(jsast::seq(seq), o_id.into_expr())
    }

    /// Wraps a dynamic index projection into a `FlatSub` with a `PodFlat` dynamic shadow witness
    /// verifying `0 <= idx < width` and `0 <= off + idx < buf.length`.
    pub(super) fn pod_flat_guard_index_expr(
        &mut self,
        buf: Expr,
        off: Expr,
        index: Expr,
        width: u64,
        detail: &str,
    ) -> super::super::ptr::SlotParts {
        let mut seq = Vec::with_capacity(5);
        let b_id = if matches!(&buf, Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(&off)
            && !super::super::ast_util::expr_has_side_effect(&index)
        {
            buf
        } else {
            let tmp = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(tmp.clone()), buf));
            jsast::id(tmp)
        };
        let i_id = self.bind_atom_seq(&mut seq, index);
        let total_off = flat_offset_expr(off, i_id.to_expr());
        let o_id = self.bind_atom_seq(&mut seq, total_off);
        let b_len = jsast::member(b_id.clone(), "length");
        let cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ne, b_id.clone(), Expr::Null),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, i_id.to_expr(), jsast::num(0.0)),
                    jsast::binary(BinOp::Lt, i_id.into_expr(), jsast::num(width as f64)),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, o_id.to_expr(), jsast::num(0.0)),
                jsast::binary(BinOp::Lt, o_id.to_expr(), b_len),
            ),
        );
        seq.push(dynamic_witness::js_shadow_abort_expr(
            WitnessPass::PodFlat,
            detail,
            cond,
        ));
        seq.push(b_id);
        super::super::ptr::SlotParts::new(jsast::seq(seq), o_id.into_expr())
    }

    pub(in crate::lower::js) fn read_flat_sub(
        &mut self,
        buf: Expr,
        off: Expr,
        width: u64,
        ty: TypeId,
    ) -> Expr {
        let (mut pre, buf_tail) = super::super::ptr::peel_seq(buf);
        if self.plans.byte_views.raw_byte_derefs() {
            let raw_read = shim_call(
                ShimHelper::ReadArray,
                vec![
                    ptr::window_slot(buf_tail, off, width),
                    jsast::num(width as f64),
                ],
            );
            let read_expr = if let Some(layout) = self.pod_flat_layout(ty) {
                self.coerce_pod_flat_typed_array(raw_read, layout.elem)
            } else {
                raw_read
            };
            return super::super::ptr::sequenced_vec(pre, read_expr);
        }
        let pod_elem = self.pod_flat_layout(ty).map(|l| l.elem);
        let b = if pod_elem.is_some() {
            let (buf_setup, b) = self.reread(buf_tail, &[]);
            if let Some(s) = buf_setup {
                pre.push(s);
            }
            b
        } else {
            buf_tail
        };
        let o = if matches!(off, Expr::Num(_) | Expr::Ident(_)) {
            off
        } else {
            let (off_setup, o) = self.reread(off, &[]);
            if let Some(s) = off_setup {
                pre.push(s);
            }
            o
        };
        let end = flat_offset_const(o.clone(), width);
        let slice_call = jsast::method_call(b.clone(), "slice", vec![o, end]);
        let expr = if let Some(elem) = pod_elem {
            let is_view = jsast::call(jsast::member(jsast::id("ArrayBuffer"), "isView"), vec![b]);
            let coerced = jsast::new(jsast::id(elem.ta_ctor()), vec![slice_call.clone()]);
            jsast::cond(is_view, slice_call, coerced)
        } else {
            slice_call
        };
        super::super::ptr::sequenced_vec(pre, expr)
    }

    pub(in crate::lower::js) fn write_flat_sub_stmts(
        &mut self,
        buf: Expr,
        off: Expr,
        width: u64,
        value: Expr,
    ) -> Vec<Stmt> {
        let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
        let mut stmts: Vec<Stmt> = pre.into_iter().map(jsast::expr_stmt).collect();
        if width == 0 {
            if !jsast::is_droppable(&buf_tail) {
                stmts.push(jsast::expr_stmt(buf_tail));
            }
            if !jsast::is_droppable(&off) {
                stmts.push(jsast::expr_stmt(off));
            }
            if !jsast::is_droppable(&value) {
                stmts.push(jsast::expr_stmt(value));
            }
            return stmts;
        }
        if self.plans.byte_views.raw_byte_derefs() {
            stmts.push(jsast::expr_stmt(shim_call(
                ShimHelper::WriteArray,
                vec![ptr::window_slot(buf_tail, off, width), value],
            )));
            return stmts;
        }
        let b = if matches!(buf_tail, Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(&off)
            && !super::super::ast_util::expr_has_side_effect(&value)
        {
            buf_tail
        } else {
            let (bind, id) = self.temp(buf_tail);
            stmts.push(bind);
            id
        };
        let o = if matches!(off, Expr::Num(_) | Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(&value)
        {
            off
        } else {
            let (bind, id) = self.temp(off);
            stmts.push(bind);
            id
        };
        let v = self.bind_atom(&mut stmts, value);
        let is_view = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![b.clone()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            b.clone(),
            "set",
            vec![v.to_expr(), o.clone()],
        ))];
        let slow = vec![jsast::expr_stmt(shim_call(
            ShimHelper::WriteArray,
            vec![ptr::window_slot(b, o, width), v.into_expr()],
        ))];
        stmts.push(jsast::if_else(is_view, fast, slow));
        stmts
    }

    pub(in crate::lower::js) fn coerce_pod_flat_typed_array(
        &mut self,
        expr: Expr,
        elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Expr {
        let (setup, r) = self.reread(expr, &[]);
        let is_view = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![r.clone()],
        );
        let coerced = jsast::new(jsast::id(elem.ta_ctor()), vec![r.clone()]);
        super::super::ptr::sequenced(setup, jsast::cond(is_view, r, coerced))
    }
}
