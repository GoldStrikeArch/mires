//! Phase 2C inline `core::slice::<impl [T]>::reverse`, `core::slice::reverse::revswap`,
//! `core::ptr::swap_nonoverlapping`, and primitive `core::slice::cmp` (`Ord::cmp` / `SliceOrd::compare`).

use mires_jir_ssa::repr::{Op, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::jir::semantic::{Callee, ItemId};
use rcgjs_object::jir::types::{IntRepr, TypeId, TypeKind};

use super::super::{value, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    /// Phase 2C: Lowers authenticated `core::slice::<impl [T]>::reverse` and
    /// `core::slice::reverse::revswap` to a tight inline two-pointer swap loop when element moves
    /// cannot observe `_boxes` tracking or raw byte views.
    pub(super) fn lower_slice_reverse(
        &mut self,
        op: &Op,
        callee: &Callee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Callee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        let core_ok = self.items.get(item).is_some_and(|e| e.is_core);
        let name = self.interns.str(*link_name).unwrap_or("");
        if core_ok && is_core_slice_cmp_link_name(name) {
            return self.lower_slice_cmp_inline(op, *item, args);
        }
        let (is_reverse, is_revswap) = if let Some(ascii) = self.ascii() {
            (
                ascii.is_slice_reverse(*item) || (core_ok && is_core_slice_reverse_link_name(name)),
                ascii.is_slice_revswap(*item) || (core_ok && is_core_slice_revswap_link_name(name)),
            )
        } else {
            (
                core_ok && is_core_slice_reverse_link_name(name),
                core_ok && is_core_slice_revswap_link_name(name),
            )
        };
        let is_swap_nonoverlapping = core_ok && is_core_ptr_swap_nonoverlapping_link_name(name);
        if !is_reverse && !is_revswap && !is_swap_nonoverlapping {
            return Ok(None);
        }
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        if is_swap_nonoverlapping {
            return self.lower_ptr_swap_nonoverlapping_inline(args);
        }
        if let Some(lowered) = self.lower_soa_slice_reverse(is_reverse, args)? {
            return Ok(Some(lowered));
        }

        if is_reverse {
            self.lower_slice_reverse_inline(args)
        } else {
            self.lower_slice_revswap_inline(args)
        }
    }

    fn slice_reverse_elem_is_zst(&self, elem_ty: TypeId) -> Option<bool> {
        let table = self.table;
        let desc = table.get(elem_ty)?;
        if !desc.layout.sized {
            return None;
        }
        if desc.layout.zst {
            return Some(true);
        }
        let peeled = table.peeled(elem_ty);
        if self.byte_views.raw_byte_derefs
            || !self.byte_views.elide_scale_scalar
            || !value::is_slot_pointee(table, peeled)
            || matches!(value::kind(table, peeled), Some(TypeKind::Array { .. }))
        {
            return None;
        }
        if table.is_indirect(peeled) && !self.can_inline_copy_one(elem_ty) {
            return None;
        }
        Some(false)
    }

    fn lower_slice_reverse_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [slice_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let slice_ty = table.peeled(self.ty_of(*slice_v)?);
        let Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) = value::kind(table, slice_ty)
        else {
            return Ok(None);
        };
        let Some(TypeKind::Slice(elem_ty)) = value::kind(table, *pointee) else {
            return Ok(None);
        };
        let Some(is_zst) = self.slice_reverse_elem_is_zst(*elem_ty) else {
            return Ok(None);
        };
        let slice_expr = self.expr_of(*slice_v)?;
        if is_zst {
            let mut setup = Vec::new();
            if !jsast::is_droppable(&slice_expr) {
                setup.push(jsast::expr_stmt(slice_expr));
            }
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut setup = Vec::new();
        let (buf_raw, off_raw, len_raw) = self.unpack_slice_triple(slice_expr, &mut setup);
        let b = if matches!(buf_raw, Expr::Ident(_)) {
            buf_raw
        } else {
            let (bb, id) = self.temp(buf_raw);
            setup.push(bb);
            id
        };
        let off_is_zero = matches!(off_raw, Expr::Num(v) if v == 0.0);
        let (bl, l) = self.temp(off_raw);
        setup.push(bl);
        let r_init = if off_is_zero {
            jsast::binary(jsast::BinOp::Sub, len_raw, jsast::num(1))
        } else {
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::binary(jsast::BinOp::Add, l.clone(), len_raw),
                jsast::num(1),
            )
        };
        let (br, r) = self.temp(r_init);
        setup.push(br);
        let (_, tmp) = self.temp(jsast::undefined());
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), r.clone()),
            vec![
                jsast::assign_stmt(tmp.clone(), jsast::index(b.clone(), l.clone())),
                jsast::assign_stmt(
                    jsast::index(b.clone(), l.clone()),
                    jsast::index(b.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::index(b, r.clone()), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    l,
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Sub,
                    r,
                    jsast::num(1),
                )),
            ],
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// `core::slice::reverse::revswap::<T>(a: *mut T | &mut [T], b: *mut T | &mut [T], n: usize)`
    fn lower_slice_revswap_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [a_v, b_v, n_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let revswap_elem = |v: ValueId| -> Res<Option<TypeId>> {
            let ty = table.peeled(self.ty_of(v)?);
            Ok(match value::kind(table, ty) {
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                }) => Some(*pointee),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: true,
                }) => match value::kind(table, table.peeled(*pointee)) {
                    Some(TypeKind::Slice(elem)) => Some(*elem),
                    _ => None,
                },
                _ => None,
            })
        };
        let (Some(elem_a), Some(elem_b)) = (revswap_elem(*a_v)?, revswap_elem(*b_v)?) else {
            return Ok(None);
        };
        if table.peeled(elem_a) != table.peeled(elem_b) {
            return Ok(None);
        }
        let Some(is_zst) = self.slice_reverse_elem_is_zst(elem_a) else {
            return Ok(None);
        };
        let a_expr = self.expr_of(*a_v)?;
        let b_expr = self.expr_of(*b_v)?;
        let n_expr = self.expr_of(*n_v)?;
        if is_zst {
            let mut setup = Vec::new();
            for expr in [a_expr, b_expr, n_expr] {
                if !jsast::is_droppable(&expr) {
                    setup.push(jsast::expr_stmt(expr));
                }
            }
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut setup = Vec::new();
        let (ab, ao) = self.unpack_revswap_slot(a_expr, &mut setup);
        let (bb, bo) = self.unpack_revswap_slot(b_expr, &mut setup);
        let n = if matches!(n_expr, Expr::Ident(_) | Expr::Num(_)) {
            n_expr
        } else {
            let (bn, id) = self.temp(n_expr);
            setup.push(bn);
            id
        };
        let (bl, l) = self.temp(ao);
        setup.push(bl);
        let (bend, end) = self.temp(jsast::binary(jsast::BinOp::Add, l.clone(), n.clone()));
        setup.push(bend);
        let (br, r) = self.temp(jsast::binary(
            jsast::BinOp::Sub,
            jsast::binary(jsast::BinOp::Add, bo, n),
            jsast::num(1),
        ));
        setup.push(br);
        let (_, tmp) = self.temp(jsast::undefined());
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), end),
            vec![
                jsast::assign_stmt(tmp.clone(), jsast::index(ab.clone(), l.clone())),
                jsast::assign_stmt(
                    jsast::index(ab, l.clone()),
                    jsast::index(bb.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::index(bb, r.clone()), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    l,
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Sub,
                    r,
                    jsast::num(1),
                )),
            ],
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// `core::ptr::swap_nonoverlapping::<T>(x: *mut T, y: *mut T, count: usize)`
    fn lower_ptr_swap_nonoverlapping_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [x_v, y_v, n_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let (
            Some(TypeKind::RawPointer {
                pointee: elem_x,
                mutable: true,
            }),
            Some(TypeKind::RawPointer {
                pointee: elem_y,
                mutable: true,
            }),
        ) = (
            value::kind(table, table.peeled(self.ty_of(*x_v)?)),
            value::kind(table, table.peeled(self.ty_of(*y_v)?)),
        )
        else {
            return Ok(None);
        };
        if table.peeled(*elem_x) != table.peeled(*elem_y) {
            return Ok(None);
        }
        let Some(is_zst) = self.slice_reverse_elem_is_zst(*elem_x) else {
            return Ok(None);
        };
        let x_expr = self.expr_of(*x_v)?;
        let y_expr = self.expr_of(*y_v)?;
        let n_expr = self.expr_of(*n_v)?;
        if is_zst {
            let mut setup = Vec::new();
            for expr in [x_expr, y_expr, n_expr] {
                if !jsast::is_droppable(&expr) {
                    setup.push(jsast::expr_stmt(expr));
                }
            }
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut setup = Vec::new();
        let x_id = if matches!(x_expr, Expr::Ident(_)) {
            x_expr
        } else {
            let (bx, id) = self.temp(x_expr);
            setup.push(bx);
            id
        };
        let y_id = if matches!(y_expr, Expr::Ident(_)) {
            y_expr
        } else {
            let (by, id) = self.temp(y_expr);
            setup.push(by);
            id
        };
        let n = if matches!(n_expr, Expr::Ident(_) | Expr::Num(_)) {
            n_expr
        } else {
            let (bn, id) = self.temp(n_expr);
            setup.push(bn);
            id
        };
        let mut loop_body = Vec::new();
        let (xb, xo) = self.unpack_revswap_slot(x_id, &mut loop_body);
        let (yb, yo) = self.unpack_revswap_slot(y_id, &mut loop_body);
        let (bl, l) = self.temp(xo);
        loop_body.push(bl);
        let (bend, end) = self.temp(jsast::binary(jsast::BinOp::Add, l.clone(), n.clone()));
        loop_body.push(bend);
        let (br, r) = self.temp(yo);
        loop_body.push(br);
        let (_, tmp) = self.temp(jsast::undefined());
        loop_body.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), end),
            vec![
                jsast::assign_stmt(tmp.clone(), jsast::index(xb.clone(), l.clone())),
                jsast::assign_stmt(
                    jsast::index(xb, l.clone()),
                    jsast::index(yb.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::index(yb, r.clone()), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    l,
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    r,
                    jsast::num(1),
                )),
            ],
        ));
        if matches!(n, Expr::Num(v) if v > 0.0) {
            setup.extend(loop_body);
        } else if !matches!(n, Expr::Num(v) if v == 0.0) {
            setup.push(jsast::if_else(
                jsast::binary(jsast::BinOp::StrictNe, n, jsast::num(0)),
                loop_body,
                Vec::new(),
            ));
        }
        Ok(Some(Lowered::Done(setup)))
    }

    /// Direct lexicographical Smi comparison loop for authenticated
    /// `core::slice::cmp::<impl Ord for [T]>::cmp` and `<T as SliceOrd>::compare` on unpeeled
    /// `<= 32`-bit `IntRepr::Number` integer and `char` slices (eliminating `SliceOrd::compare`'s
    /// `chaining_impl` closure call `$a8(void 0, e, f)` and 3-way ternary on equal elements).
    fn lower_slice_cmp_inline(
        &mut self,
        op: &Op,
        item: ItemId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.abi.is_some_and(|abi| {
            abi.call_signature(item)
                .is_some_and(|sig| sig.result.is_some())
        }) {
            return Ok(None);
        }
        let [a_v, b_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        if self.byte_view(*a_v).is_some() || self.byte_view(*b_v).is_some() {
            return Ok(None);
        }
        let table = self.table;
        let slice_elem = |v: ValueId| -> Res<Option<TypeId>> {
            let ty = table.peeled(self.ty_of(v)?);
            let Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) = value::kind(table, ty)
            else {
                return Ok(None);
            };
            Ok(match value::kind(table, table.peeled(*pointee)) {
                Some(TypeKind::Slice(elem)) => Some(*elem),
                _ => None,
            })
        };
        let (Some(elem_a), Some(elem_b)) = (slice_elem(*a_v)?, slice_elem(*b_v)?) else {
            return Ok(None);
        };
        // Never peel `elem_a`: a transparent newtype over a primitive integer may define custom `Ord`.
        if elem_a != elem_b {
            return Ok(None);
        }
        let Some(desc) = table.get(elem_a) else {
            return Ok(None);
        };
        let is_plain_num_scalar = desc.layout.sized
            && !desc.layout.zst
            && !desc.js.is_indirect
            && matches!(
                desc.kind,
                TypeKind::Char | TypeKind::Integer { bits: ..=32, .. }
            )
            && (!matches!(desc.kind, TypeKind::Integer { .. })
                || desc.js.int.is_some_and(|i| i.repr == IntRepr::Number));
        if !is_plain_num_scalar
            || self.byte_views.raw_byte_derefs
            || !self.byte_views.elide_scale_scalar
            || !value::is_slot_pointee(table, elem_a)
        {
            return Ok(None);
        }
        let ordering_ty = self.ty_of(res)?;
        let variants = table.variants(table.peeled(ordering_ty));
        if variants.len() != 3 || variants.iter().any(|v| !v.fields.is_empty()) {
            return Ok(None);
        }
        let variant_expr = |target: &str| -> Option<Expr> {
            let idx = variants
                .iter()
                .position(|v| value::variant_name(self.interns, v) == target)?;
            value::enum_value(table, self.interns, ordering_ty, idx as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) = (
            variant_expr("Less"),
            variant_expr("Equal"),
            variant_expr("Greater"),
        ) else {
            return Ok(None);
        };

        let a_expr = self.expr_of(*a_v)?;
        let b_expr = self.expr_of(*b_v)?;
        let mut setup = Vec::new();
        let (ab_raw, ao_raw, al_raw) = self.unpack_slice_triple(a_expr, &mut setup);
        let ab = self.bind_atom(ab_raw, &mut setup);
        let ao = self.bind_atom(ao_raw, &mut setup);
        let al = self.bind_atom(al_raw, &mut setup);
        let (bb_raw, bo_raw, bl_raw) = self.unpack_slice_triple(b_expr, &mut setup);
        let bb = self.bind_atom(bb_raw, &mut setup);
        let bo = self.bind_atom(bo_raw, &mut setup);
        let bl = self.bind_atom(bl_raw, &mut setup);

        let (bn, n) = self.temp(jsast::cond(
            jsast::binary(jsast::BinOp::Lt, al.clone(), bl.clone()),
            al.clone(),
            bl.clone(),
        ));
        setup.push(bn);
        let (bi, i) = self.temp(jsast::num(0));
        setup.push(bi);
        let (_, r) = self.temp(jsast::undefined());
        let (_, x) = self.temp(jsast::undefined());
        let (_, y) = self.temp(jsast::undefined());
        let a_idx = if matches!(ao, Expr::Num(v) if v == 0.0) {
            i.clone()
        } else {
            jsast::binary(jsast::BinOp::Add, ao, i.clone())
        };
        let b_idx = if matches!(bo, Expr::Num(v) if v == 0.0) {
            i.clone()
        } else {
            jsast::binary(jsast::BinOp::Add, bo, i.clone())
        };
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, i.clone(), n.clone()),
            vec![
                jsast::assign_stmt(x.clone(), jsast::index(ab, a_idx)),
                jsast::assign_stmt(y.clone(), jsast::index(bb, b_idx)),
                jsast::if_(
                    jsast::binary(jsast::BinOp::StrictNe, x.clone(), y.clone()),
                    vec![
                        jsast::assign_stmt(
                            r.clone(),
                            jsast::cond(
                                jsast::binary(jsast::BinOp::Lt, x, y),
                                less.clone(),
                                greater.clone(),
                            ),
                        ),
                        Stmt::Break(None),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i.clone(),
                    jsast::num(1),
                )),
            ],
        ));
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictEq, i, n),
            vec![jsast::assign_stmt(
                r.clone(),
                jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, al.clone(), bl.clone()),
                    less,
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, al, bl),
                        equal,
                        greater,
                    ),
                ),
            )],
        ));
        Ok(Some(Lowered::Value(setup, r)))
    }

    fn unpack_slice_triple(
        &mut self,
        slice_expr: Expr,
        setup: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr) {
        match slice_expr {
            Expr::Object(ref entries) if entries.len() == 3 => {
                let find = |k: &str| {
                    entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map(|(_, ev)| ev.clone())
                };
                if let (Some(b), Some(o), Some(l)) =
                    (find(ptr::BUF), find(ptr::OFF), find(ptr::LEN))
                {
                    (b, o, l)
                } else {
                    let (bs, s) = self.temp(slice_expr);
                    setup.push(bs);
                    (
                        ptr::slot_buf(s.clone()),
                        ptr::slot_off(s.clone()),
                        ptr::slot_len(s),
                    )
                }
            }
            Expr::Ident(_) => (
                ptr::slot_buf(slice_expr.clone()),
                ptr::slot_off(slice_expr.clone()),
                ptr::slot_len(slice_expr),
            ),
            other => {
                let (bs, s) = self.temp(other);
                setup.push(bs);
                (
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                )
            }
        }
    }

    fn unpack_revswap_slot(&mut self, slot: Expr, setup: &mut Vec<Stmt>) -> (Expr, Expr) {
        let mut extra_len = None;
        let (buf_raw, off_raw) = match slot {
            Expr::Object(ref entries) if entries.len() == 2 || entries.len() == 3 => {
                let find = |k: &str| {
                    entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map(|(_, ev)| ev.clone())
                };
                if let (Some(b), Some(o)) = (find(ptr::BUF), find(ptr::OFF)) {
                    if entries.len() == 2 {
                        (b, o)
                    } else if let Some(l) = find(ptr::LEN) {
                        extra_len = Some(l);
                        (b, o)
                    } else {
                        let (bs, s) = self.temp(slot);
                        setup.push(bs);
                        (ptr::slot_buf(s.clone()), ptr::slot_off(s))
                    }
                } else {
                    let (bs, s) = self.temp(slot);
                    setup.push(bs);
                    (ptr::slot_buf(s.clone()), ptr::slot_off(s))
                }
            }
            Expr::Ident(_) => (ptr::slot_buf(slot.clone()), ptr::slot_off(slot)),
            other => {
                let (bs, s) = self.temp(other);
                setup.push(bs);
                (ptr::slot_buf(s.clone()), ptr::slot_off(s))
            }
        };
        let b = if matches!(buf_raw, Expr::Ident(_)) {
            buf_raw
        } else {
            let (bb, id) = self.temp(buf_raw);
            setup.push(bb);
            id
        };
        let off = if let Some(l) = extra_len {
            let o = self.bind_atom(off_raw, setup);
            if !jsast::is_droppable(&l) {
                setup.push(jsast::expr_stmt(l));
            }
            o
        } else {
            off_raw
        };
        (b, off)
    }
}

fn has_16_hex_hash_or_clone(s: &str) -> bool {
    if s.len() < 16 || !s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let tail = &s[16..];
    tail.is_empty()
        || tail == "$fstr"
        || tail
            .strip_prefix("$n")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

fn is_impl_method_tail(rest: &str, suffix: &str) -> bool {
    if let Some(hash) = rest.strip_prefix(suffix) {
        return has_16_hex_hash_or_clone(hash);
    }
    let Some((digits, hash)) = rest.split_once(suffix) else {
        return false;
    };
    let Some(digits) = digits.strip_suffix('_') else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && has_16_hex_hash_or_clone(hash)
}

fn is_core_slice_reverse_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    if let Some(hash) = rest.strip_prefix("reverse$h") {
        return has_16_hex_hash_or_clone(hash);
    }
    for sep in ["_reverse$h", "$reverse$h"] {
        if let Some((digits, hash)) = rest.split_once(sep) {
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && has_16_hex_hash_or_clone(hash)
            {
                return true;
            }
        }
    }
    false
}

fn is_core_slice_revswap_link_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("core$slice$reverse$revswap$h") {
        return has_16_hex_hash_or_clone(rest);
    }
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "reverse$revswap$h")
}

fn is_core_ptr_swap_nonoverlapping_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$ptr$swap_nonoverlapping$h") else {
        return false;
    };
    has_16_hex_hash_or_clone(rest)
}

fn is_core_slice_cmp_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$cmp$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "cmp$h") || is_impl_method_tail(rest, "compare$h")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{Availability, ItemKind, ItemSummary, JsName, Linkage, SemanticKey};
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, CallSemantic, Callee, DefinitionId, ItemId,
        Signature,
    };
    use rcgjs_object::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeMeta,
    };
    use rcgjs_object::jir::ItemClass;
    use rcgjs_object::object::BlobRef;

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: IntRepr::Number,
            }),
            _ => None,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let byte_element = matches!(kind, TypeKind::Integer { bits: 8, .. });
        let pointer_form = matches!(kind, TypeKind::RawPointer { .. }).then_some(PointerForm::Slot);
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element,
                pointer_form,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    #[test]
    fn link_name_matchers_accept_authenticated_shapes_and_reject_malformed() {
        assert!(is_core_ptr_swap_nonoverlapping_link_name(
            "core$ptr$swap_nonoverlapping$h0123456789abcdef"
        ));
        assert!(!is_core_ptr_swap_nonoverlapping_link_name(
            "core$ptr$swap_nonoverlapping$h1234"
        ));
        assert!(!is_core_ptr_swap_nonoverlapping_link_name(
            "user$ptr$swap_nonoverlapping$h0123456789abcdef"
        ));
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_0_reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_0$reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_0_reverse$h0123456789abcdef$n1"
        ));
        assert!(!is_core_slice_reverse_link_name(
            "user$slice$impl_0_reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_revswap_link_name(
            "core$slice$reverse$revswap$h0123456789abcdef"
        ));
        assert!(is_core_slice_revswap_link_name(
            "core$slice$impl_reverse$revswap$h0123456789abcdef"
        ));
        assert!(is_core_slice_revswap_link_name(
            "core$slice$impl_0_reverse$revswap$h0123456789abcdef"
        ));
        assert!(!is_core_slice_revswap_link_name(
            "core$slice$impl_abc_reverse$revswap$h0123456789abcdef"
        ));
        assert!(is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_cmp$h0123456789abcdef"
        ));
        assert!(is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_0_cmp$h0123456789abcdef"
        ));
        assert!(is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_compare$h0123456789abcdef"
        ));
        assert!(is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_12_compare$h0123456789abcdef$n2"
        ));
        assert!(!is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_0cmp$h0123456789abcdef"
        ));
        assert!(!is_core_slice_cmp_link_name(
            "user$slice$cmp$impl_0_cmp$h0123456789abcdef"
        ));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained MIR fixture covering positive, ZST, and fail-closed cases"
    )]
    fn ptr_swap_nonoverlapping_inlines_for_authenticated_core_and_fails_closed_otherwise() {
        let mut interns = Interns::new();
        let swap_link = "core$ptr$swap_nonoverlapping$h0123456789abcdef";
        let swap_sym = interns.intern_str(swap_link);

        let t_unit = TypeId(1);
        let t_i32 = TypeId(2);
        let t_usize = TypeId(3);
        let t_u8 = TypeId(4);
        let t_arr4 = TypeId(5);
        let t_ptr_i32 = TypeId(6);
        let t_ptr_unit = TypeId(7);
        let t_ptr_arr4 = TypeId(8);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Array {
                element: t_u8,
                length: 4,
            },
            4,
        ));
        for (id, pointee) in [(6, t_i32), (7, t_unit), (8, t_arr4)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                4,
            ));
        }

        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 55,
            },
            instantiation: 1,
        };
        let lower_case = |name: &str, ptr_ty: TypeId, is_core: bool, bv: ByteViewPlan| -> String {
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![ptr_ty, ptr_ty, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                cells: IndexVec::new(),
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: ptr_ty,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: ptr_ty,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: t_usize,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    id: RBlockId(0),
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: Callee::Direct {
                                item: callee_item,
                                link_name: swap_sym,
                            },
                            function: None,
                            args: vec![ValueId(0), ValueId(1), ValueId(2)],
                            track_caller: rcgjs_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                            host: None,
                        },
                    }],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body {
                item: func.item,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let summary = ItemSummary {
                key: SemanticKey {
                    link_name: name.to_owned(),
                    item: None,
                },
                body_hash: None,
                semantic_hash: None,
                availability: Availability::Available,
                deps: Vec::new(),
                abi: None,
                physical: None,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                order: None,
                dts: false,
                fallback: BlobRef {
                    offset: 0,
                    clen: 0,
                    ulen: 0,
                },
                body: None,
                origin: None,
                estimated_bytes: 0,
                class: ItemClass::default(),
            };
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: swap_link.to_owned(),
                    params: 3,
                    abi_known: true,
                    result: Some(t_unit),
                    arguments: vec![ptr_ty, ptr_ty, t_usize],
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = Opts {
                optimizer: crate::opts::OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: false,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                bigints: None,
                byte_views: bv,
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
                track_panic_unwind: false,
            };
            let carriers = crate::opt::observed_carriers(&func);
            let verified = func
                .into_verified_carriers::<crate::jir::repr::AnyStage>(input.table, carriers)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let clean_bv = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };
        // 1. Authenticated `core::ptr::swap_nonoverlapping::<i32>` lowers inline with `!== 0` guard.
        let js_i32 = lower_case("swap_i32", t_ptr_i32, true, clean_bv);
        assert!(
            js_i32.contains("while (") && js_i32.contains("!== 0") && !js_i32.contains(swap_link),
            "must inline typed swap loop: {js_i32}"
        );
        // 2. ZST `swap_nonoverlapping::<()>` is elided completely.
        let js_zst = lower_case("swap_zst", t_ptr_unit, true, clean_bv);
        assert!(
            !js_zst.contains("while (") && !js_zst.contains(swap_link),
            "ZST swap must be elided: {js_zst}"
        );
        // 3. Fail-closed: non-core callee MUST NOT inline.
        let js_non_core = lower_case("swap_user", t_ptr_i32, false, clean_bv);
        assert!(js_non_core.contains(swap_link), "{js_non_core}");
        // 4. Fail-closed: `raw_byte_derefs = true` or `!elide_scale_scalar` MUST NOT inline.
        let js_raw_bv = lower_case(
            "swap_raw_bv",
            t_ptr_i32,
            true,
            ByteViewPlan {
                raw_byte_derefs: true,
                elide_scale_scalar: true,
            },
        );
        assert!(js_raw_bv.contains(swap_link), "{js_raw_bv}");
        let js_no_elide = lower_case(
            "swap_no_elide",
            t_ptr_i32,
            true,
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: false,
            },
        );
        assert!(js_no_elide.contains(swap_link), "{js_no_elide}");
        // 5. Fail-closed: array pointee `[u8; 4]` (window slot risk) MUST NOT inline.
        let js_arr = lower_case("swap_arr", t_ptr_arr4, true, clean_bv);
        assert!(js_arr.contains(swap_link), "{js_arr}");

        // Execute the inline i32 swap in Node (both n=3 and n=0 dangling).
        let script = format!(
            "{js_i32}\n\
             const a = new Int32Array([1, 2, 3, 4, 5]);\n\
             const b = new Int32Array([10, 20, 30, 40, 50]);\n\
             swap_i32({{ $b: a, $o: 1 }}, {{ $b: b, $o: 2 }}, 3);\n\
             if (a[0] !== 1 || a[1] !== 30 || a[2] !== 40 || a[3] !== 50 || a[4] !== 5) throw new Error('a: ' + a);\n\
             if (b[0] !== 10 || b[1] !== 20 || b[2] !== 2 || b[3] !== 3 || b[4] !== 4) throw new Error('b: ' + b);\n\
             swap_i32(4, 4, 0);\n\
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

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture verifying mut-slice revswap and primitive slice::cmp"
    )]
    fn mut_slice_revswap_and_primitive_slice_cmp_inline_and_fail_closed() {
        use rcgjs_object::jir::types::{
            EnumRepr, FieldDescriptor, FieldKey, NominalForm, VariantDescriptor,
        };

        let mut interns = Interns::new();
        let revswap_link = "core$slice$impl_0_reverse$revswap$h0123456789abcdef";
        let revswap_sym = interns.intern_str(revswap_link);
        let cmp_link = "core$slice$cmp$impl_0_cmp$h0123456789abcdef";
        let cmp_sym = interns.intern_str(cmp_link);
        let less_sym = interns.intern_str("Less");
        let eq_sym = interns.intern_str("Equal");
        let greater_sym = interns.intern_str("Greater");
        let wrap_sym = interns.intern_str("RevU16");

        let t_unit = TypeId(1);
        let t_u16 = TypeId(2);
        let t_i32 = TypeId(3);
        let t_usize = TypeId(4);
        let t_rev_u16 = TypeId(5);
        let t_slice_u16 = TypeId(6);
        let t_slice_i32 = TypeId(7);
        let t_slice_rev = TypeId(8);
        let t_ref_u16 = TypeId(9);
        let t_ref_i32 = TypeId(10);
        let t_ref_rev = TypeId(11);
        let t_mut_u16 = TypeId(12);
        let t_ord = TypeId(13);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 16,
            },
            2,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
        ));
        // Transparent newtype over `u16`: `peeled == t_u16`, unpeeled `TypeKind::Adt`.
        let mut rev_desc = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 77,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: wrap_sym,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u16,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            2,
        );
        rev_desc.js.peeled = t_u16;
        rev_desc.js.transparent = Some(crate::jir::types::TransparentField {
            field: 0,
            ty: t_u16,
        });
        interns.types.insert(rev_desc);

        for (id, elem) in [(6, t_u16), (7, t_i32), (8, t_rev_u16)] {
            let mut sd = mk_desc(id, TypeKind::Slice(elem), 0);
            sd.layout.sized = false;
            sd.layout.size = None;
            sd.layout.zst = false;
            interns.types.insert(sd);
        }
        for (id, pointee, mutable) in [
            (9, t_slice_u16, false),
            (10, t_slice_i32, false),
            (11, t_slice_rev, false),
            (12, t_slice_u16, true),
        ] {
            let mut rd = mk_desc(id, TypeKind::Reference { pointee, mutable }, 8);
            rd.js.pointer_form = Some(PointerForm::FatSlice);
            interns.types.insert(rd);
        }
        let mut ord_desc = mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                form: NominalForm::Enum,
                args: Vec::new(),
                variants: vec![
                    VariantDescriptor {
                        name: less_sym,
                        fields: Vec::new(),
                        logical_discr: -1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: eq_sym,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: greater_sym,
                        fields: Vec::new(),
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            1,
        );
        ord_desc.js.enum_repr = Some(EnumRepr::Number {
            bits: 8,
            signed: true,
        });
        ord_desc.js.is_primitive_enum = true;
        interns.types.insert(ord_desc);

        let clean_bv = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };
        let lower_fn = |name: &str,
                        callee_item: ItemId,
                        callee_name: &str,
                        is_core: bool,
                        func: &Func,
                        bv: ByteViewPlan|
         -> String {
            let body = Body {
                item: func.item,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let summary = ItemSummary {
                key: SemanticKey {
                    link_name: name.to_owned(),
                    item: None,
                },
                body_hash: None,
                semantic_hash: None,
                availability: Availability::Available,
                deps: Vec::new(),
                abi: None,
                physical: None,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                order: None,
                dts: false,
                fallback: BlobRef {
                    offset: 0,
                    clen: 0,
                    ulen: 0,
                },
                body: None,
                origin: None,
                estimated_bytes: 0,
                class: ItemClass::default(),
            };
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: callee_name.to_owned(),
                    params: func.sig.arguments.len(),
                    abi_known: true,
                    result: Some(func.sig.result),
                    arguments: func.sig.arguments.clone(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = Opts {
                optimizer: crate::opts::OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: false,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                bigints: None,
                byte_views: bv,
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. `&mut [u16]` revswap (nightly signature) lowers inline and executes accurately.
        let revswap_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 60,
            },
            instantiation: 1,
        };
        let revswap_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_mut_u16, t_mut_u16, t_usize],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_mut_u16,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_mut_u16,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_usize,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: revswap_item,
                            link_name: revswap_sym,
                        },
                        function: None,
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: rcgjs_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };
        let js_revswap = lower_fn(
            "revswap_u16",
            revswap_item,
            revswap_link,
            true,
            &revswap_func,
            clean_bv,
        );
        assert!(
            js_revswap.contains("while (") && !js_revswap.contains(revswap_link),
            "expected &mut [u16] revswap to lower inline:\n{js_revswap}"
        );

        // 2. Primitive `&[u16]` and `&[i32]` `slice::cmp` lower inline; non-core, newtype, and
        //    `raw_byte_derefs` fail closed.
        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 61,
            },
            instantiation: 1,
        };
        let mk_cmp_func = |slice_ty: TypeId| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![slice_ty, slice_ty],
                result: t_ord,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            params: vec![ValueId(0), ValueId(1)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: slice_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: slice_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_ord,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: cmp_item,
                            link_name: cmp_sym,
                        },
                        function: None,
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: rcgjs_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                }],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };

        let js_cmp_u16 = lower_fn(
            "cmp_u16",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_u16),
            clean_bv,
        );
        assert!(
            js_cmp_u16.contains("while (") && !js_cmp_u16.contains(cmp_link),
            "expected &[u16] slice::cmp to lower inline:\n{js_cmp_u16}"
        );
        let js_cmp_i32 = lower_fn(
            "cmp_i32",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_i32),
            clean_bv,
        );
        assert!(
            js_cmp_i32.contains("while (") && !js_cmp_i32.contains(cmp_link),
            "expected &[i32] slice::cmp to lower inline:\n{js_cmp_i32}"
        );
        let js_cmp_non_core = lower_fn(
            "cmp_user",
            cmp_item,
            cmp_link,
            false,
            &mk_cmp_func(t_ref_u16),
            clean_bv,
        );
        assert!(js_cmp_non_core.contains(cmp_link), "{js_cmp_non_core}");
        let js_cmp_newtype = lower_fn(
            "cmp_newtype",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_rev),
            clean_bv,
        );
        assert!(
            js_cmp_newtype.contains(cmp_link),
            "transparent newtype over u16 must fail closed:\n{js_cmp_newtype}"
        );
        let js_cmp_raw_bv = lower_fn(
            "cmp_raw_bv",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_u16),
            ByteViewPlan {
                raw_byte_derefs: true,
                elide_scale_scalar: true,
            },
        );
        assert!(js_cmp_raw_bv.contains(cmp_link), "{js_cmp_raw_bv}");

        let script = format!(
            "{js_revswap}\n{js_cmp_u16}\n{js_cmp_i32}\n\
             const arr = new Uint16Array([1, 2, 3, 4, 5]);\n\
             revswap_u16({{ $b: arr, $o: 0, $l: 2 }}, {{ $b: arr, $o: 3, $l: 2 }}, 2);\n\
             if (arr[0] !== 5 || arr[1] !== 4 || arr[2] !== 3 || arr[3] !== 2 || arr[4] !== 1) throw new Error('rev: ' + arr);\n\
             const mk = (b, o, l) => ({{ $b: b, $o: o, $l: l }});\n\
             const u1 = new Uint16Array([10, 20, 30]);\n\
             const u2 = new Uint16Array([10, 20, 30, 40]);\n\
             const u3 = new Uint16Array([10, 25]);\n\
             if (cmp_u16(mk(u1, 0, 0), mk(u2, 0, 0)) !== 0) throw new Error('empty');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u2, 0, 3)) !== 0) throw new Error('eq');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u2, 0, 4)) !== -1) throw new Error('prefix<');\n\
             if (cmp_u16(mk(u2, 0, 4), mk(u1, 0, 3)) !== 1) throw new Error('prefix>');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u3, 0, 2)) !== -1) throw new Error('elem<');\n\
             if (cmp_u16(mk(u3, 0, 2), mk(u1, 0, 3)) !== 1) throw new Error('elem>');\n\
             if (cmp_u16(mk(u2, 1, 2), mk(u1, 1, 2)) !== 0) throw new Error('off-eq');\n\
             const i1 = new Int32Array([-5, 0]);\n\
             const i2 = new Int32Array([1, 0]);\n\
             if (cmp_i32(mk(i1, 0, 2), mk(i2, 0, 2)) !== -1) throw new Error('i32<');\n\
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
