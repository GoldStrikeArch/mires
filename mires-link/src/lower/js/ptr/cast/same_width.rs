//! Same-width direct pointer, function-pointer, `Option<Ptr>`, and structural field value
//! conversion lowering.

use std::collections::BTreeSet;

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr;
use mires_object::jir::types::{AdtKind, FloatWidth, IntRepr, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::value::{self, is_slot_pointee, size_of};
use super::super::super::{pod_codec, shim_call, JsCx, Res};
use super::super::cast_aggregate::has_distinct_indirect_field_shape;
use super::repr::{
    bool_to_byte_arrow, byte_to_bool_arrow, direct_reprs_differ, f32_from_u32_expr,
    fn_to_int32_arrow, identity_arrow, int32_to_fn_arrow, int_mask_arrow, is_struct_vs_array_pair,
    live_writeback_proxy_with_action, other_is_none_cond, pod_view_direct, pod_view_direct_tagged,
    pod_view_maybe_direct, pointee_reprs_differ, ptr_option_info, raw_to_fn_arrow,
    u32_from_f32_expr, undef_guarded_arrow, undef_guarded_expr_arrow, wide_pointee_reprs_differ,
    wrap_pod_arrow_undef, DirectRepr, PtrOptionInfo,
};
use super::{CastMaterialization, ThinPtrConv, CAST_DEPTH};

pub(super) struct SameWidthDirectCast<'a> {
    pub(super) to_pointee: TypeId,
    pub(super) from: TypeId,
    pub(super) to: TypeId,
    pub(super) size: u64,
    pub(super) value: &'a Expr,
    pub(super) depth: u32,
}

fn bind_undef_guarded(body: Expr, input: Expr) -> Expr {
    jsast::call(
        jsast::arrow(
            vec!["$f".to_owned()],
            jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$f"), jsast::undefined()),
                jsast::undefined(),
                body,
            ),
        ),
        vec![input],
    )
}

fn wrap_tagged_nested(
    opt: &PtrOptionInfo,
    body: Expr,
    input: Expr,
    on_write: Option<&Expr>,
) -> Expr {
    if let (Some(cb), Some(guard)) = (on_write, opt.tagged_writeback_guard()) {
        let f = jsast::id("$f");
        let o = jsast::id("$o");
        let stmts = vec![
            jsast::if_(
                jsast::binary(BinOp::StrictEq, f, jsast::undefined()),
                vec![jsast::ret(jsast::undefined())],
            ),
            jsast::const_("$o", body),
            jsast::ret(live_writeback_proxy_with_action(
                o,
                Some(guard),
                jsast::call(cb.clone(), Vec::new()),
                false,
            )),
        ];
        jsast::call(
            jsast::arrow_block(vec!["$f".to_owned()], stmts),
            vec![input],
        )
    } else {
        bind_undef_guarded(body, input)
    }
}

impl<'a> JsCx<'a> {
    /// Converts a raw pointer between two same-width direct (`!is_indirect`) element types
    /// whenever their JS value representations diverge (signed/unsigned integers of any width,
    /// `bool <-> u8/i8`, `FnPtr` / thin `RawPointer` / thin `Reference` <-> 32-bit integers or
    /// `f32` or each other, fieldless/niche enums <-> integers).
    ///
    /// Returns `None` when the two types already share the exact same JS value representation (or
    /// when a numeric float <-> int slice should take the TypedArray `scale_scalar` path).
    pub(super) fn cast_same_width_direct_ptr_at(
        &mut self,
        cast: SameWidthDirectCast<'_>,
    ) -> Option<Res<Expr>> {
        let SameWidthDirectCast {
            from, to, value, ..
        } = cast;
        let table = self.table;
        if from == to {
            return None;
        }
        let from_repr = DirectRepr::of(table, from);
        let to_repr = DirectRepr::of(table, to);
        match (from_repr, to_repr) {
            (
                DirectRepr::Int {
                    signed: s1,
                    bits: b1,
                },
                DirectRepr::Int {
                    signed: s2,
                    bits: b2,
                },
            ) if b1 == b2 => {
                if s1 == s2 {
                    return None;
                }
                if b1 == 8 {
                    return Some(Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(s2)],
                    )));
                }
                let (tag, unwrap_tag) = match (b1, s2) {
                    (16, true) => ("u16>i16", "i16>u16"),
                    (16, false) => ("i16>u16", "u16>i16"),
                    (32, true) => ("u32>i32", "i32>u32"),
                    (32, false) => ("i32>u32", "u32>i32"),
                    (64, true) => ("u64>i64", "i64>u64"),
                    (64, false) => ("i64>u64", "u64>i64"),
                    (128, true) => ("u128>i128", "i128>u128"),
                    (128, false) => ("i128>u128", "u128>i128"),
                    _ => return None,
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    int_mask_arrow(s2, b1),
                    int_mask_arrow(s1, b1),
                    tag,
                    unwrap_tag,
                )))
            }
            (DirectRepr::Bool, DirectRepr::Bool) => None,
            (
                DirectRepr::Bool,
                DirectRepr::Int {
                    signed: to_s,
                    bits: 8,
                },
            ) => {
                let (tag, unwrap_tag) = if to_s { ("b2i", "i2b") } else { ("b2u", "u2b") };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    bool_to_byte_arrow(),
                    byte_to_bool_arrow(),
                    tag,
                    unwrap_tag,
                )))
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 8,
                },
                DirectRepr::Bool,
            ) => {
                if from_s {
                    Some(Ok(pod_view_direct_tagged(
                        value.clone(),
                        byte_to_bool_arrow(),
                        bool_to_byte_arrow(),
                        "i2b",
                        "b2i",
                    )))
                } else {
                    Some(Ok(shim_call(
                        ShimHelper::Unscale1Ind,
                        vec![
                            value.clone(),
                            jsast::arrow(Vec::new(), Expr::Bool(false)),
                            byte_to_bool_arrow(),
                            bool_to_byte_arrow(),
                            jsast::num(1),
                        ],
                    )))
                }
            }
            (DirectRepr::Float(b1), DirectRepr::Int { bits: b2, .. })
            | (DirectRepr::Int { bits: b1, .. }, DirectRepr::Float(b2))
                if b1 == b2 =>
            {
                // Pure integer types (`u32/i32/char/u64/i64`) are handled by `cast_scalar_reinterp_ptr`
                // (or fat-slice rebuild). Fieldless `EnumRepr::Number` enums fall through here.
                let is_num_enum = |ty: TypeId| {
                    matches!(
                        value::kind(table, ty),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                };
                if is_num_enum(from) || is_num_enum(to) {
                    let rd = pod_codec::pod_transmute_arrow(self, from, to, true)?;
                    let wr = pod_codec::pod_transmute_arrow(self, to, from, true)
                        .map(wrap_pod_arrow_undef)
                        .unwrap_or_else(jsast::null);
                    return Some(Ok(pod_view_direct(
                        value.clone(),
                        wrap_pod_arrow_undef(rd),
                        wr,
                    )));
                }
                None
            }
            (DirectRepr::Other, _) | (_, DirectRepr::Other) => {
                self.cast_same_width_other_direct(cast, from_repr, to_repr)
            }
            _ => self.cast_same_width_ptr_or_fn_direct(from_repr, to_repr, value, cast.depth),
        }
    }

    fn thin_ptr_to_f32_arrow(&self, pointee: TypeId, is_ref: bool) -> Expr {
        let convert = |v: Expr| {
            let raw = if is_ref {
                self.ref_value_to_raw(pointee, v)
            } else {
                v
            };
            let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
            f32_from_u32_expr(addr)
        };
        if self.table.is_zst(pointee) {
            jsast::arrow(vec!["$v".to_owned()], convert(jsast::id("$v")))
        } else {
            undef_guarded_arrow(convert)
        }
    }

    fn f32_to_thin_ptr_arrow(&mut self, pointee: TypeId, is_ref: bool) -> Expr {
        undef_guarded_arrow(|v| {
            let bits = u32_from_f32_expr(v);
            self.int32_to_thin_ptr_expr(pointee, is_ref, bits)
        })
    }

    fn cast_same_width_ptr_or_fn_float(
        &mut self,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        value: &Expr,
    ) -> Option<Res<Expr>> {
        match (from_repr, to_repr) {
            (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                let rd = undef_guarded_arrow(|v| {
                    let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                    f32_from_u32_expr(addr)
                });
                let wr = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    shim_call(ShimHelper::ResolveAddr, vec![bits, jsast::num(1)])
                });
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                let rd = undef_guarded_arrow(|v| {
                    let bits = u32_from_f32_expr(v);
                    shim_call(ShimHelper::ResolveAddr, vec![bits, jsast::num(1)])
                });
                let wr = undef_guarded_arrow(|v| {
                    let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                    f32_from_u32_expr(addr)
                });
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Float(32),
            ) => {
                let is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let rd = self.thin_ptr_to_f32_arrow(pointee, is_ref);
                let wr = self.f32_to_thin_ptr_arrow(pointee, is_ref);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::Float(32),
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let rd = self.f32_to_thin_ptr_arrow(pointee, is_ref);
                let wr = self.thin_ptr_to_f32_arrow(pointee, is_ref);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            _ => None,
        }
    }

    fn cast_same_width_ptr_or_fn_direct(
        &mut self,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let table = self.table;
        match (from_repr, to_repr) {
            (
                DirectRepr::FnPtr,
                DirectRepr::Int {
                    signed: to_s,
                    bits: 32,
                },
            ) => {
                let (tag, unwrap_tag) = if to_s {
                    ("fn>i32", "i32>fn")
                } else {
                    ("fn>u32", "u32>fn")
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    fn_to_int32_arrow(to_s),
                    int32_to_fn_arrow(to_s),
                    tag,
                    unwrap_tag,
                )))
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 32,
                },
                DirectRepr::FnPtr,
            ) => {
                let (tag, unwrap_tag) = if from_s {
                    ("i32>fn", "fn>i32")
                } else {
                    ("u32>fn", "fn>u32")
                };
                Some(Ok(pod_view_direct_tagged(
                    value.clone(),
                    int32_to_fn_arrow(from_s),
                    fn_to_int32_arrow(from_s),
                    tag,
                    unwrap_tag,
                )))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Int {
                    signed: to_s,
                    bits: 32,
                },
            ) => {
                let is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let rd = self.thin_ptr_to_int32_arrow(pointee, is_ref, to_s);
                let wr = self.int32_to_thin_ptr_arrow(pointee, is_ref, to_s);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::Int {
                    signed: from_s,
                    bits: 32,
                },
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let rd = self.int32_to_thin_ptr_arrow(pointee, is_ref, from_s);
                let wr = self.thin_ptr_to_int32_arrow(pointee, is_ref, from_s);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (DirectRepr::ThinRawPtr { .. }, DirectRepr::FnPtr) => Some(Ok(pod_view_direct(
                value.clone(),
                raw_to_fn_arrow(),
                identity_arrow(),
            ))),
            (DirectRepr::FnPtr, DirectRepr::ThinRawPtr { .. }) => Some(Ok(pod_view_direct(
                value.clone(),
                identity_arrow(),
                raw_to_fn_arrow(),
            ))),
            (DirectRepr::ThinRef { pointee }, DirectRepr::FnPtr) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let rd = undef_guarded_arrow(|v| {
                        let raw = self.ref_value_to_raw(pointee, v);
                        let addr = self.ptr_addr(pointee, raw);
                        shim_call(
                            ShimHelper::ResolveAddr,
                            vec![jsast::u32_wrap(addr), jsast::num(1)],
                        )
                    });
                    let wr = undef_guarded_arrow(|v| {
                        let addr =
                            jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                        self.int32_to_thin_ptr_expr(pointee, true, addr)
                    });
                    Some(Ok(pod_view_direct(value.clone(), rd, wr)))
                } else {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        raw_to_fn_arrow(),
                        identity_arrow(),
                    )))
                }
            }
            (DirectRepr::FnPtr, DirectRepr::ThinRef { pointee }) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let rd = undef_guarded_arrow(|v| {
                        let addr =
                            jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                        self.int32_to_thin_ptr_expr(pointee, true, addr)
                    });
                    let wr = undef_guarded_arrow(|v| {
                        let raw = self.ref_value_to_raw(pointee, v);
                        let addr = self.ptr_addr(pointee, raw);
                        shim_call(
                            ShimHelper::ResolveAddr,
                            vec![jsast::u32_wrap(addr), jsast::num(1)],
                        )
                    });
                    Some(Ok(pod_view_direct(value.clone(), rd, wr)))
                } else {
                    Some(Ok(pod_view_direct(
                        value.clone(),
                        identity_arrow(),
                        raw_to_fn_arrow(),
                    )))
                }
            }
            (
                DirectRepr::ThinRef { pointee: p1 } | DirectRepr::ThinRawPtr { pointee: p1 },
                DirectRepr::ThinRef { pointee: p2 } | DirectRepr::ThinRawPtr { pointee: p2 },
            ) => {
                let from_is_ref = matches!(from_repr, DirectRepr::ThinRef { .. });
                let to_is_ref = matches!(to_repr, DirectRepr::ThinRef { .. });
                let v = jsast::id("$v");
                let rd_body = match self.convert_thin_ptr_value(
                    (p1, from_is_ref),
                    (p2, to_is_ref),
                    v.clone(),
                    depth,
                    false,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => expr,
                    Ok(ThinPtrConv::Identity | ThinPtrConv::Unsupported) => return None,
                    Err(err) => return Some(Err(err)),
                };
                let wr = match self.convert_thin_ptr_value(
                    (p2, to_is_ref),
                    (p1, from_is_ref),
                    v,
                    depth,
                    true,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => undef_guarded_expr_arrow(expr),
                    Ok(ThinPtrConv::Identity) => identity_arrow(),
                    Ok(ThinPtrConv::Unsupported) => jsast::null(),
                    Err(err) => return Some(Err(err)),
                };
                let rd = undef_guarded_expr_arrow(rd_body);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            (
                DirectRepr::WidePtr {
                    ty: from_ty,
                    pointee: p1,
                },
                DirectRepr::WidePtr {
                    ty: to_ty,
                    pointee: p2,
                },
            ) => {
                let v = jsast::id("$v");
                let rd_body = match self.convert_wide_ptr_value(
                    (from_ty, p1),
                    (to_ty, p2),
                    v.clone(),
                    depth,
                    false,
                ) {
                    Ok(ThinPtrConv::Convert(expr)) => expr,
                    Ok(ThinPtrConv::Identity | ThinPtrConv::Unsupported) => return None,
                    Err(err) => return Some(Err(err)),
                };
                let wr =
                    match self.convert_wide_ptr_value((to_ty, p2), (from_ty, p1), v, depth, true) {
                        Ok(ThinPtrConv::Convert(expr)) => undef_guarded_expr_arrow(expr),
                        Ok(ThinPtrConv::Identity) => identity_arrow(),
                        Ok(ThinPtrConv::Unsupported) => jsast::null(),
                        Err(err) => return Some(Err(err)),
                    };
                let rd = undef_guarded_expr_arrow(rd_body);
                Some(Ok(pod_view_direct(value.clone(), rd, wr)))
            }
            _ => self.cast_same_width_ptr_or_fn_float(from_repr, to_repr, value),
        }
    }

    fn cast_same_width_other_direct(
        &mut self,
        cast: SameWidthDirectCast<'_>,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
    ) -> Option<Res<Expr>> {
        let SameWidthDirectCast {
            to_pointee,
            from,
            to,
            size,
            value,
            depth,
        } = cast;
        // `Option<NonNull<T>>` / `Option<&T>` / `Option<fn()>` (`NullNiche`/`SentinelNiche`) <->
        // another `Option<Ptr>` or `usize/isize/u32/i32/f32` / `*const T` / `&T` / `fn()`:
        // preserve live pointer slots while mapping `None <-> None/0` and adapting representation.
        if size == 4 {
            if let Some(res) =
                self.cast_ptr_option_pair_or_direct(from, to, from_repr, to_repr, value, depth)
            {
                return Some(res);
            }
        }
        let touches_raw_or_ref = matches!(
            from_repr,
            DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::WidePtr { .. }
        ) || matches!(
            to_repr,
            DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. } | DirectRepr::WidePtr { .. }
        );
        if size == 1 {
            if let Some(zero) = self.non_byte_zero_factory(to_pointee) {
                if !touches_raw_or_ref {
                    if let Some(rd) = pod_codec::pod_transmute_arrow(self, from, to, true) {
                        let wr = pod_codec::pod_transmute_arrow(self, to, from, true)
                            .map(wrap_pod_arrow_undef)
                            .unwrap_or_else(jsast::null);
                        // Distinct string tag separates non-`bool` 1-byte direct types from
                        // `bool` (`1`) and from each other across 128-bit `TypeId`s.
                        let tag = format!("t:{:x}", to.0);
                        return Some(Ok(shim_call(
                            ShimHelper::Unscale1Ind,
                            vec![
                                value.clone(),
                                zero,
                                wrap_pod_arrow_undef(rd),
                                wr,
                                jsast::string(tag),
                            ],
                        )));
                    }
                }
                return Some(Ok(shim_call(
                    ShimHelper::Retype,
                    vec![value.clone(), jsast::num(1), zero],
                )));
            }
        }
        if !touches_raw_or_ref {
            if let Some(rd) = pod_codec::pod_transmute_arrow(self, from, to, true) {
                let wr = pod_codec::pod_transmute_arrow(self, to, from, true)
                    .map(wrap_pod_arrow_undef)
                    .unwrap_or_else(jsast::null);
                return Some(Ok(pod_view_direct(
                    value.clone(),
                    wrap_pod_arrow_undef(rd),
                    wr,
                )));
            }
        }
        None
    }

    /// Handles pointer-option casts where at least one side is an indirect tagged enum
    /// (`EnumRepr::Tag` / `EnumRepr::IntTag`, e.g. `Option<NonNull<T>>` / `Option<&T>` /
    /// `Option<fn()>` in `dev` mode or across exported boundaries).
    pub(super) fn cast_tagged_ptr_option_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let from_repr = if self.table.is_indirect(from) {
            DirectRepr::Other
        } else {
            DirectRepr::of(self.table, from)
        };
        let to_repr = if self.table.is_indirect(to) {
            DirectRepr::Other
        } else {
            DirectRepr::of(self.table, to)
        };
        self.cast_ptr_option_pair_or_direct(from, to, from_repr, to_repr, value, depth)
    }

    fn cast_ptr_option_pair_or_direct(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_repr: DirectRepr,
        to_repr: DirectRepr,
        value: &Expr,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let from_opt = ptr_option_info(self.table, self.interns, from);
        let to_opt = ptr_option_info(self.table, self.interns, to);
        let from_is_direct = !self.table.is_indirect(from);
        match (from_opt, to_opt) {
            (Some(opt1), Some(opt2)) => {
                self.cast_ptr_option_to_ptr_option(&opt1, &opt2, value, from_is_direct, depth)
            }
            (Some(opt), None) if !self.table.is_indirect(to) => {
                self.cast_ptr_option_to_direct(&opt, to_repr, value, false, from_is_direct, depth)
            }
            (None, Some(opt)) if !self.table.is_indirect(from) => {
                self.cast_ptr_option_to_direct(&opt, from_repr, value, true, from_is_direct, depth)
            }
            _ => None,
        }
    }

    /// Converts a single thin pointer value (`&T`, `&mut T`, `*const T`, `*mut T`) from
    /// `(from_pt, from_is_ref)` to `(to_pt, to_is_ref)` inside a callback arrow (`expr` is a
    /// non-`undefined`, non-`null` expression such as `$v`).
    fn convert_thin_ptr_value(
        &mut self,
        (from_pt, from_is_ref): (TypeId, bool),
        (to_pt, to_is_ref): (TypeId, bool),
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        let from_is_slot_ref =
            from_is_ref && is_slot_pointee(table, from_pt) && table.is_indirect(from_pt);
        let to_is_slot_ref = to_is_ref && is_slot_pointee(table, to_pt) && table.is_indirect(to_pt);
        let k1 = table.peeled(from_pt);
        let k2 = table.peeled(to_pt);

        let raw_in = if from_is_slot_ref {
            self.ref_value_to_raw(from_pt, expr)
        } else {
            expr
        };

        let mut did_pointee_cast = false;
        let raw_out = if k1 == k2 {
            raw_in
        } else if depth >= CAST_DEPTH {
            if speculative {
                return Ok(ThinPtrConv::Unsupported);
            }
            let zombie = self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pt),
                self.type_display(to_pt),
            ));
            return Ok(ThinPtrConv::Convert(zombie));
        } else if !table.is_indirect(k1)
            && !table.is_indirect(k2)
            && size_of(table, k1).is_some_and(|s| s > 0 && size_of(table, k2) == Some(s))
        {
            let s1 = size_of(table, k1).expect("checked non-zero size above");
            match self.cast_same_width_direct_ptr_at(SameWidthDirectCast {
                to_pointee: to_pt,
                from: k1,
                to: k2,
                size: s1,
                value: &raw_in,
                depth: depth + 4,
            }) {
                Some(Ok(converted)) => {
                    did_pointee_cast = true;
                    converted
                }
                Some(Err(err)) => return Err(err),
                None => match self.cast_scalar_reinterp_ptr(from_pt, to_pt, raw_in.clone()) {
                    Ok(converted) => {
                        did_pointee_cast = true;
                        converted
                    }
                    Err(_) => {
                        if direct_reprs_differ(table, self.interns, self.plans.pod_flat, k1, k2) {
                            let z_len = self.state.zombies.len();
                            let casted = self.cast_pointer_at(
                                from_pt,
                                to_pt,
                                raw_in.clone(),
                                depth + 4,
                                CastMaterialization::Callback,
                            )?;
                            if self.state.zombies.len() > z_len {
                                if speculative {
                                    self.state.zombies.truncate(z_len);
                                    return Ok(ThinPtrConv::Unsupported);
                                }
                                return Ok(ThinPtrConv::Convert(casted));
                            }
                            if casted != raw_in {
                                did_pointee_cast = true;
                            }
                            casted
                        } else {
                            raw_in
                        }
                    }
                },
            }
        } else {
            let z_len = self.state.zombies.len();
            let casted = self.cast_pointer_at(
                from_pt,
                to_pt,
                raw_in.clone(),
                depth + 4,
                CastMaterialization::Callback,
            )?;
            if self.state.zombies.len() > z_len {
                if speculative {
                    self.state.zombies.truncate(z_len);
                    return Ok(ThinPtrConv::Unsupported);
                }
                // Fail closed on unsupported nested pointee conversions rather than dropping the
                // zombie and silently reusing an incompatible JS representation.
                return Ok(ThinPtrConv::Convert(casted));
            } else if casted == raw_in {
                raw_in
            } else {
                did_pointee_cast = true;
                casted
            }
        };

        if !did_pointee_cast && from_is_slot_ref == to_is_slot_ref {
            return Ok(ThinPtrConv::Identity);
        }

        let out = if to_is_slot_ref {
            self.raw_to_ref_guarded_callback(to_pt, raw_out)
        } else {
            raw_out
        };
        Ok(ThinPtrConv::Convert(out))
    }

    fn convert_wide_ptr_value(
        &mut self,
        (from_ty, from_pt): (TypeId, TypeId),
        (to_ty, to_pt): (TypeId, TypeId),
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        if table.peeled(from_ty) == table.peeled(to_ty) {
            return Ok(ThinPtrConv::Identity);
        }
        let k1 = table.peeled(from_pt);
        let k2 = table.peeled(to_pt);
        let bstr_from_slice = |slice_expr: Expr| -> Expr {
            if matches!(slice_expr, Expr::Ident(_)) {
                shim_call(
                    ShimHelper::BstrOf,
                    vec![
                        ptr::slot_buf(slice_expr.clone()),
                        ptr::slot_off(slice_expr.clone()),
                        ptr::slot_len(slice_expr),
                    ],
                )
            } else {
                let s = jsast::id("$s");
                jsast::call(
                    jsast::arrow(
                        vec!["$s".to_owned()],
                        shim_call(
                            ShimHelper::BstrOf,
                            vec![
                                ptr::slot_buf(s.clone()),
                                ptr::slot_off(s.clone()),
                                ptr::slot_len(s),
                            ],
                        ),
                    ),
                    vec![slice_expr],
                )
            }
        };
        match (value::kind(table, k1), value::kind(table, k2)) {
            (Some(TypeKind::Slice(e1)), Some(TypeKind::Slice(e2))) => {
                let mut visited = BTreeSet::new();
                if !pointee_reprs_differ(
                    table,
                    self.interns,
                    self.plans.pod_flat,
                    *e1,
                    *e2,
                    0,
                    &mut visited,
                ) {
                    return Ok(ThinPtrConv::Identity);
                }
                if depth >= CAST_DEPTH {
                    if speculative {
                        return Ok(ThinPtrConv::Unsupported);
                    }
                    let zombie = self.zombie(format!(
                        "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                        self.type_display(from_pt),
                        self.type_display(to_pt),
                    ));
                    return Ok(ThinPtrConv::Convert(zombie));
                }
                let z_len = self.state.zombies.len();
                let casted = self.cast_slice_to_slice(
                    *e1,
                    *e2,
                    expr.clone(),
                    depth + 4,
                    CastMaterialization::Callback,
                )?;
                if self.state.zombies.len() > z_len {
                    if speculative {
                        self.state.zombies.truncate(z_len);
                        return Ok(ThinPtrConv::Unsupported);
                    }
                    return Ok(ThinPtrConv::Convert(casted));
                }
                if casted == expr {
                    Ok(ThinPtrConv::Identity)
                } else {
                    Ok(ThinPtrConv::Convert(casted))
                }
            }
            (Some(TypeKind::Str), Some(TypeKind::Str)) => {
                let from_fat = self.is_fat_str_ptr(from_ty);
                let to_fat = self.is_fat_str_ptr(to_ty);
                match (from_fat, to_fat) {
                    (a, b) if a == b => Ok(ThinPtrConv::Identity),
                    (false, true) => Ok(ThinPtrConv::Convert(self.str_to_bytes(expr))),
                    (true, false) => Ok(ThinPtrConv::Convert(bstr_from_slice(expr))),
                    _ => unreachable!(),
                }
            }
            (Some(TypeKind::Str), Some(TypeKind::Slice(e2))) => {
                let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(*e2))
                else {
                    return Ok(ThinPtrConv::Unsupported);
                };
                let bytes = if self.is_fat_str_ptr(from_ty) {
                    expr
                } else {
                    self.str_to_bytes(expr)
                };
                if *signed {
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ByteSign,
                        vec![bytes, Expr::Bool(true)],
                    )))
                } else if self.is_fat_str_ptr(from_ty) {
                    Ok(ThinPtrConv::Identity)
                } else {
                    Ok(ThinPtrConv::Convert(bytes))
                }
            }
            (Some(TypeKind::Slice(e1)), Some(TypeKind::Str)) => {
                let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(*e1))
                else {
                    return Ok(ThinPtrConv::Unsupported);
                };
                let u8_slice = if *signed {
                    shim_call(ShimHelper::ByteSign, vec![expr, Expr::Bool(false)])
                } else {
                    expr
                };
                if self.is_fat_str_ptr(to_ty) {
                    if *signed {
                        Ok(ThinPtrConv::Convert(u8_slice))
                    } else {
                        Ok(ThinPtrConv::Identity)
                    }
                } else {
                    Ok(ThinPtrConv::Convert(bstr_from_slice(u8_slice)))
                }
            }
            _ => {
                let mut visited = BTreeSet::new();
                if !wide_pointee_reprs_differ(
                    table,
                    self.interns,
                    self.plans.pod_flat,
                    (from_ty, from_pt),
                    (to_ty, to_pt),
                    0,
                    &mut visited,
                ) {
                    Ok(ThinPtrConv::Identity)
                } else {
                    Ok(ThinPtrConv::Unsupported)
                }
            }
        }
    }

    fn convert_direct_ptr_or_fn(
        &mut self,
        from: DirectRepr,
        to: DirectRepr,
        expr: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        match (from, to) {
            (DirectRepr::FnPtr, DirectRepr::FnPtr)
            | (DirectRepr::FnPtr, DirectRepr::ThinRawPtr { .. }) => Ok(ThinPtrConv::Identity),
            (DirectRepr::ThinRawPtr { .. }, DirectRepr::FnPtr) => Ok(ThinPtrConv::Convert(
                shim_call(ShimHelper::ResolveAddr, vec![expr, jsast::num(1)]),
            )),
            (DirectRepr::ThinRef { pointee }, DirectRepr::FnPtr) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let raw = self.ref_value_to_raw(pointee, expr);
                    let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ResolveAddr,
                        vec![addr, jsast::num(1)],
                    )))
                } else {
                    Ok(ThinPtrConv::Convert(shim_call(
                        ShimHelper::ResolveAddr,
                        vec![expr, jsast::num(1)],
                    )))
                }
            }
            (DirectRepr::FnPtr, DirectRepr::ThinRef { pointee }) => {
                if is_slot_pointee(table, pointee) && table.is_indirect(pointee) {
                    let addr =
                        jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![expr, jsast::num(1)]));
                    Ok(ThinPtrConv::Convert(
                        self.int32_to_thin_ptr_expr(pointee, true, addr),
                    ))
                } else {
                    Ok(ThinPtrConv::Identity)
                }
            }
            (
                DirectRepr::ThinRawPtr { pointee: p1 } | DirectRepr::ThinRef { pointee: p1 },
                DirectRepr::ThinRawPtr { pointee: p2 } | DirectRepr::ThinRef { pointee: p2 },
            ) => self.convert_thin_ptr_value(
                (p1, matches!(from, DirectRepr::ThinRef { .. })),
                (p2, matches!(to, DirectRepr::ThinRef { .. })),
                expr,
                depth,
                speculative,
            ),
            _ => Ok(ThinPtrConv::Unsupported),
        }
    }

    fn convert_ptr_option_to_other_non_null(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        v: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<Option<Expr>> {
        match (opt.payload, other) {
            (DirectRepr::FnPtr, DirectRepr::Int { signed, bits: 32 }) => Ok(Some(value::mask(
                IntRepr::Number,
                signed,
                32,
                shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]),
            ))),
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Int { signed, bits: 32 },
            ) => {
                let raw = if matches!(opt.payload, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, v)
                } else {
                    v
                };
                Ok(Some(value::mask(
                    IntRepr::Number,
                    signed,
                    32,
                    self.ptr_addr(pointee, raw),
                )))
            }
            (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![v, jsast::num(1)]));
                Ok(Some(f32_from_u32_expr(addr)))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Float(32),
            ) => {
                let raw = if matches!(opt.payload, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, v)
                } else {
                    v
                };
                let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                Ok(Some(f32_from_u32_expr(addr)))
            }
            (
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
            ) => match self.convert_direct_ptr_or_fn(
                opt.payload,
                other,
                v.clone(),
                depth,
                speculative,
            )? {
                ThinPtrConv::Identity => Ok(Some(v)),
                ThinPtrConv::Convert(expr) => Ok(Some(expr)),
                ThinPtrConv::Unsupported => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn convert_other_to_ptr_option_non_null(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        v: Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<Option<Expr>> {
        match (other, opt.payload) {
            (DirectRepr::Int { signed, bits: 32 }, DirectRepr::FnPtr) => {
                let u = if signed { jsast::u32_wrap(v) } else { v };
                Ok(Some(shim_call(
                    ShimHelper::ResolveAddr,
                    vec![u, jsast::num(1)],
                )))
            }
            (
                DirectRepr::Int { signed, bits: 32 },
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let u = if signed { jsast::u32_wrap(v) } else { v };
                Ok(Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(opt.payload, DirectRepr::ThinRef { .. }),
                    u,
                )))
            }
            (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                let bits = u32_from_f32_expr(v);
                Ok(Some(shim_call(
                    ShimHelper::ResolveAddr,
                    vec![bits, jsast::num(1)],
                )))
            }
            (
                DirectRepr::Float(32),
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let bits = u32_from_f32_expr(v);
                Ok(Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(opt.payload, DirectRepr::ThinRef { .. }),
                    bits,
                )))
            }
            (
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
            ) => match self.convert_direct_ptr_or_fn(
                other,
                opt.payload,
                v.clone(),
                depth,
                speculative,
            )? {
                ThinPtrConv::Identity => Ok(Some(v)),
                ThinPtrConv::Convert(expr) => Ok(Some(expr)),
                ThinPtrConv::Unsupported => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn cast_ptr_option_to_ptr_option(
        &mut self,
        from_opt: &PtrOptionInfo,
        to_opt: &PtrOptionInfo,
        value: &Expr,
        from_is_direct: bool,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let same_shell =
            from_opt.repr == to_opt.repr && from_opt.some_field_key == to_opt.some_field_key;
        let v = jsast::id("$v");
        let rd_payload_in = from_opt.extract_payload(v.clone());
        let rd_payload = match self.convert_direct_ptr_or_fn(
            from_opt.payload,
            to_opt.payload,
            rd_payload_in.clone(),
            depth,
            false,
        ) {
            Ok(ThinPtrConv::Identity) => {
                if same_shell {
                    return None;
                }
                rd_payload_in
            }
            Ok(ThinPtrConv::Convert(expr)) => expr,
            Ok(ThinPtrConv::Unsupported) => {
                if same_shell {
                    return None;
                }
                rd_payload_in
            }
            Err(err) => return Some(Err(err)),
        };
        let wr_payload_in = to_opt.extract_payload(v.clone());
        let (wr, wr_writable) = match self.convert_direct_ptr_or_fn(
            to_opt.payload,
            from_opt.payload,
            wr_payload_in.clone(),
            depth,
            true,
        ) {
            Ok(ThinPtrConv::Identity) => {
                if same_shell {
                    (identity_arrow(), true)
                } else {
                    (
                        undef_guarded_expr_arrow(jsast::cond(
                            to_opt.is_none_cond(v.clone()),
                            from_opt.none_expr(),
                            from_opt.some_expr(wr_payload_in),
                        )),
                        true,
                    )
                }
            }
            Ok(ThinPtrConv::Convert(expr)) => (
                undef_guarded_expr_arrow(jsast::cond(
                    to_opt.is_none_cond(v.clone()),
                    from_opt.none_expr(),
                    from_opt.some_expr(expr),
                )),
                true,
            ),
            Ok(ThinPtrConv::Unsupported) => (jsast::null(), false),
            Err(err) => return Some(Err(err)),
        };
        let rd_body = jsast::cond(
            from_opt.is_none_cond(v),
            to_opt.none_expr(),
            to_opt.some_expr(rd_payload),
        );
        let rd = if wr_writable {
            to_opt.wrap_read_arrow_if_tagged(rd_body)
        } else {
            undef_guarded_expr_arrow(rd_body)
        };
        Some(Ok(pod_view_maybe_direct(
            value.clone(),
            rd,
            wr,
            from_is_direct,
        )))
    }

    fn cast_ptr_option_to_direct(
        &mut self,
        opt: &PtrOptionInfo,
        other: DirectRepr,
        value: &Expr,
        reverse: bool,
        from_is_direct: bool,
        depth: u32,
    ) -> Option<Res<Expr>> {
        let v = jsast::id("$v");
        let opt_to_other_body = match self.convert_ptr_option_to_other_non_null(
            opt,
            other,
            opt.extract_payload(v.clone()),
            depth,
            reverse,
        ) {
            Ok(body) => body,
            Err(err) => return Some(Err(err)),
        };
        let other_to_opt_body =
            match self.convert_other_to_ptr_option_non_null(opt, other, v.clone(), depth, !reverse)
            {
                Ok(body) => body,
                Err(err) => return Some(Err(err)),
            };
        let opt_to_other = opt_to_other_body.map(|body| {
            undef_guarded_expr_arrow(jsast::cond(
                opt.is_none_cond(v.clone()),
                jsast::num(0),
                body,
            ))
        });
        let other_to_opt_raw = other_to_opt_body.map(|body| {
            let is_zero_or_null = other_is_none_cond(other, v);
            jsast::cond(is_zero_or_null, opt.none_expr(), opt.some_expr(body))
        });
        let (rd, wr) = if reverse {
            let rd_body = other_to_opt_raw?;
            let (wr, wr_writable) = match opt_to_other {
                Some(w) => (w, true),
                None => (jsast::null(), false),
            };
            let rd = if wr_writable {
                opt.wrap_read_arrow_if_tagged(rd_body)
            } else {
                undef_guarded_expr_arrow(rd_body)
            };
            (rd, wr)
        } else {
            (
                opt_to_other?,
                other_to_opt_raw
                    .map(undef_guarded_expr_arrow)
                    .unwrap_or_else(jsast::null),
            )
        };
        Some(Ok(pod_view_maybe_direct(
            value.clone(),
            rd,
            wr,
            from_is_direct,
        )))
    }

    fn convert_same_width_ptr_option_field(
        &mut self,
        (from, to): (TypeId, TypeId),
        expr: &Expr,
        depth: u32,
        speculative: bool,
        on_write: Option<&Expr>,
    ) -> Res<Option<ThinPtrConv>> {
        let table = self.table;
        if size_of(table, from) != Some(4) || size_of(table, to) != Some(4) {
            return Ok(None);
        }
        let from_ind = table.is_indirect(from);
        let to_ind = table.is_indirect(to);
        let from_opt = ptr_option_info(table, self.interns, from);
        let to_opt = ptr_option_info(table, self.interns, to);
        let f_id = jsast::id("$f");
        match (from_opt, to_opt) {
            (Some(opt1), Some(opt2)) => {
                let payload_in = opt1.extract_payload(f_id.clone());
                let payload_out = match self.convert_direct_ptr_or_fn(
                    opt1.payload,
                    opt2.payload,
                    payload_in.clone(),
                    depth,
                    speculative,
                )? {
                    ThinPtrConv::Identity => payload_in,
                    ThinPtrConv::Convert(e) => e,
                    ThinPtrConv::Unsupported => return Ok(Some(ThinPtrConv::Unsupported)),
                };
                let body = jsast::cond(
                    opt1.is_none_cond(f_id),
                    opt2.none_expr(),
                    opt2.some_expr(payload_out),
                );
                Ok(Some(ThinPtrConv::Convert(wrap_tagged_nested(
                    &opt2,
                    body,
                    expr.clone(),
                    on_write,
                ))))
            }
            (Some(opt), None) if !to_ind => {
                let to_repr = DirectRepr::of(table, to);
                if let Some(payload_out) = self.convert_ptr_option_to_other_non_null(
                    &opt,
                    to_repr,
                    opt.extract_payload(f_id.clone()),
                    depth,
                    speculative,
                )? {
                    let body = jsast::cond(opt.is_none_cond(f_id), jsast::num(0), payload_out);
                    return Ok(Some(ThinPtrConv::Convert(bind_undef_guarded(
                        body,
                        expr.clone(),
                    ))));
                }
                Ok(None)
            }
            (None, Some(opt)) if !from_ind => {
                let from_repr = DirectRepr::of(table, from);
                if let Some(payload_out) = self.convert_other_to_ptr_option_non_null(
                    &opt,
                    from_repr,
                    f_id.clone(),
                    depth,
                    speculative,
                )? {
                    let body = jsast::cond(
                        other_is_none_cond(from_repr, f_id),
                        opt.none_expr(),
                        opt.some_expr(payload_out),
                    );
                    return Ok(Some(ThinPtrConv::Convert(wrap_tagged_nested(
                        &opt,
                        body,
                        expr.clone(),
                        on_write,
                    ))));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn convert_same_width_direct_field(
        &mut self,
        from: TypeId,
        to: TypeId,
        expr: &Expr,
        depth: u32,
        speculative: bool,
    ) -> Res<Option<ThinPtrConv>> {
        let from_repr = DirectRepr::of(self.table, from);
        let to_repr = DirectRepr::of(self.table, to);
        let f_id = jsast::id("$f");
        let converted: Option<Expr> = match (from_repr, to_repr) {
            (
                DirectRepr::Int {
                    signed: s1,
                    bits: b1,
                },
                DirectRepr::Int {
                    signed: s2,
                    bits: b2,
                },
            ) if b1 == b2 => {
                if s1 == s2 {
                    return Ok(Some(ThinPtrConv::Identity));
                }
                let repr = if b1 >= 64 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                };
                Some(value::mask(repr, s2, b1, f_id))
            }
            (DirectRepr::Bool, DirectRepr::Int { signed, bits: 8 }) => {
                let num_expr = if signed {
                    value::mask(IntRepr::Number, true, 8, f_id.clone())
                } else {
                    jsast::binary(BinOp::BitAnd, f_id.clone(), jsast::num(255))
                };
                Some(jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, f_id.clone()),
                        jsast::string("number"),
                    ),
                    num_expr,
                    jsast::cond(f_id, jsast::num(1), jsast::num(0)),
                ))
            }
            (DirectRepr::Int { bits: 8, .. }, DirectRepr::Bool) => Some(jsast::cond(
                jsast::binary(BinOp::StrictEq, f_id.clone(), jsast::num(0)),
                Expr::Bool(false),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, f_id.clone(), jsast::num(1)),
                    Expr::Bool(true),
                    jsast::binary(BinOp::BitAnd, f_id, jsast::num(255)),
                ),
            )),
            (DirectRepr::Float(32), DirectRepr::Int { signed, bits: 32 }) => {
                let bits = u32_from_f32_expr(f_id);
                Some(if signed {
                    value::mask(IntRepr::Number, true, 32, bits)
                } else {
                    bits
                })
            }
            (DirectRepr::Int { signed, bits: 32 }, DirectRepr::Float(32)) => {
                let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                Some(f32_from_u32_expr(u))
            }
            (DirectRepr::FnPtr, DirectRepr::Int { signed, bits: 32 }) => Some(value::mask(
                IntRepr::Number,
                signed,
                32,
                shim_call(ShimHelper::Addr, vec![f_id, jsast::num(1)]),
            )),
            (DirectRepr::Int { signed, bits: 32 }, DirectRepr::FnPtr) => {
                let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                Some(shim_call(ShimHelper::ResolveAddr, vec![u, jsast::num(1)]))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Int { signed, bits: 32 },
            ) => {
                let raw = if matches!(from_repr, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, f_id)
                } else {
                    f_id
                };
                Some(value::mask(
                    IntRepr::Number,
                    signed,
                    32,
                    self.ptr_addr(pointee, raw),
                ))
            }
            (
                DirectRepr::Int { signed, bits: 32 },
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let u = if signed { jsast::u32_wrap(f_id) } else { f_id };
                Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(to_repr, DirectRepr::ThinRef { .. }),
                    u,
                ))
            }
            (DirectRepr::FnPtr, DirectRepr::Float(32)) => {
                let addr = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![f_id, jsast::num(1)]));
                Some(f32_from_u32_expr(addr))
            }
            (DirectRepr::Float(32), DirectRepr::FnPtr) => {
                let bits = u32_from_f32_expr(f_id);
                Some(shim_call(
                    ShimHelper::ResolveAddr,
                    vec![bits, jsast::num(1)],
                ))
            }
            (
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
                DirectRepr::Float(32),
            ) => {
                let raw = if matches!(from_repr, DirectRepr::ThinRef { .. }) {
                    self.ref_value_to_raw(pointee, f_id)
                } else {
                    f_id
                };
                let addr = jsast::u32_wrap(self.ptr_addr(pointee, raw));
                Some(f32_from_u32_expr(addr))
            }
            (
                DirectRepr::Float(32),
                DirectRepr::ThinRawPtr { pointee } | DirectRepr::ThinRef { pointee },
            ) => {
                let bits = u32_from_f32_expr(f_id);
                Some(self.int32_to_thin_ptr_expr(
                    pointee,
                    matches!(to_repr, DirectRepr::ThinRef { .. }),
                    bits,
                ))
            }
            (
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
                DirectRepr::FnPtr | DirectRepr::ThinRawPtr { .. } | DirectRepr::ThinRef { .. },
            ) => {
                match self.convert_direct_ptr_or_fn(from_repr, to_repr, f_id, depth, speculative)? {
                    ThinPtrConv::Identity => return Ok(Some(ThinPtrConv::Identity)),
                    ThinPtrConv::Convert(e) => Some(e),
                    ThinPtrConv::Unsupported => return Ok(Some(ThinPtrConv::Unsupported)),
                }
            }
            (
                DirectRepr::WidePtr {
                    ty: t1,
                    pointee: p1,
                },
                DirectRepr::WidePtr {
                    ty: t2,
                    pointee: p2,
                },
            ) => match self.convert_wide_ptr_value((t1, p1), (t2, p2), f_id, depth, speculative)? {
                ThinPtrConv::Identity => return Ok(Some(ThinPtrConv::Identity)),
                ThinPtrConv::Convert(e) => Some(e),
                ThinPtrConv::Unsupported => return Ok(Some(ThinPtrConv::Unsupported)),
            },
            _ => None,
        };
        Ok(converted.map(|body| ThinPtrConv::Convert(bind_undef_guarded(body, expr.clone()))))
    }

    fn convert_same_width_pod_field(
        &mut self,
        from: TypeId,
        to: TypeId,
        expr: Expr,
        to_ind: bool,
        on_write: Option<&Expr>,
    ) -> Option<Expr> {
        let arrow = pod_codec::pod_transmute_arrow(self, from, to, true)?;
        let f_id = jsast::id("$f");
        let called = jsast::call(arrow, vec![f_id]);
        if to_ind {
            if let Some(cb) = on_write {
                let is_arr = self.is_js_array_aggregate(to);
                let o = jsast::id("$o");
                let is_obj = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, o.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, o.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::unary(
                        UnOp::Not,
                        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![o.clone()]),
                    ),
                );
                let proxied = live_writeback_proxy_with_action(
                    o.clone(),
                    None,
                    jsast::call(cb.clone(), Vec::new()),
                    is_arr,
                );
                let stmts = vec![
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$f"), jsast::undefined()),
                        vec![jsast::ret(jsast::undefined())],
                    ),
                    jsast::const_("$o", called),
                    jsast::ret(jsast::cond(is_obj, proxied, o)),
                ];
                return Some(jsast::call(
                    jsast::arrow_block(vec!["$f".to_owned()], stmts),
                    vec![expr],
                ));
            }
        }
        Some(bind_undef_guarded(called, expr))
    }

    /// Converts a single same-width field value (`from_ty -> to_ty`) inside a structural
    /// equal-size aggregate view callback (`cast_equal_size_structural_struct_ptr`).
    pub(in super::super) fn convert_same_width_field_value(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        expr: Expr,
        depth: u32,
        speculative: bool,
        on_write: Option<&Expr>,
    ) -> Res<ThinPtrConv> {
        let table = self.table;
        let from = table.peeled(from_ty);
        let to = table.peeled(to_ty);
        if from == to || (table.is_zst(from) && table.is_zst(to)) {
            return Ok(ThinPtrConv::Identity);
        }
        let from_ind = table.is_indirect(from);
        let to_ind = table.is_indirect(to);
        if !from_ind
            && !to_ind
            && !direct_reprs_differ(table, self.interns, self.plans.pod_flat, from, to)
        {
            return Ok(ThinPtrConv::Identity);
        }
        if from_ind
            && to_ind
            && !is_struct_vs_array_pair(table, self.plans.pod_flat, from, to)
            && !has_distinct_indirect_field_shape(
                table,
                self.interns,
                self.plans.pod_flat,
                from,
                to,
            )
        {
            return Ok(ThinPtrConv::Identity);
        }

        // 1. Pointer options (`Option<NonNull<T>>`, `Option<&T>`, `Option<fn()>`), whether
        //    direct (`NullNiche`/`SentinelNiche`) or indirect (`Tagged` in `dev` mode).
        if let Some(conv) = self.convert_same_width_ptr_option_field(
            (from, to),
            &expr,
            depth,
            speculative,
            on_write,
        )? {
            return Ok(conv);
        }

        // 2. Direct <-> Direct fields (integers, bool, floats, thin ptrs/refs, fn ptrs, wide ptrs).
        if !from_ind && !to_ind {
            if let Some(conv) =
                self.convert_same_width_direct_field(from, to, &expr, depth, speculative)?
            {
                return Ok(conv);
            }
        }

        // 3. Nested indirect structural aggregates (e.g. `OuterA { inner: InnerA }` <-> `OuterB`).
        if from_ind && to_ind {
            if let Some(nested) = self.build_structural_aggregate_field_expr(
                from,
                to,
                expr.clone(),
                depth + 1,
                speculative,
                on_write,
            )? {
                return Ok(ThinPtrConv::Convert(nested));
            }
        }

        // 4. Fallback to `pod_transmute_arrow` (e.g. `f64 <-> u64`, fieldless/niche enums,
        //    or direct <-> indirect POD subfields).
        if let Some(pod_expr) = self.convert_same_width_pod_field(from, to, expr, to_ind, on_write)
        {
            return Ok(ThinPtrConv::Convert(pod_expr));
        }

        Ok(ThinPtrConv::Unsupported)
    }

    fn thin_ptr_to_int32_arrow(&self, pointee: TypeId, is_ref: bool, to_signed: bool) -> Expr {
        let convert = |v: Expr| {
            let raw = if is_ref {
                self.ref_value_to_raw(pointee, v)
            } else {
                v
            };
            let addr = self.ptr_addr(pointee, raw);
            value::mask(IntRepr::Number, to_signed, 32, addr)
        };
        if self.table.is_zst(pointee) {
            jsast::arrow(vec!["$v".to_owned()], convert(jsast::id("$v")))
        } else {
            undef_guarded_arrow(convert)
        }
    }

    fn int32_to_thin_ptr_expr(&mut self, pointee: TypeId, is_ref: bool, u32_expr: Expr) -> Expr {
        let size = size_of(self.table, self.table.peeled(pointee)).unwrap_or(0);
        let resolve = if size > 0 {
            shim_call(
                ShimHelper::ResolveAddr,
                vec![u32_expr, jsast::num(size as f64)],
            )
        } else {
            shim_call(ShimHelper::ResolveAddr, vec![u32_expr])
        };
        let needs_raw_to_ref =
            is_ref && is_slot_pointee(self.table, pointee) && self.table.is_indirect(pointee);
        if !needs_raw_to_ref {
            return resolve;
        }
        self.raw_to_ref_guarded_callback(pointee, resolve)
    }

    fn int32_to_thin_ptr_arrow(
        &mut self,
        pointee: TypeId,
        is_ref: bool,
        from_signed: bool,
    ) -> Expr {
        let v = jsast::id("$v");
        let u = if from_signed { jsast::u32_wrap(v) } else { v };
        let body = self.int32_to_thin_ptr_expr(pointee, is_ref, u);
        undef_guarded_expr_arrow(body)
    }

    /// Callback-safe `raw_to_ref` that guards against numeric/non-slot pointers and allocates no
    /// outer-function mutable temporaries.
    pub(super) fn raw_to_ref_guarded_callback(&self, pointee: TypeId, raw: Expr) -> Expr {
        let table = self.table;
        if !is_slot_pointee(table, pointee) || !table.is_indirect(pointee) {
            return raw;
        }
        if self.soa_layout(pointee).is_some() {
            return raw;
        }
        let build = |r: Expr| -> Expr {
            let is_slot_obj = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, r.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, r.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_buf(r.clone()),
                    jsast::undefined(),
                ),
            );
            let as_ref = if let Some((element, length)) = self.flat_array_shape(pointee) {
                let mut args = vec![r.clone(), jsast::num(length as f64)];
                if let Some(es) = size_of(table, element).filter(|&s| s > 0) {
                    args.push(jsast::num(es as f64));
                }
                shim_call(ShimHelper::ArrayRef, args)
            } else if let Some(dag) = self.pod_init_dag(pointee) {
                shim_call(ShimHelper::PodInitRef, vec![r.clone(), dag])
            } else {
                jsast::index(ptr::slot_buf(r.clone()), ptr::slot_off(r.clone()))
            };
            jsast::cond(is_slot_obj, as_ref, r)
        };
        if matches!(raw, Expr::Ident(_)) {
            build(raw)
        } else {
            jsast::call(
                jsast::arrow(vec!["$r".to_owned()], build(jsast::id("$r"))),
                vec![raw],
            )
        }
    }

    /// A zero factory for a type whose zero is not the byte zero
    /// (`alloc_support.rs::non_byte_zero_factory`).
    fn non_byte_zero_factory(&self, ty: TypeId) -> Option<Expr> {
        let value = self.zero_value_for_heap_plan(ty, self.heap())?;
        (jsast::expr_to_string(&value) != "0").then(|| jsast::arrow(Vec::new(), value))
    }

    /// The exact scalar representation an aliasing byte-storage view may decode.
    ///
    /// A missing kind keeps aggregates, pointers, enums, and other semantic values on the precise
    /// refusal path in `__rt.unscale`; their size alone does not describe a JavaScript value.
    pub(in super::super) fn scalar_view_kind(&self, ty: TypeId) -> Option<Expr> {
        if value::is_host_boundary(self.table, ty) {
            return None;
        }
        let kind =
            match value::kind(self.table, self.table.peeled(ty)) {
                Some(TypeKind::Integer { signed, width }) if *width > IntWidth::W8 => Some(
                    format!("{}{}", if *signed { 'i' } else { 'u' }, width.bits()),
                ),
                Some(TypeKind::Float(FloatWidth::F32)) => Some("f32".to_owned()),
                Some(TypeKind::Float(FloatWidth::F64)) => Some("f64".to_owned()),
                Some(TypeKind::Char) => Some("u32".to_owned()),
                _ => None,
            };
        kind.map(jsast::string)
    }
}
