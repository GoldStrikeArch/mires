//! Aggregate, POD-element, offset-0 prefix, field-projection, and unsized-tail pointer casts.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{CellId, OpKind, Root};
use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr::{self, PtrProp, BUF, OFF};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, IntWidth, SpecializedEnumRepr, TypeId, TypeKind, TypeTable,
    WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{is_one_num, is_zero_num};
use super::super::value::{self, size_of};
use super::super::{decline, shim_call, JsCx, Res};
#[cfg(test)]
pub(crate) use super::cast::compute_erased_cast_facts;
pub(crate) use super::cast::ErasedCastFacts;
use super::cast::{
    direct_reprs_differ_at, live_writeback_proxy_with_action, pointee_reprs_differ, type_fp,
    wrap_read_arrow_live_writeback, ThinPtrConv, CAST_DEPTH,
};
pub(in super::super) use super::use_index::FieldRawViewMode;
use super::use_index::Offset0CastMode;
use super::{
    is_non_object_literal, parse_slot_literal, peel_seq, prop_access, scalar_int_le_spec,
    sequenced, sequenced_vec, unwrap_rt_box, ScaledSlotExpr, SlotExpr, SlotLiteralKind,
    WindowSlotExpr,
};

#[derive(Clone, Copy)]
pub(super) struct AggregateCastPair {
    pub(super) from_pointee: TypeId,
    pub(super) to_pointee: TypeId,
    pub(super) from: TypeId,
    pub(super) to: TypeId,
    pub(super) from_size: u64,
    pub(super) to_size: u64,
}

/// Request parameters for [`JsCx::cast_initialized_aggregate_ptr`].
pub(super) struct InitAggPtrCast {
    pub(super) pair: AggregateCastPair,
    pub(super) value: Expr,
    pub(super) depth: u32,
    pub(super) allow_temp: bool,
    pub(super) materialization: super::cast::CastMaterialization,
}

fn unwrap_unscale_refuse_stmt(raw_id: &Expr) -> mires_jsast::jsast::Stmt {
    let rt_id_ref = jsast::id("__rt");
    let ur_id = jsast::id("$ur");
    let raw_off_num = jsast::cond(
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(jsast::UnOp::TypeOf, ptr::slot_off(raw_id.clone())),
            jsast::string("number"),
        ),
        ptr::slot_off(raw_id.clone()),
        jsast::num(0),
    );
    let byte_off = jsast::binary(
        BinOp::Add,
        jsast::member(ur_id.clone(), "off"),
        jsast::binary(
            BinOp::Mul,
            raw_off_num,
            jsast::member(ur_id.clone(), "size"),
        ),
    );
    jsast::if_(
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(rt_id_ref.clone(), "_unscale_refuse_of"),
                    jsast::null(),
                ),
                raw_id.clone(),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                    jsast::string("object"),
                ),
                jsast::binary(
                    BinOp::And,
                    ptr::slot_buf(raw_id.clone()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, ptr::slot_buf(raw_id.clone())),
                        jsast::string("object"),
                    ),
                ),
            ),
        ),
        vec![
            jsast::const_(
                "$ur",
                jsast::method_call(
                    jsast::member(rt_id_ref, "_unscale_refuse_of"),
                    "get",
                    vec![ptr::slot_buf(raw_id.clone())],
                ),
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictNe, ur_id.clone(), jsast::undefined()),
                vec![jsast::expr_stmt(jsast::assign(
                    jsast::AssignTarget::ident("$raw".to_owned()),
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(ur_id.clone(), "origScale"),
                            jsast::undefined(),
                        ),
                        jsast::object_of(vec![
                            (ptr::BUF, jsast::member(ur_id.clone(), "buf")),
                            (ptr::OFF, byte_off.clone()),
                            (ptr::SCALE, jsast::member(ur_id.clone(), "origScale")),
                        ]),
                        ptr::slot(jsast::member(ur_id, "buf"), byte_off),
                    ),
                ))],
            ),
        ],
    )
}

fn build_reshape_to_tail_iife(
    value: Expr,
    header_factory: Expr,
    header_size: u64,
    element_size: u64,
) -> Expr {
    let p_id = jsast::id("$p");
    let raw_id = jsast::id("$raw");
    let b_id = jsast::id("$b");
    let blk_id = jsast::id("$blk");
    let a_id = jsast::id("$a");
    let rt_id = jsast::id("__rt");
    let str_len_expr = jsast::member(p_id.clone(), "length");
    // A ZST slice `*mut [()]` carries the underlying allocation pointer in `$p.$b`
    // (`{ $b: data, $o: 0, $l: len }`), so unwrap one nested `{ $b, $o }` slot layer before
    // checking `_heap_block` and passing the pointer to `__rt.retype_rc`.
    let unwrap_raw = jsast::cond(
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                p_id.clone(),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    ptr::slot_buf(p_id.clone()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, ptr::slot_buf(p_id.clone())),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_buf(ptr::slot_buf(p_id.clone())),
                    jsast::undefined(),
                ),
            ),
        ),
        ptr::slot_buf(p_id.clone()),
        p_id.clone(),
    );
    let unwrap_buf = jsast::cond(
        jsast::binary(
            BinOp::And,
            ptr::slot_buf(raw_id.clone()),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(rt_id.clone(), "_bv"),
                jsast::null(),
            ),
        ),
        jsast::method_call(
            jsast::member(rt_id, "_bv"),
            "unwrap_buf",
            vec![ptr::slot_buf(raw_id.clone())],
        ),
        ptr::slot_buf(raw_id.clone()),
    );
    let extract_buf = jsast::cond(
        jsast::binary(
            BinOp::And,
            raw_id.clone(),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                jsast::string("object"),
            ),
        ),
        unwrap_buf,
        jsast::null(),
    );
    let lookup_blk = jsast::cond(
        jsast::binary(BinOp::Ne, b_id.clone(), jsast::null()),
        shim_call(ShimHelper::HeapBlock, vec![b_id.clone()]),
        jsast::undefined(),
    );
    let active_expr = jsast::cond(
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(blk_id.clone(), "typed"),
            jsast::undefined(),
        ),
        jsast::member(blk_id.clone(), "typed"),
        b_id,
    );
    let is_unwritten = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_off(raw_id.clone()),
                jsast::num(0),
            ),
            jsast::binary(
                BinOp::Ge,
                jsast::member(blk_id.clone(), "bytes"),
                jsast::num(header_size as f64),
            ),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::And,
                    jsast::member(blk_id.clone(), "zeroed"),
                    jsast::member(blk_id.clone(), "fresh"),
                ),
                jsast::member(blk_id.clone(), "zfill"),
            ),
            jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("Array"), "isArray", vec![a_id.clone()]),
                jsast::method_call(
                    a_id,
                    "every",
                    vec![jsast::arrow(
                        vec!["$e".to_owned()],
                        jsast::binary(BinOp::StrictEq, jsast::id("$e"), jsast::undefined()),
                    )],
                ),
            ),
        ),
    );
    let can_reshape = jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(blk_id.clone(), "hdr"),
            jsast::undefined(),
        ),
        is_unwritten,
    );
    let unscale_raw = {
        let is_scaled_aligned = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                raw_id.clone(),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(raw_id.clone(), ptr::SCALE),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, ptr::slot_off(raw_id.clone())),
                        jsast::string("number"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(
                            BinOp::Rem,
                            ptr::slot_off(raw_id.clone()),
                            jsast::member(raw_id.clone(), ptr::SCALE),
                        ),
                        jsast::num(0),
                    ),
                ),
            ),
        );
        jsast::cond(
            is_scaled_aligned,
            ptr::slot(
                ptr::slot_buf(raw_id.clone()),
                jsast::binary(
                    BinOp::Div,
                    ptr::slot_off(raw_id.clone()),
                    jsast::member(raw_id.clone(), ptr::SCALE),
                ),
            ),
            raw_id.clone(),
        )
    };
    let stmts = vec![
        jsast::if_(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                jsast::string("string"),
            ),
            vec![jsast::ret(ptr::fat_dyn(p_id.clone(), str_len_expr))],
        ),
        jsast::let_("$raw", unwrap_raw),
        unwrap_unscale_refuse_stmt(&raw_id),
        jsast::const_("$b", extract_buf),
        jsast::const_("$blk", lookup_blk),
        jsast::if_(
            jsast::binary(BinOp::StrictNe, blk_id, jsast::undefined()),
            vec![
                jsast::const_("$a", active_expr),
                jsast::if_(
                    can_reshape,
                    vec![jsast::ret(shim_call(
                        ShimHelper::RetypeRc,
                        vec![
                            raw_id,
                            header_factory,
                            jsast::num(element_size as f64),
                            ptr::slot_len(p_id.clone()),
                        ],
                    ))],
                ),
            ],
        ),
        jsast::ret(ptr::fat_dyn(unscale_raw, ptr::slot_len(p_id))),
    ];
    jsast::call(
        jsast::arrow_block(vec!["$p".to_owned()], stmts),
        vec![value],
    )
}

/// One step in a reverse zero-offset prefix unprojection chain (innermost-to-outermost).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ReversePrefixStep {
    /// Zero-offset struct or tuple field key (`"field"` or tuple index).
    Field(FieldKey),
    /// Element `0` of a fixed-size array (`[E; N]` -> `E`).
    ArrayElem0,
}

impl<'a> JsCx<'a> {
    /// True iff `from_pointee -> to_pointee` is a non-slice 1-byte single-field struct-to-scalar
    /// cast (e.g. `*mut Align1<u8> -> *mut u8` / `*mut AtomicU8 -> *mut u8`) that qualifies for
    /// [`Self::emit_non_arithmetic_offset0_cast`]'s zero-Proxy field projection fast path.
    pub(in super::super) fn prefers_non_arithmetic_byte_struct_cast(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
    ) -> bool {
        let table = self.table;
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && self.pod_flat_layout(from).is_none()
            && self.pod_flat_layout(to).is_none()
            && size_of(table, from) == Some(1)
            && size_of(table, to) == Some(1)
            && !table.is_indirect(to)
            && self.offset0_struct_field_chain(from, to).is_some()
            && self.offset0_cast_mode(from, to) != Offset0CastMode::None
    }

    /// Compile-time fast path for 1-byte single-field struct casts (`UnsafeCell<u8>`,
    /// `Align1<u8>`, `AtomicU8` -> `u8`): emits inline field-chain dereferencing with `$pr`
    /// provenance preservation and lazy fallback to `__rt.pod_view`.
    pub(in super::super) fn fold_single_field_pod_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        read_arrow: Expr,
        write_arrow: Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        fold_single_field_pod_view_with(
            table,
            interns,
            from,
            to,
            value,
            &mut || self.alloc_temp(),
            |slot| shim_call(ShimHelper::PodView, vec![slot, read_arrow, write_arrow]),
        )
    }

    /// Compile-time fast path for `count == 1` single-field struct chains (`UnsafeCell<usize>`,
    /// `AtomicUsize`, `AtomicPtr`, `Cell<usize>`): emits inline field-chain dereferencing with
    /// `$pr` provenance preservation and lazy fallback to `__rt.pod_elem_view` for uninitialized
    /// slots (`MaybeUninit`) or numeric/non-string pointers.
    fn fold_single_field_pod_elem_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        dag: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        fold_single_field_pod_elem_view_with(table, interns, from, to, value, dag, &mut || {
            self.alloc_temp()
        })
    }

    /// Homogeneous-element aggregate <-> element pointer (`GenericArray<i32, U4> <-> *const i32`)
    /// and equal-or-shrinking aggregate -> aggregate over the same homogeneous leaf type
    /// (`from_size >= to_size`, keeping size-growing struct puns like `Pair -> Triple` a zombie).
    fn cast_pod_elem_aggregate_ptr(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        if self.pod_flat_layout(from).is_some() || self.pod_flat_layout(to).is_some() {
            return None;
        }
        if !(to_size == 1 && !table.is_indirect(to)) {
            if let Some((count, dag)) = self.classify_pod_elem_dag(from, to, true) {
                if count == 1
                    && allow_temp
                    && self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
                {
                    if let Some(folded) =
                        self.fold_single_field_pod_elem_view(from, to, value, &dag)
                    {
                        return Some(folded);
                    }
                }
                return Some(shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(count as f64), dag],
                ));
            }
        }
        if !(from_size == 1 && !table.is_indirect(from)) {
            if let Some((count, dag)) = self.classify_pod_elem_dag(to, from, true) {
                let view_call = |p: Expr| {
                    shim_call(
                        ShimHelper::PodUnelemView,
                        vec![p, jsast::num(count as f64), dag],
                    )
                };
                if let Some(chain) = self.zero_offset_field_chain(to, from) {
                    let key_expr = self.zero_offset_chain_expr(&chain).ok()?;
                    return Some(shim_call(
                        ShimHelper::PodUnprojectOr,
                        vec![
                            value.clone(),
                            key_expr,
                            jsast::arrow(vec!["$p".to_owned()], view_call(jsast::id("$p"))),
                        ],
                    ));
                }
                return Some(view_call(value.clone()));
            }
        }
        if from != to
            && from_size == to_size
            && self.zero_offset_field(from, to).is_none()
            && self.zero_offset_field(to, from).is_none()
        {
            if let Some((from_cnt, from_dag, to_cnt, to_dag)) =
                super::super::pod_codec::classify_common_pod_elem_dags(
                    table,
                    self.interns,
                    from,
                    to,
                )
            {
                let elems = shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                );
                return Some(shim_call(
                    ShimHelper::PodUnelemView,
                    vec![elems, jsast::num(to_cnt as f64), to_dag],
                ));
            }
        }
        if from != to && from_size >= to_size {
            if let Some((leaf_ty, from_cnt, from_dag)) = self.classify_pod_elem_dag_auto(from) {
                if let Some((to_cnt, to_dag)) = self.classify_pod_elem_dag(to, leaf_ty, true) {
                    let elems = shim_call(
                        ShimHelper::PodElemView,
                        vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                    );
                    return Some(shim_call(
                        ShimHelper::PodUnelemView,
                        vec![elems, jsast::num(to_cnt as f64), to_dag],
                    ));
                }
            }
        }
        None
    }

    /// Equal-size heterogeneous byte-viewable POD struct/tuple cast (e.g.
    /// `*const Repr(*const (), [u8; 3], LastByte) -> *const HeapBuffer { ptr, len }`): routes
    /// through `pod_byte_view` + `pod_unbyte_view` for full bidirectional field-mutating aliasing.
    /// When `allow_mixed_ptr` is `false`, only pure numeric/bool POD aggregates
    /// (`HomogeneousBytes | PodScalars`) match so structs with pointer/ref/slice/option fields
    /// are first adapted structurally by [`Self::cast_equal_size_structural_struct_ptr`].
    fn cast_equal_size_pod_byte_struct_ptr(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        allow_mixed_ptr: bool,
    ) -> Option<Expr> {
        if from == to
            || from_size != to_size
            || from_size == 0
            || self.plans.byte_views.elide_scale_scalar()
            || self.pod_flat_layout(from).is_some()
            || self.pod_flat_layout(to).is_some()
        {
            return None;
        }
        let (from_kind, from_sz, from_dag) = self.classify_pod_byte_dag(from)?;
        let (to_kind, to_sz, to_dag) = self.classify_pod_byte_dag(to)?;
        if from_sz != from_size || to_sz != to_size {
            return None;
        }
        if !allow_mixed_ptr
            && (from_kind == super::super::pod_codec::PodByteKind::MixedBytePtr
                || to_kind == super::super::pod_codec::PodByteKind::MixedBytePtr)
        {
            return None;
        }
        let bytes = shim_call(
            ShimHelper::PodByteView,
            vec![value.clone(), jsast::num(from_sz as f64), from_dag],
        );
        Some(shim_call(
            ShimHelper::PodUnbyteView,
            vec![bytes, jsast::num(to_sz as f64), to_dag],
        ))
    }

    pub(super) fn is_js_array_aggregate(&self, ty: TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        self.pod_flat_layout(peeled).is_some()
            || matches!(
                value::kind(self.table, peeled),
                Some(
                    TypeKind::Array { .. }
                        | TypeKind::Tuple(_)
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. }
                )
            )
    }

    /// Structural field-by-field equal-size aggregate pointer cast (`Struct` / `Tuple` / `Closure`)
    /// for matching non-ZST `(offset, size)` fields. Preserves live pointer/reference/slice/
    /// function-pointer/`Option<Ptr>` provenance, works even when `elide_scale_scalar()` is active,
    /// and wraps mutable reads in a live write-back Proxy so `&mut *p` mutations propagate back.
    fn cast_equal_size_structural_struct_ptr(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        depth: u32,
    ) -> Res<Option<Expr>> {
        if from == to
            || from_size != to_size
            || from_size == 0
            || depth >= CAST_DEPTH
            || !self.table.is_indirect(from)
            || !self.table.is_indirect(to)
        {
            return Ok(None);
        }
        let Some((from_agg, to_agg)) =
            match_structural_agg_pair(self.table, self.interns, self.plans.pod_flat, from, to)
        else {
            return Ok(None);
        };

        // Speculatively build `wr` (`to -> from`) first so `rd` knows whether live write-back
        // Proxy wrapping is writable or read-only.
        let v_id = jsast::id("$v");
        let wr_z_len = self.state.zombies.len();
        let (wr, wr_writable) = match self
            .build_structural_container_expr(&to_agg, &from_agg, &v_id, depth, true, None)?
        {
            Some((wr_obj, _)) if self.state.zombies.len() == wr_z_len => (
                jsast::arrow(
                    vec!["$v".to_owned()],
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::undefined()),
                        jsast::undefined(),
                        wr_obj,
                    ),
                ),
                true,
            ),
            _ => {
                self.state.zombies.truncate(wr_z_len);
                (jsast::null(), false)
            }
        };

        let rd_z_len = self.state.zombies.len();
        let cb_id = jsast::id("$cb");
        let on_write = wr_writable.then_some(&cb_id);
        let Some((rd_obj, used_nested_cb)) = self
            .build_structural_container_expr(&from_agg, &to_agg, &v_id, depth, false, on_write)?
        else {
            self.state.zombies.truncate(rd_z_len);
            return Ok(None);
        };

        let rd = if wr_writable {
            let wb_id = jsast::id("$wb");
            let o_id = jsast::id("$o");
            let is_to_array = matches!(to_agg.container, StructuralContainer::Positional { .. });
            let mut stmts = vec![jsast::if_(
                jsast::binary(BinOp::StrictEq, v_id, jsast::undefined()),
                vec![jsast::ret(jsast::undefined())],
            )];
            if used_nested_cb {
                stmts.push(jsast::const_(
                    "$cb",
                    jsast::arrow(Vec::new(), jsast::call(wb_id.clone(), vec![o_id.clone()])),
                ));
            }
            stmts.push(jsast::const_("$o", rd_obj));
            stmts.push(jsast::ret(live_writeback_proxy_with_action(
                o_id,
                None,
                jsast::call(wb_id, vec![jsast::id("$t")]),
                is_to_array,
            )));
            jsast::arrow_block(vec!["$v".to_owned(), "$wb".to_owned()], stmts)
        } else {
            jsast::arrow(
                vec!["$v".to_owned()],
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, v_id, jsast::undefined()),
                    jsast::undefined(),
                    rd_obj,
                ),
            )
        };

        Ok(Some(shim_call(
            ShimHelper::PodView,
            vec![value.clone(), rd, wr],
        )))
    }

    pub(super) fn build_structural_aggregate_field_expr(
        &mut self,
        from: TypeId,
        to: TypeId,
        input: Expr,
        depth: u32,
        speculative: bool,
        on_write: Option<&Expr>,
    ) -> Res<Option<Expr>> {
        if depth >= CAST_DEPTH {
            return Ok(None);
        }
        let Some((from_agg, to_agg)) =
            match_structural_agg_pair(self.table, self.interns, self.plans.pod_flat, from, to)
        else {
            return Ok(None);
        };
        let param_name = format!("$s{depth}");
        let param_id = jsast::id(param_name.clone());
        let z_len = self.state.zombies.len();
        let Some((built, _)) = self.build_structural_container_expr(
            &from_agg,
            &to_agg,
            &param_id,
            depth,
            speculative,
            on_write,
        )?
        else {
            self.state.zombies.truncate(z_len);
            return Ok(None);
        };
        if speculative && self.state.zombies.len() > z_len {
            self.state.zombies.truncate(z_len);
            return Ok(None);
        }
        let wrapped = if let Some(cb) = on_write {
            let is_to_array = matches!(to_agg.container, StructuralContainer::Positional { .. });
            let o_id = jsast::id("$o");
            let stmts = vec![
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, param_id, jsast::undefined()),
                    vec![jsast::ret(jsast::undefined())],
                ),
                jsast::const_("$o", built),
                jsast::ret(live_writeback_proxy_with_action(
                    o_id,
                    None,
                    jsast::call(cb.clone(), Vec::new()),
                    is_to_array,
                )),
            ];
            jsast::call(jsast::arrow_block(vec![param_name], stmts), vec![input])
        } else {
            jsast::call(
                jsast::arrow(
                    vec![param_name],
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, param_id, jsast::undefined()),
                        jsast::undefined(),
                        built,
                    ),
                ),
                vec![input],
            )
        };
        Ok(Some(wrapped))
    }

    fn build_structural_container_expr(
        &mut self,
        from_agg: &StructuralAgg,
        to_agg: &StructuralAgg,
        src_obj: &Expr,
        depth: u32,
        speculative: bool,
        on_write: Option<&Expr>,
    ) -> Res<Option<(Expr, bool)>> {
        let mut converted_fields: Vec<(&StructuralField, Expr)> =
            Vec::with_capacity(to_agg.live.len());
        let mut used_nested_cb = false;
        for (ff, tf) in from_agg.live.iter().zip(to_agg.live.iter()) {
            let read_field = match &ff.key {
                ShapeKey::Name(name) => prop_access(src_obj.clone(), name),
                ShapeKey::Index(idx) => jsast::index(src_obj.clone(), jsast::num(*idx as f64)),
            };
            let field_expr = match self.convert_same_width_field_value(
                ff.ty,
                tf.ty,
                read_field.clone(),
                depth + 1,
                speculative,
                on_write,
            )? {
                ThinPtrConv::Identity => read_field,
                ThinPtrConv::Convert(e) => {
                    if on_write.is_some() && self.table.is_indirect(tf.ty) {
                        used_nested_cb = true;
                    }
                    e
                }
                ThinPtrConv::Unsupported => return Ok(None),
            };
            converted_fields.push((tf, field_expr));
        }
        let container_expr = match &to_agg.container {
            StructuralContainer::Struct { zst_keys } => {
                let mut props = Vec::with_capacity(zst_keys.len() + converted_fields.len());
                for zk in zst_keys {
                    props.push((zk.clone(), jsast::undefined()));
                }
                for (tf, expr) in converted_fields {
                    let ShapeKey::Name(ref name) = tf.key else {
                        return Ok(None);
                    };
                    props.push((name.clone(), expr));
                }
                jsast::object(props)
            }
            StructuralContainer::Positional { arity } => {
                let mut elems = vec![jsast::undefined(); *arity];
                for (tf, expr) in converted_fields {
                    let ShapeKey::Index(idx) = tf.key else {
                        return Ok(None);
                    };
                    let Some(slot) = elems.get_mut(idx as usize) else {
                        return Ok(None);
                    };
                    *slot = expr;
                }
                jsast::array(elems)
            }
        };
        Ok(Some((container_expr, used_nested_cb)))
    }

    /// Lowers a proven non-arithmetic, non-escaping offset-0 `*Struct -> *Field0` cast directly
    /// to a plain field slot `{ $b: ..., $o: last_key }`, avoiding `pod_elem_view` Proxy
    /// allocations on hot paths while preserving uninitialized-slot write fallbacks.
    fn emit_non_arithmetic_offset0_cast(
        &mut self,
        cast: &AggregateCastPair,
        keys: &[FieldKey],
        mode: Offset0CastMode,
        value: Expr,
    ) -> Res<Expr> {
        let AggregateCastPair {
            from,
            to,
            from_size,
            to_size,
            ..
        } = *cast;
        let access_field =
            |interns: &mires_object::jir::Interns, base: Expr, key: FieldKey| -> Res<Expr> {
                match key {
                    FieldKey::Name(name) => Ok(prop_access(
                        base,
                        super::super::require_interned_str(
                            interns,
                            name,
                            OpClass::Cast,
                            "offset-0 cast field name",
                        )?,
                    )),
                    FieldKey::Index(idx) => Ok(jsast::index(base, jsast::num(idx as f64))),
                    FieldKey::Transparent => Ok(base),
                }
            };
        let is_obj_expr = |e: &Expr| {
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, e.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let last_key = *keys.last().expect("non-empty offset-0 chain");
        let last_key_expr = self.field_key_expr(last_key)?;

        let value = match unwrap_rt_box(value) {
            Ok((prefix, inner)) => {
                let mut base = inner;
                for &key in &keys[..keys.len() - 1] {
                    base = access_field(self.interns, base, key)?;
                }
                return Ok(sequenced_vec(prefix, ptr::slot(base, last_key_expr)));
            }
            Err(orig) => orig,
        };

        let build_chain =
            |this: &mut Self, mut cond: Expr, first_read: Expr| -> Res<(Expr, Expr)> {
                let t0_name = this.alloc_temp();
                let t0 = jsast::id(t0_name.clone());
                let step0 = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(t0_name), first_read),
                    is_obj_expr(&t0),
                ]);
                cond = jsast::binary(BinOp::And, cond, step0);
                let mut cur = t0;
                for &key in &keys[..keys.len() - 1] {
                    let next_name = this.alloc_temp();
                    let next_id = jsast::id(next_name.clone());
                    let read = access_field(this.interns, cur, key)?;
                    let step = jsast::seq(vec![
                        jsast::assign(jsast::AssignTarget::ident(next_name), read),
                        is_obj_expr(&next_id),
                    ]);
                    cond = jsast::binary(BinOp::And, cond, step);
                    cur = next_id;
                }
                Ok((cond, ptr::slot(cur, last_key_expr.clone())))
            };

        let make_fallback = |this: &mut Self, slot: Expr| -> Expr {
            if from_size == 1
                && to_size == 1
                && !this.table.is_indirect(to)
                && this.pod_flat_layout(from).is_none()
            {
                if !this.plans.byte_views.elide_scale_scalar() {
                    if let Some(TypeKind::Integer {
                        signed,
                        width: IntWidth::W8,
                    }) = value::kind(this.table, to)
                    {
                        if let Some((
                            super::super::pod_codec::PodByteKind::HomogeneousBytes,
                            size,
                            dag,
                        )) = this.classify_pod_byte_dag(from)
                        {
                            let mut arguments = vec![slot, jsast::num(size as f64), dag];
                            if *signed {
                                arguments.push(Expr::Bool(true));
                            }
                            return shim_call(ShimHelper::PodByteView, arguments);
                        }
                    }
                }
                if let Some(read_arrow) =
                    super::super::pod_codec::pod_transmute_arrow(this, from, to, true)
                {
                    let write_arrow = if mode == Offset0CastMode::ReadWrite {
                        super::super::pod_codec::pod_transmute_arrow(this, to, from, true)
                            .unwrap_or_else(jsast::null)
                    } else {
                        jsast::null()
                    };
                    return shim_call(ShimHelper::PodView, vec![slot, read_arrow, write_arrow]);
                }
            }
            if mode == Offset0CastMode::ReadWrite {
                if let Some(fb) =
                    this.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &slot, false)
                {
                    return fb;
                }
            }
            slot
        };

        let (mut prefix, tail) = peel_seq(value);
        if let Some(slot) = parse_plain_or_owned_field_slot(&tail) {
            if !is_non_object_literal(slot.buf) {
                let base = slot.buf.clone();
                let off = slot.off.clone();
                let base_ref = if matches!(&base, Expr::Ident(_))
                    && !super::super::ast_util::expr_has_side_effect(&off)
                {
                    base
                } else {
                    let tb = self.alloc_temp();
                    prefix.push(jsast::assign(jsast::AssignTarget::ident(tb.clone()), base));
                    jsast::id(tb)
                };
                let off_ref = if matches!(&off, Expr::Ident(_) | Expr::Num(_) | Expr::Str(_)) {
                    off
                } else {
                    let to_var = self.alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::ident(to_var.clone()),
                        off,
                    ));
                    jsast::id(to_var)
                };
                let first_read = match &off_ref {
                    Expr::Str(field) => prop_access(base_ref.clone(), field),
                    _ => jsast::index(base_ref.clone(), off_ref.clone()),
                };
                let rebuilt_slot = slot.rebuild(base_ref.clone(), off_ref);
                let (cond, fast) = build_chain(self, is_obj_expr(&base_ref), first_read)?;
                let fb = make_fallback(self, rebuilt_slot);
                return Ok(sequenced_vec(prefix, jsast::cond(cond, fast, fb)));
            }
        }

        let (setup, p) = self.reread(sequenced_vec(prefix, tail), &[]);
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    is_obj_expr(&p),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p.clone(), ptr::WINDOW),
                    jsast::undefined(),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) = build_chain(self, base_guard, first_read)?;
        let fb = make_fallback(self, p);
        Ok(sequenced(setup, jsast::cond(cond, fast, fb)))
    }

    /// The initialized sized-pointer cast rows after array windowing and 1-byte identity checks:
    /// sole-field reprojection, single- and multi-level offset-0 layout-prefix casts, equal-size
    /// POD pointer views (`*const Identifier -> *const NonZero<u64>`), and byte scale/unscale.
    fn cast_pod_struct_to_array_ptr(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
    ) -> Option<Expr> {
        if from_size == 0 || self.pod_flat_layout(from).is_some() {
            return None;
        }
        let table = self.table;
        let (element, length) = self.flat_array_shape(to)?;
        let elem_ty = table.peeled(element);
        if let Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) = value::kind(table, elem_ty)
        {
            if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                self.classify_pod_byte_dag(from)
            {
                if from_size == to_size || !self.plans.byte_views.elide_scale_scalar() {
                    let mut arguments = vec![value.clone(), jsast::num(size as f64), dag];
                    if *signed {
                        arguments.push(Expr::Bool(true));
                    }
                    if from_size == to_size {
                        return Some(shim_call(ShimHelper::PodByteArrayView, arguments));
                    }
                    let byte_view =
                        SlotExpr::from_expr(shim_call(ShimHelper::PodByteView, arguments));
                    return Some(byte_view.into_pod_window(Some(length)).into_expr());
                }
            }
        }
        if from_size == to_size {
            if let Some((count, dag)) = self.classify_pod_elem_dag(from, elem_ty, false) {
                if count == length {
                    return Some(shim_call(
                        ShimHelper::PodElemArrayView,
                        vec![value.clone(), jsast::num(count as f64), dag],
                    ));
                }
            }
        }
        None
    }

    fn try_cast_homogeneous_byte_to_byte(
        &mut self,
        cast: &AggregateCastPair,
        value: &Expr,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        if cast.to_size != 1
            || table.is_indirect(cast.to)
            || self.plans.byte_views.elide_scale_scalar()
            || self.pod_flat_layout(cast.from).is_some()
        {
            return None;
        }
        let Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) = value::kind(table, cast.to)
        else {
            return None;
        };
        let (super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag) =
            self.classify_pod_byte_dag(cast.from)?
        else {
            return None;
        };
        if size == 1
            && allow_temp
            && self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
        {
            let interns = self.interns;
            let signed = *signed;
            if let Some(folded) = fold_single_field_pod_view_with(
                table,
                interns,
                cast.from,
                cast.to,
                value,
                &mut || self.alloc_temp(),
                |slot| {
                    let mut arguments = vec![slot, jsast::num(1.0), dag.clone()];
                    if signed {
                        arguments.push(Expr::Bool(true));
                    }
                    shim_call(ShimHelper::PodByteView, arguments)
                },
            ) {
                return Some(folded);
            }
        }
        let mut arguments = vec![value.clone(), jsast::num(size as f64), dag];
        if *signed {
            arguments.push(Expr::Bool(true));
        }
        Some(shim_call(ShimHelper::PodByteView, arguments))
    }

    fn try_cast_equal_size_pod_view(
        &mut self,
        cast: &AggregateCastPair,
        value: &Expr,
    ) -> Option<Expr> {
        if cast.from_size != cast.to_size || cast.from_size == 0 {
            return None;
        }
        let read_arrow =
            super::super::pod_codec::pod_transmute_arrow(self, cast.from, cast.to, true)?;
        let write_arrow =
            super::super::pod_codec::pod_transmute_arrow(self, cast.to, cast.from, true);
        let (rd, wr) = match write_arrow {
            Some(wr) if self.table.is_indirect(cast.to) => {
                let rd =
                    wrap_read_arrow_live_writeback(read_arrow, self.is_js_array_aggregate(cast.to));
                (rd, wr)
            }
            Some(wr) => (read_arrow, wr),
            None => (read_arrow, jsast::null()),
        };
        let mut args = vec![value.clone(), rd, wr];
        if !self.table.is_indirect(cast.from) {
            args.push(Expr::Bool(true));
        }
        Some(shim_call(ShimHelper::PodView, args))
    }

    fn cast_aggregate_ptr_to_byte_ptr(&mut self, cast: &AggregateCastPair, value: Expr) -> Expr {
        let table = self.table;
        if self.opts.is_optimized() && self.all_scale_casts_flow_only_to_dealloc(cast.from, cast.to)
        {
            return value;
        }
        if let Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) = value::kind(table, cast.to)
        {
            if self.scalar_view_kind(cast.from_pointee).is_some()
                && self.is_local_scalar_byte_copy_cast_input(&value)
            {
                return jsast::undefined();
            }
            if !self.plans.byte_views.elide_scale_scalar() {
                if let Some(kind) = self.scalar_view_kind(cast.from_pointee) {
                    return SlotExpr::from_expr(value)
                        .scale_scalar(cast.from_size, kind, *signed)
                        .into_expr();
                }
                if self.pod_flat_layout(cast.from).is_none() {
                    if let Some((
                        super::super::pod_codec::PodByteKind::MixedBytePtr
                        | super::super::pod_codec::PodByteKind::PodScalars,
                        size,
                        dag,
                    )) = self.classify_pod_byte_dag(cast.from)
                    {
                        let mut arguments = vec![value, jsast::num(size as f64), dag];
                        if *signed {
                            arguments.push(Expr::Bool(true));
                        }
                        return shim_call(ShimHelper::PodByteView, arguments);
                    }
                }
            }
        }
        let clone_arg = self.non_scalar_clone_arg(cast.from_pointee);
        let field_map = if !self.plans.byte_views.elide_scale_scalar() {
            self.aggregate_field_layout(cast.from)
                .map(|fm| self.hoist_ptr_const("$fm", fm))
        } else {
            None
        };
        SlotExpr::from_expr(value)
            .scale(cast.from_size, clone_arg, field_map)
            .into_expr()
    }

    fn try_cast_post_byte_aggregate_ptr(
        &mut self,
        cast: &AggregateCastPair,
        value: Expr,
    ) -> Res<Option<Expr>> {
        // C-style `#[repr(C)]` flattened struct-prefix narrowing cast: both types are `#[repr(C)]`
        // structs, `to_size <= from_size`, and every non-ZST field of `to` matches a field of
        // `from` at the exact same byte offset, property key, and compatible value representation.
        if cast.to_size <= cast.from_size
            && is_repr_c_layout_prefix_struct(
                self.table,
                self.interns,
                self.plans.pod_flat,
                cast.from,
                cast.to,
                0,
            )
        {
            return Ok(Some(value));
        }
        // Container-of / `Arc::from_raw` / `Rc::from_raw` / `Weak::from_raw`: casting a pointer
        // backed off by `byte_sub(offset_of!(To, field))` from `*const Field` to `*mut To`.
        let rev_fields = self.nonzero_offset_fields(cast.to, Some(cast.from));
        if !rev_fields.is_empty() {
            let pairs = self.field_offset_pairs_expr(&rev_fields)?;
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return Ok(Some(shim_call(
                ShimHelper::UnprojectField,
                vec![value, pairs],
            )));
        }
        // Distinct-size multi-byte POD re-striding inside `core::slice::align_to` / `align_to_mut`
        // (e.g. `*const U64 -> *const U64U64U32`). Scoped to `core/src/slice/mod.rs` origins so
        // arbitrary user size-changing struct pointer puns (`Pair -> Triple` in `zombie_reachable`)
        // remain compile-time zombies and all byte-view / `as_chunks` guards stay unchanged.
        if cast.from_size > 1
            && cast.to_size > 1
            && cast.from_size != cast.to_size
            && self.is_slice_align_to_origin()
            && self.flat_array_shape(cast.from).is_none()
            && self.flat_array_shape(cast.to).is_none()
        {
            if let (Some((pack_from, unpack_from)), Some((pack_to, unpack_to))) = (
                super::super::pod_codec::pod_pack_unpack_arrows(self, cast.from),
                super::super::pod_codec::pod_pack_unpack_arrows(self, cast.to),
            ) {
                return Ok(Some(shim_call(
                    ShimHelper::PodStrideView,
                    vec![
                        value,
                        jsast::num(cast.from_size as f64),
                        jsast::num(cast.to_size as f64),
                        pack_from,
                        unpack_to,
                        pack_to,
                        unpack_from,
                    ],
                )));
            }
        }
        // Dangling-sentinel / container -> non-zero-offset field cast (the dual of `rev_fields`,
        // e.g. `Weak::as_ptr` casting a dangling `*mut RcInner<T>` / `*mut ArcInner<T>` sentinel
        // to `*const T` after `is_dangling(ptr)`). Passes null/numeric/dangling sentinels through
        // unchanged and fails closed (`__rt.abort_error`) on any live object pointer.
        if !self
            .nonzero_offset_fields(cast.from, Some(cast.to))
            .is_empty()
        {
            let empty_pairs = self.hoist_ptr_const("$fp", jsast::array(Vec::new()));
            if self.table.crosses_transparent_union(cast.from_pointee)
                && self.table.is_indirect(cast.from)
            {
                return Ok(Some(Self::wrap_uninit_cast(
                    value,
                    cast.from_size,
                    cast.to_size,
                    shim_call(
                        ShimHelper::UnprojectField,
                        vec![jsast::id("$p"), empty_pairs],
                    ),
                )));
            }
            return Ok(Some(shim_call(
                ShimHelper::UnprojectField,
                vec![value, empty_pairs],
            )));
        }
        Ok(None)
    }

    fn wrap_uninit_cast(value: Expr, from_size: u64, to_size: u64, fallback_body: Expr) -> Expr {
        let fallback = jsast::arrow(vec!["$p".to_owned()], fallback_body);
        shim_call(
            ShimHelper::UninitCast,
            vec![
                value,
                jsast::num(from_size as f64),
                jsast::num(to_size as f64),
                fallback,
            ],
        )
    }

    pub(super) fn cast_initialized_aggregate_ptr(
        &mut self,
        req: InitAggPtrCast,
    ) -> Res<Option<Expr>> {
        let InitAggPtrCast {
            pair: cast,
            value,
            depth,
            allow_temp,
            materialization,
        } = req;
        let AggregateCastPair {
            from_pointee,
            from,
            to,
            from_size,
            to_size,
            ..
        } = cast;
        let table = self.table;
        // Null/sentinel-niche enum (e.g. `Option<String>`, `Option<Vec<T>>`) stores its `Some`
        // payload directly in the same slot, so casting between `*const Option<T>` and `*const T`
        // at offset 0 is an identity pointer cast (`Option::as_slice`).
        if from_size == to_size
            && (is_niche_payload_pair(table, from, to) || is_niche_payload_pair(table, to, from))
        {
            return Ok(Some(value));
        }
        if is_erased_tail_struct_pair(table, self.interns, self.plans.pod_flat, from, to) {
            return Ok(Some(value));
        }
        if materialization == super::cast::CastMaterialization::AllowDeferred
            && to_size == 1
            && !table.is_indirect(to)
            && self.opts.is_optimized()
            && self.all_scale_casts_flow_only_to_dealloc(from, to)
        {
            return Ok(Some(value));
        }
        // Homogeneous-byte aggregate -> homogeneous-byte aggregate of distinct layout (e.g.
        // `inout::InOutBuf::into_chunks` casting `*mut GenericArray<u8, U64>` ->
        // `*mut GenericArray<GenericArray<u8, U64>, U1>` or `ParBlocks`): route through
        // `pod_byte_view` + `pod_unbyte_view`, which O(1)-unwraps existing byte-backed views
        // and keeps full bidirectional byte aliasing.
        if from != to
            && !self.plans.byte_views.elide_scale_scalar()
            && self.pod_flat_layout(from).is_none()
            && self.pod_flat_layout(to).is_none()
        {
            if let (
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, from_sz, from_dag)),
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, to_sz, to_dag)),
            ) = (
                self.classify_pod_byte_dag(from),
                self.classify_pod_byte_dag(to),
            ) {
                let bytes = shim_call(
                    ShimHelper::PodByteView,
                    vec![value, jsast::num(from_sz as f64), from_dag],
                );
                return Ok(Some(shim_call(
                    ShimHelper::PodUnbyteView,
                    vec![bytes, jsast::num(to_sz as f64), to_dag],
                )));
            }
        }
        if materialization == super::cast::CastMaterialization::AllowDeferred
            && self.opts.is_optimized()
            && allow_temp
            && !table.crosses_transparent_union(from_pointee)
            && self.pod_flat_layout(from).is_none()
            && self.pod_flat_layout(to).is_none()
            && (to_size > 1 || table.is_indirect(to) || (from_size == 1 && to_size == 1))
        {
            if let Some(keys) = self.offset0_struct_field_chain(from, to) {
                let mode = self.offset0_cast_mode(from, to);
                if mode != Offset0CastMode::None {
                    return Ok(Some(
                        self.emit_non_arithmetic_offset0_cast(&cast, &keys, mode, value)?,
                    ));
                }
            }
        }
        // Homogeneous-byte aggregate -> byte pointer (`GenericArray<u8, N> -> *const/mut u8`,
        // `#[repr(C)] struct Bytes { a: u8, b: u8 } -> *const/mut u8`) must precede
        // `reproject_to_field` / `zero_offset_field` so 1-byte and multi-byte homogeneous structs
        // expose a contiguous numeric-offset byte view rather than a single string-keyed field.
        if let Some(byte_view) = self.try_cast_homogeneous_byte_to_byte(&cast, &value, allow_temp) {
            return Ok(Some(byte_view));
        }
        if let Some(elem_cast) =
            self.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &value, allow_temp)
        {
            return Ok(Some(elem_cast));
        }
        if !table.crosses_transparent_union(from_pointee) {
            if let Some(reprojected) = self.reproject_to_field(from, to, &value, depth) {
                return Ok(Some(reprojected));
            }
        } else if table.is_indirect(from) {
            if let Some(reprojected) = self.reproject_to_field(from, to, &jsast::id("$p"), depth) {
                return Ok(Some(Self::wrap_uninit_cast(
                    value,
                    from_size,
                    to_size,
                    reprojected,
                )));
            }
        }
        if to_size > 1 || table.is_indirect(to) {
            if let Some(key) = self.zero_offset_field(from, to) {
                if !table.crosses_transparent_union(from_pointee) {
                    return Ok(Some(shim_call(
                        ShimHelper::Prefix,
                        vec![
                            value,
                            self.field_key_expr(key)?,
                            jsast::num(from_size as f64),
                        ],
                    )));
                }
                if table.is_indirect(from) {
                    return Ok(Some(Self::wrap_uninit_cast(
                        value,
                        from_size,
                        to_size,
                        shim_call(
                            ShimHelper::Prefix,
                            vec![
                                jsast::id("$p"),
                                self.field_key_expr(key)?,
                                jsast::num(from_size as f64),
                            ],
                        ),
                    )));
                }
            }
        }
        if let Some(chain) = self.zero_offset_field_chain(to, from) {
            return Ok(Some(self.cast_zero_offset_field_ptr(&cast, &chain, value)?));
        }
        // Multi-level offset-0 layout-prefix cast (structs/tuples and nested arrays) for non-byte,
        // indirect, or 1-byte single-field wrapper targets (`from_size == 1 && to_size == 1`, where
        // `.add(1)` cannot address another field inside `from`), keeping multi-byte structs like
        // `struct S { a: u8, b: u8 }` and `*mut StructWithByteArray -> *mut u8` on byte views/scale.
        if to_size > 1
            || table.is_indirect(to)
            || (from_size == 1 && to_size == 1 && self.pod_flat_layout(from).is_none())
        {
            if !table.crosses_transparent_union(from_pointee) {
                if let Some(projected) = self.cast_offset0_prefix(from, to, &value, depth) {
                    return Ok(Some(projected));
                }
            } else if table.is_indirect(from) {
                if let Some(projected) = self.cast_offset0_prefix(from, to, &jsast::id("$p"), depth)
                {
                    return Ok(Some(Self::wrap_uninit_cast(
                        value, from_size, to_size, projected,
                    )));
                }
            }
        }
        if let Some(array_cast) =
            self.cast_pod_struct_to_array_ptr(from, to, from_size, to_size, &value)
        {
            return Ok(Some(array_cast));
        }
        if let Some(pod_byte_cast) =
            self.cast_equal_size_pod_byte_struct_ptr(from, to, from_size, to_size, &value, false)
        {
            return Ok(Some(pod_byte_cast));
        }
        if let Some(structural_cast) =
            self.cast_equal_size_structural_struct_ptr(from, to, from_size, to_size, &value, depth)?
        {
            return Ok(Some(structural_cast));
        }
        if let Some(pod_byte_cast) =
            self.cast_equal_size_pod_byte_struct_ptr(from, to, from_size, to_size, &value, true)
        {
            return Ok(Some(pod_byte_cast));
        }
        // Equal-size POD pointer view when JS indirection shapes differ (e.g. `*const Identifier`
        // -> `*const NonZero<u64>` or `*const Pair` -> `*const u32`).
        if let Some(pod_view) = self.try_cast_equal_size_pod_view(&cast, &value) {
            return Ok(Some(pod_view));
        }
        if to_size == 1 && !table.is_indirect(to) {
            return Ok(Some(self.cast_aggregate_ptr_to_byte_ptr(&cast, value)));
        }
        if from_size == 1 && !table.is_indirect(from) {
            return Ok(Some(self.cast_byte_ptr_to_aggregate(
                &cast,
                ScaledSlotExpr::from_expr(value),
                materialization,
            )?));
        }
        self.try_cast_post_byte_aggregate_ptr(&cast, value)
    }

    pub(super) fn zero_offset_chain_expr(&mut self, chain: &[ReversePrefixStep]) -> Res<Expr> {
        if let [single] = chain {
            return match *single {
                ReversePrefixStep::Field(k) => self.field_key_expr(k),
                ReversePrefixStep::ArrayElem0 => Ok(Expr::Null),
            };
        }
        let mut items = Vec::with_capacity(chain.len());
        for &step in chain {
            items.push(match step {
                ReversePrefixStep::Field(k) => self.field_key_expr(k)?,
                ReversePrefixStep::ArrayElem0 => Expr::Null,
            });
        }
        Ok(self.hoist_ptr_const("$pk", jsast::array(items)))
    }

    fn cast_zero_offset_field_ptr(
        &mut self,
        cast: &AggregateCastPair,
        chain: &[ReversePrefixStep],
        value: Expr,
    ) -> Res<Expr> {
        let AggregateCastPair {
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            to_size,
        } = *cast;
        let rev_fields = self.nonzero_offset_fields(to, Some(from));
        let key_expr = self.zero_offset_chain_expr(chain)?;
        let build_zero_off_cast = |cx: &mut Self, val: Expr| {
            if from_size == 1 && !cx.table.is_indirect(from) && to_size > 1 {
                let fallback =
                    cx.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, jsast::id("$p"));
                shim_call(
                    ShimHelper::PodUnprojectOr,
                    vec![
                        val,
                        key_expr.clone(),
                        jsast::arrow(vec!["$p".to_owned()], fallback),
                    ],
                )
            } else {
                shim_call(
                    ShimHelper::Unproject,
                    vec![
                        val,
                        key_expr.clone(),
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                    ],
                )
            }
        };
        if !rev_fields.is_empty() {
            let inner = build_zero_off_cast(self, jsast::id("$p"));
            let fallback_fn =
                self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], inner));
            let pairs = self.field_offset_pairs_expr(&rev_fields)?;
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return Ok(shim_call(
                ShimHelper::UnprojectFieldOr,
                vec![value, pairs, fallback_fn],
            ));
        }
        Ok(build_zero_off_cast(self, value))
    }

    /// Whether `value` is the pointer input to a verified `LocalScalarByteCopy` cast (every
    /// `BorrowView`/`RawView` of that local scalar cell flows solely into verified
    /// `copy_nonoverlapping` sites lowered inline by `intrinsics.rs`), so this cast can emit
    /// droppable `undefined` instead of `__rt.scale_scalar`/`__rt.scale`.
    fn is_local_scalar_byte_copy_cast_input(&self, value: &Expr) -> bool {
        let candidate_cell: Option<CellId> = if let Some(slot) =
            parse_slot_literal(value).filter(|slot| matches!(slot.kind, SlotLiteralKind::Plain))
        {
            match (slot.buf, slot.off) {
                (Expr::Ident(cell_name), o) if is_zero_num(o) => self
                    .plan
                    .cell_names
                    .iter()
                    .find_map(|(&cell, name)| (name == cell_name).then_some(cell)),
                _ => None,
            }
        } else if let Expr::Ident(var_name) = value {
            let val_id = self
                .plan
                .names
                .iter()
                .find_map(|(&v, name)| (name == var_name).then_some(v));
            val_id.and_then(|start| {
                let mut cur = start;
                let mut seen = std::collections::BTreeSet::new();
                while seen.insert(cur) {
                    let op = self.def_of(cur)?;
                    match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => return Some(*cell),
                        _ => return None,
                    }
                }
                None
            })
        } else {
            None
        };
        let Some(cell) = candidate_cell else {
            return false;
        };
        crate::analysis::byte_views::find_local_scalar_byte_copies(self.func, self.interns)
            .iter()
            .any(|copy| copy.cell == cell)
    }

    fn cast_byte_ptr_to_aggregate(
        &mut self,
        cast: &AggregateCastPair,
        value: ScaledSlotExpr,
        materialization: super::cast::CastMaterialization,
    ) -> Res<Expr> {
        let AggregateCastPair {
            from_pointee,
            to_pointee,
            from,
            to,
            to_size,
            ..
        } = *cast;
        let table = self.table;
        if materialization == super::cast::CastMaterialization::AllowDeferred
            && self.opts.is_optimized()
            && table.peeled(from_pointee) == from
            && table.peeled(to_pointee) == to
            && !table.crosses_transparent_union(from_pointee)
            && scalar_int_le_spec(table, to).is_some()
            && matches!(
                value::kind(table, from),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        {
            if self.all_unscale_scalar_casts_are_intrinsic_access(from, to) {
                return Ok(jsast::undefined());
            }
            if self.all_deferred_unscale_scalar_casts(from, to) {
                return Ok(ptr::slot(value.into_expr(), jsast::num(0)));
            }
        }
        let fresh_non_zeroed_whole_store = materialization
            == super::cast::CastMaterialization::AllowDeferred
            && self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && !self.ptr_world_of_expr(value.as_expr()).needs_w2_guard()
            && self.all_unscale_casts_fresh_non_zeroed_whole_store(from, to);
        let unscaled = self.unscale_byte_ptr_to_inner(
            from_pointee,
            to_pointee,
            to,
            to_size,
            value.clone(),
            fresh_non_zeroed_whole_store,
        );
        if fresh_non_zeroed_whole_store
            || (self.opts.is_optimized() && self.is_definitely_number_expr(value.as_expr()))
        {
            return Ok(unscaled.into_expr());
        }
        // Pass `None` so `-O`-folded `(ptr as *const u8).sub(offset) as *mut Container`
        // (where the intermediate `*const Field` cast was folded away) still recovers the
        // enclosing container when `_extract_field_back` matches a live field-offset pointer.
        let rev_fields = self.nonzero_offset_fields(to, None);
        if !rev_fields.is_empty() {
            let fallback =
                self.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, jsast::id("$p"));
            let fallback_fn =
                self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
            let pairs = self.field_offset_pairs_expr(&rev_fields)?;
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return Ok(shim_call(
                ShimHelper::UnprojectFieldOr,
                vec![value.into_expr(), pairs, fallback_fn],
            ));
        }
        Ok(unscaled.into_expr())
    }

    /// Compact `[offset, key, field_size, tag?, field_ty_fp?]` field-layout metadata for tagged
    /// enums, structs, and tuples so `(p as *const Agg).byte_add(offset_of!(...)).cast::<Field>()`
    /// (e.g. `Option::as_slice` / `Option::as_mut_slice`) resolves to an aliasing field slot
    /// instead of failing with a byte-view width mismatch.
    fn aggregate_field_layout(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let peeled = table.peeled(ty);
        if self.pod_flat_layout(peeled).is_some() {
            return None;
        }
        let desc = table.get(peeled)?;
        if desc.candidate().is_special_repr() {
            return None;
        }
        let parent_size = size_of(table, peeled).unwrap_or(0);
        // Link-time `NullNiche`/`SentinelNiche` enums (e.g. `Option<i32>`, `Option<u8>`,
        // `Option<String>` under `release-speed`) store their single non-ZST payload directly in
        // `buf[elemIdx]` without a wrapper object; record `key = null` so `_resolve_fm` returns
        // `{ $b: buf, $o: elemIdx }` directly.
        if let Some((_, some_variant, _)) =
            table.enum_repr(peeled).and_then(EnumRepr::niche_variants)
        {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(variant) = variants.get(some_variant) {
                    let non_zst: Vec<_> = variant
                        .fields
                        .iter()
                        .filter(|f| !table.is_zst(f.ty))
                        .collect();
                    if let [field] = non_zst.as_slice() {
                        if let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) {
                            let mut row = vec![
                                jsast::num(field.offset as f64),
                                jsast::null(),
                                jsast::num(fsize as f64),
                            ];
                            if fsize == parent_size {
                                row.push(jsast::null());
                                row.push(jsast::num(type_fp(table, field.ty) as f64));
                            }
                            return Some(jsast::array(vec![jsast::array(row)]));
                        }
                    }
                }
            }
        }
        if !table.is_indirect(peeled) {
            return None;
        }
        let mut entries: Vec<Expr> = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(
                    EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
                )
            ) =>
            {
                for (vi, variant) in variants.iter().enumerate() {
                    let Some(tag_lit) = value::variant_tag(table, self.interns, peeled, vi as u32)
                    else {
                        continue;
                    };
                    for field in &variant.fields {
                        if table.is_zst(field.ty) {
                            continue;
                        }
                        let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                            continue;
                        };
                        let key_expr = self.field_key_expr(field.key).ok()?;
                        let mut row = vec![
                            jsast::num(field.offset as f64),
                            key_expr,
                            jsast::num(fsize as f64),
                            tag_lit.clone(),
                        ];
                        if fsize == parent_size {
                            row.push(jsast::num(type_fp(table, field.ty) as f64));
                        }
                        entries.push(jsast::array(row));
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key).ok()?,
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. }
                if desc.js.positional_fields().len() == elems.len() =>
            {
                for field in desc.js.positional_fields() {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key).ok()?,
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            _ => return None,
        }
        (!entries.is_empty() && entries.len() <= 32).then(|| jsast::array(entries))
    }

    /// Recursively descends through offset-0 non-ZST struct/tuple fields and arrays from `from`
    /// until reaching `to`, preserving `__rt.prefix` / `project_field` / `__rt.unwindow` aliasing.
    pub(super) fn cast_offset0_prefix(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to);
        let mut current = table.peeled(from);
        let mut pointer = value.clone();
        let mut steps = 0u32;
        for _ in depth..CAST_DEPTH {
            if let Some((element, length)) = self.flat_array_shape(current) {
                let elem = table.peeled(element);
                if table.is_zst(elem) {
                    return None;
                }
                pointer = self
                    .lower_unwindow_cx(WindowSlotExpr::from_expr(pointer), length)
                    .into_expr();
                current = elem;
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let cur_size = size_of(table, current)?;
            if let Some((sole_ty, sole_key)) = self.sole_field(current) {
                pointer = self.project_field(pointer, sole_key).ok()?;
                current = table.peeled(sole_ty);
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let desc = table.get(current)?;
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields.as_slice(),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. }
                    if desc.js.positional_fields().len() == elems.len() =>
                {
                    desc.js.positional_fields()
                }
                _ => return None,
            };
            let first = fields
                .iter()
                .find(|f| f.offset == 0 && !table.is_zst(f.ty))?;
            pointer = shim_call(
                ShimHelper::Prefix,
                vec![
                    pointer,
                    self.field_key_expr(first.key).ok()?,
                    jsast::num(cur_size as f64),
                ],
            );
            current = table.peeled(first.ty);
            steps += 1;
            if current == to {
                return Some(pointer);
            }
        }
        let _ = steps;
        None
    }

    /// Offset-0 strict-prefix field chain `[outer_size, key0, size0, ...]` for an indirect
    /// struct/tuple erased to `*const/mut ()`, so `thin` can recover a smaller offset-0 field
    /// (e.g. `Bytes::from_owner` casting `*mut Owned<T>` -> `*mut ()` -> `*mut AtomicUsize`)
    /// without altering the erased object's identity for full-struct recovery.
    pub(super) fn offset0_strict_prefix_chain(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let outer = table.peeled(ty);
        let outer_size = size_of(table, outer)?;
        let mut current = outer;
        let mut items = vec![jsast::num(outer_size as f64)];
        let mut prefix_types = Vec::new();
        for _ in 0..CAST_DEPTH {
            if self.pod_flat_layout(current).is_some() {
                break;
            }
            let desc = table.get(current)?;
            if desc.candidate().is_special_repr() {
                break;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields.as_slice(),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. }
                    if desc.js.positional_fields().len() == elems.len() =>
                {
                    desc.js.positional_fields()
                }
                _ => break,
            };
            let first = fields.iter().find(|f| {
                f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent)
            })?;
            let fty = table.peeled(first.ty);
            let fsize = size_of(table, fty)?;
            if fsize == 0 || fsize >= outer_size {
                break;
            }
            prefix_types.push(fty);
            items.push(self.field_key_expr(first.key).ok()?);
            items.push(jsast::num(fsize as f64));
            if !table.is_indirect(fty) {
                break;
            }
            current = fty;
        }
        if items.len() <= 1 {
            return None;
        }
        if let Some(targets) = self.erased_cast_targets() {
            let needed = prefix_types.iter().any(|&fty| {
                targets.contains(&fty)
                    || table.is_zst(fty)
                    || matches!(
                        value::kind(table, fty),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            } | TypeKind::Foreign(_)
                        )
                    )
            });
            if !needed {
                return None;
            }
        }
        Some(jsast::array(items))
    }

    /// The reshape of a heap block into a header plus an unsized tail (`ptr.rs::reshape_to_tail`).
    pub(super) fn reshape_to_tail(&mut self, from: TypeId, to: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let leaf_unsized_tail = |ty: TypeId| -> Option<TypeId> {
            let mut cur = table.peeled(ty);
            let mut found = None;
            for _ in 0..16 {
                if let Some(t) = table.unsized_tail(cur) {
                    found = Some(t.ty);
                    cur = table.peeled(t.ty);
                } else {
                    break;
                }
            }
            found
        };
        let Some(tail_ty) = leaf_unsized_tail(to) else {
            return Err(decline(OpClass::Cast, "reshape to a struct without a tail"));
        };
        let from_leaf = leaf_unsized_tail(from);
        let tail_kind = value::kind(table, tail_ty);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            if matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
                || from_leaf.is_some_and(|ft| {
                    matches!(value::kind(table, ft), Some(TypeKind::Dynamic { .. }))
                })
            {
                return Ok(value);
            }
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 vtable metadata of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        let element_size = match tail_kind {
            Some(TypeKind::Slice(element)) => match size_of(table, *element) {
                Some(size) => size,
                None => {
                    return Ok(self.zombie(format!(
                        "the elements of `{}` have no size here",
                        self.type_display(tail_ty),
                    )));
                }
            },
            Some(TypeKind::Str) => 1,
            _ => {
                return Ok(self.zombie(format!(
                    "a struct with a `{}` tail is not supported by mires; only a slice, \
                     `str`, or `dyn` tail is supported",
                    self.type_display(tail_ty),
                )));
            }
        };
        // Casting between two unsized-tail structs whose leaf tails both carry length metadata
        // (`RcInner<[u8]> -> RcInner<str>`, `RefCell<[isize]> -> RcInner<RefCell<[isize]>>`,
        // `Pair<bool, [u8]> -> Pair<bool, str>`) preserves `{ $p, $m: len }`.
        if let Some(ft) = from_leaf {
            if matches!(
                value::kind(table, ft),
                Some(TypeKind::Slice(_) | TypeKind::Str)
            ) {
                return Ok(value);
            }
        }
        if !matches!(
            value::kind(table, from),
            Some(TypeKind::Slice(_) | TypeKind::Str)
        ) {
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 length of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        // Fresh unwritten heap allocations (e.g. `Rc::allocate_for_slice`) and already-reshaped
        // `RcInner` blocks (`Rc::from_raw`) go through `__rt.retype_rc`. Source pointers cast only
        // for `PtrMetadata` (such as `ptr as *const RcInner<T>` inside `Rc::allocate_for_ptr_in`,
        // where `ptr` may be a string literal, stack slice, or already-written `Vec` buffer) keep
        // their metadata in `{ $p, $m }` without attempting an invalid reshape.
        let header_size = table.get(to).and_then(|d| d.layout.size()).unwrap_or(0);
        let header_factory = self.header_factory(to);
        Ok(build_reshape_to_tail_iife(
            value,
            header_factory,
            header_size,
            element_size,
        ))
    }

    /// The reprojection row of the cast matrix (`ptr.rs::reproject_to_field`).
    pub(super) fn reproject_to_field(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let mut chain = Vec::new();
        let mut current = from;
        for _ in depth..CAST_DEPTH {
            let (field_ty, key) = self.sole_field(current)?;
            chain.push(key);
            current = table.peeled(field_ty);
            if current != to {
                continue;
            }
            let mut pointer = value.clone();
            for key in chain {
                pointer = self.project_field(pointer, key).ok()?;
            }
            return Some(pointer);
        }
        None
    }

    /// Walks up to `CAST_DEPTH` offset-0 non-ZST, non-transparent fields starting from
    /// `aggregate` until reaching peeled `target` (`size_of(aggregate) > size_of(target) > 0`).
    /// Returns the field-key chain in innermost→outermost order (e.g. `["first", "inner"]`)
    /// so `__rt.unproject` / `__rt.pod_unproject_or` can step back out to the enclosing aggregate.
    pub(super) fn zero_offset_field_chain(
        &self,
        aggregate: TypeId,
        target: TypeId,
    ) -> Option<Vec<ReversePrefixStep>> {
        let table = self.table;
        if table.crosses_transparent_union(aggregate) {
            return None;
        }
        let mut cur = table.peeled(aggregate);
        let target_peeled = table.peeled(target);
        let agg_size = size_of(table, cur)?;
        let target_size = size_of(table, target_peeled)?;
        if target_size == 0 || agg_size <= target_size {
            return None;
        }
        let mut chain = Vec::new();
        let mut has_field = false;
        for _ in 0..CAST_DEPTH {
            if self.pod_flat_layout(cur).is_some() {
                return None;
            }
            if let Some((element, length)) = self.flat_array_shape(cur) {
                if !has_field || length == 0 || table.is_zst(element) {
                    return None;
                }
                chain.push(ReversePrefixStep::ArrayElem0);
                let next = table.peeled(element);
                if next == target_peeled {
                    chain.reverse();
                    return Some(chain);
                }
                if size_of(table, next)? < target_size {
                    return None;
                }
                cur = next;
                continue;
            }
            let desc = table.get(cur)?;
            if desc.candidate().is_special_repr() {
                return None;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields.as_slice(),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. }
                    if desc.js.positional_fields().len() == elems.len() =>
                {
                    desc.js.positional_fields()
                }
                _ => return None,
            };
            let first = fields.iter().find(|field| {
                field.offset == 0
                    && !table.is_zst(field.ty)
                    && !matches!(field.key, FieldKey::Transparent)
            })?;
            if matches!(first.key, FieldKey::Name(id) if self.interns.str(id) == Some("__proto__"))
            {
                return None;
            }
            has_field = true;
            chain.push(ReversePrefixStep::Field(first.key));
            let next = table.peeled(first.ty);
            if next == target_peeled {
                chain.reverse();
                return Some(chain);
            }
            if table.crosses_transparent_union(first.ty) {
                return None;
            }
            if size_of(table, next)? < target_size {
                return None;
            }
            cur = next;
        }
        None
    }

    /// The non-zero-sized zero-offset field of a larger `aggregate` whose peeled type is `target`.
    /// A same-size one-field newtype is not a prefix: its standalone allocation has no containing
    /// pointer for `unproject` to recover.
    pub(super) fn zero_offset_field(&self, aggregate: TypeId, target: TypeId) -> Option<FieldKey> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = table.peeled(target);
        if self.pod_flat_layout(aggregate).is_some() {
            return None;
        }
        let descriptor = table.get(aggregate)?;
        if descriptor.layout.size()? <= table.get(target)?.layout.size()? {
            return None;
        }
        match &descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields
                .iter()
                .find(|field| {
                    field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == target
                })
                .map(|field| field.key),
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. }
                if descriptor.js.positional_fields().len() == elems.len() =>
            {
                descriptor
                    .js
                    .positional_fields()
                    .iter()
                    .find(|field| {
                        field.offset == 0
                            && !table.is_zst(field.ty)
                            && table.peeled(field.ty) == target
                    })
                    .map(|field| field.key)
            }
            _ => None,
        }
    }

    /// All non-zero-sized fields of `aggregate` at non-zero byte offsets (`field.offset > 0`)
    /// matching `target` (when `Some`), returning `(key, offset, field_size)` triples for
    /// container-of / `Arc::from_raw` / `Rc::from_raw`. Carrying `field_size` prevents an
    /// intermediate `byte_sub` cast back to `Field` (whose scaled byte view has `$s = size_of(Field)`)
    /// from falsely matching a nested field inside `Field` with the same name and offset (e.g.
    /// `ArcInner<SparseChunk>::data` at offset 16 vs `SparseChunk::data` at offset 16).
    pub(super) fn nonzero_offset_fields(
        &self,
        aggregate: TypeId,
        target: Option<TypeId>,
    ) -> Vec<(FieldKey, u64, u64)> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = target.map(|t| table.peeled(t));
        if self.pod_flat_layout(aggregate).is_some() {
            return Vec::new();
        }
        let Some(descriptor) = table.get(aggregate) else {
            return Vec::new();
        };
        if let Some(target_ty) = target {
            if descriptor
                .layout
                .size()
                .zip(table.get(target_ty).and_then(|d| d.layout.size()))
                .is_none_or(|(agg_sz, tgt_sz)| agg_sz <= tgt_sz)
            {
                return Vec::new();
            }
        }
        let fields: &[mires_object::jir::types::FieldDescriptor] = match &descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.as_slice(),
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. }
                if descriptor.js.positional_fields().len() == elems.len() =>
            {
                descriptor.js.positional_fields()
            }
            _ => return Vec::new(),
        };
        fields
            .iter()
            .filter(|field| {
                field.offset > 0
                    && !table.is_zst(field.ty)
                    && !matches!(field.key, FieldKey::Transparent)
                    && target.is_none_or(|tgt| table.peeled(field.ty) == tgt)
            })
            .map(|field| {
                (
                    field.key,
                    field.offset,
                    size_of(table, field.ty).unwrap_or(0),
                )
            })
            .collect()
    }

    pub(super) fn field_offset_pairs_expr(&self, pairs: &[(FieldKey, u64, u64)]) -> Res<Expr> {
        let mut items = Vec::with_capacity(pairs.len() * 3);
        for &(key, offset, field_size) in pairs {
            items.push(self.field_key_expr(key)?);
            items.push(jsast::num(offset as f64));
            items.push(jsast::num(field_size as f64));
        }
        Ok(jsast::array(items))
    }

    pub(super) fn project_field(&self, pointer: Expr, key: FieldKey) -> Res<Expr> {
        match self.field_key(key, OpClass::Cast)? {
            super::super::ResolvedFieldKey::Name(name) => {
                Ok(ptr::slot(ptr::slot_element(pointer), jsast::string(name)))
            }
            super::super::ResolvedFieldKey::Index(index) => Ok(ptr::slot(
                ptr::slot_element(pointer),
                jsast::num(index as f64),
            )),
            super::super::ResolvedFieldKey::Transparent => Ok(pointer),
        }
    }

    pub(super) fn field_key_expr(&self, key: FieldKey) -> Res<Expr> {
        match self.field_key(key, OpClass::Cast)? {
            super::super::ResolvedFieldKey::Name(name) => Ok(jsast::string(name)),
            super::super::ResolvedFieldKey::Index(index) => Ok(jsast::num(index as f64)),
            super::super::ResolvedFieldKey::Transparent => Ok(jsast::undefined()),
        }
    }

    /// Like [`Self::sole_field`], also returning the total field count (arity) of the wrapper
    /// aggregate so indexed containers (tuples, 1-element arrays, closures) preserve their exact
    /// length and slot position when rebuilt.
    pub fn sole_field_with_arity(&self, ty: TypeId) -> Option<(TypeId, FieldKey, usize)> {
        let table = self.table;
        let peeled = table.peeled(ty);
        if self.pod_flat_layout(peeled).is_some() {
            return None;
        }
        let descriptor = table.get(peeled)?;
        let (fields, arity): (&[mires_object::jir::types::FieldDescriptor], usize) =
            match &descriptor.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => (fields.as_slice(), fields.len()),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                    let fields = descriptor.js.positional_fields();
                    if fields.len() != elems.len() {
                        return None;
                    }
                    (fields, elems.len())
                }
                TypeKind::Array { element, length: 1 }
                    if !table.is_zst(*element) && !table.is_indirect(table.peeled(*element)) =>
                {
                    return Some((*element, FieldKey::Index(0), 1));
                }
                _ => return None,
            };
        let mut live = fields.iter().filter(|field| !table.is_zst(field.ty));
        let field = live.next()?;
        if live.next().is_some() {
            return None;
        }
        Some((field.ty, field.key, arity))
    }

    /// The one non-zero-sized field of an aggregate with exactly one, with its key
    /// (`intrinsics.rs::sole_field`).
    pub fn sole_field(&self, ty: TypeId) -> Option<(TypeId, FieldKey)> {
        self.sole_field_with_arity(ty).map(|(ty, key, _)| (ty, key))
    }
}

/// Whether `enum_ty` is a `NullNiche` / `SentinelNiche` enum whose `some_variant` holds a single
/// non-ZST payload field whose peeled type equals `payload_ty` at offset 0.
fn is_niche_payload_pair(table: &TypeTable, enum_ty: TypeId, payload_ty: TypeId) -> bool {
    let peeled_enum = table.peeled(enum_ty);
    let Some(repr) = table.enum_repr(peeled_enum) else {
        return false;
    };
    let Some((_, some_variant, some_field)) = repr.niche_variants() else {
        return false;
    };
    let Some(variant) = table.variants(peeled_enum).get(some_variant.as_usize()) else {
        return false;
    };
    let Some(field) = variant.fields.get(some_field) else {
        return false;
    };
    field.offset == 0 && table.peeled(field.ty) == table.peeled(payload_ty)
}

/// Type-erased trailing-payload generic struct pair (`S<()>` <-> `S<T>`, such as
/// `anyhow::error::ErrorImpl<()>` <-> `anyhow::error::ErrorImpl<E>`): both indirect structs share
/// the same short name, field count >= 2, identical prefix `(key, offset, peeled ty)`, and the
/// same trailing field key where one side is a ZST placeholder and the other holds the concrete
/// payload. In JS's property-keyed object model both views alias the same object directly.
fn is_erased_tail_struct_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if from == to
        || !table.is_indirect(from)
        || !table.is_indirect(to)
        || pod_flat.is_some_and(|p| p.contains(table, from) || p.contains(table, to))
    {
        return false;
    }
    let (Some(fd), Some(td)) = (table.get(from), table.get(to)) else {
        return false;
    };
    if fd.candidate().is_special_repr() || td.candidate().is_special_repr() {
        return false;
    }
    let (
        TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    name: from_name,
                    fields: from_fields,
                    ..
                },
            ..
        },
        TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    name: to_name,
                    fields: to_fields,
                    ..
                },
            ..
        },
    ) = (&fd.kind, &td.kind)
    else {
        return false;
    };
    if from_fields.len() != to_fields.len()
        || from_fields.len() < 2
        || interns.str(*from_name) != interns.str(*to_name)
    {
        return false;
    }
    let (Some((from_last, from_prefix)), Some((to_last, to_prefix))) = (
        from_fields.as_slice().split_last(),
        to_fields.as_slice().split_last(),
    ) else {
        return false;
    };
    if from_last.key != to_last.key || table.is_zst(from_last.ty) == table.is_zst(to_last.ty) {
        return false;
    }
    from_prefix.iter().zip(to_prefix.iter()).all(|(a, b)| {
        a.key == b.key && a.offset == b.offset && table.peeled(a.ty) == table.peeled(b.ty)
    })
}

/// Walks a chain of 1-field `#[repr(Rust/C)]` structs (e.g. `UnsafeCell<usize>`,
/// `AtomicUsize`, `AtomicPtr<T>`, `Cell<usize>`) from `from` down to `to` where every step
/// has a single non-ZST named field at offset 0 of matching byte size.
pub(super) fn single_field_struct_chain_for(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> Option<Vec<String>> {
    let to = table.peeled(to);
    let target_size = size_of(table, to)?;
    if target_size == 0 {
        return None;
    }
    let mut current = table.peeled(from);
    if current == to {
        return None;
    }
    let mut keys = Vec::new();
    for _ in 0..8 {
        let desc = table.get(current)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || !table.is_indirect(current)
            || desc.candidate().is_special_repr()
            || desc.layout.size() != Some(target_size)
        {
            return None;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut live = fields.iter().filter(|f| !table.is_zst(f.ty));
        let field = live.next()?;
        if live.next().is_some() || field.offset != 0 || table.crosses_transparent_union(field.ty) {
            return None;
        }
        let FieldKey::Name(name_id) = field.key else {
            return None;
        };
        let key = interns.str(name_id)?;
        if key == "__proto__" {
            return None;
        }
        keys.push(key.to_owned());
        current = table.peeled(field.ty);
        if current == to {
            return Some(keys);
        }
    }
    None
}

struct PlainOrFieldSlot<'a> {
    buf: &'a Expr,
    off: &'a Expr,
    owned_field: bool,
    byte_off: Option<f64>,
    prefix_stride: Option<f64>,
}

impl PlainOrFieldSlot<'_> {
    fn rebuild(&self, buf: Expr, off: Expr) -> Expr {
        let mut entries = vec![(BUF, buf), (OFF, off)];
        if self.owned_field {
            entries.push((ptr::FIELD_OWNED, jsast::num(1.0)));
        }
        if let Some(bo) = self.byte_off {
            entries.push((PtrProp::ByteOff.as_str(), jsast::num(bo)));
        }
        if let Some(ps) = self.prefix_stride {
            entries.push((PtrProp::PrefixStride.as_str(), jsast::num(ps)));
        }
        jsast::object_of(entries)
    }
}

/// Parses a plain or owned-field slot literal `{ $b, $o[, $f: 1][, $bo: num][, $ps: num] }`,
/// rejecting scaled/windowed/provenance/extended slots so field-projection fast paths never
/// bypass view/scale/window semantics.
fn parse_plain_or_owned_field_slot(expr: &Expr) -> Option<PlainOrFieldSlot<'_>> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    let mut buf = None;
    let mut off = None;
    let mut owned_field = false;
    let mut byte_off = None;
    let mut prefix_stride = None;
    for (k, v) in entries {
        match k.as_str() {
            k if k == BUF && buf.is_none() => buf = Some(v),
            k if k == OFF && off.is_none() => off = Some(v),
            k if k == ptr::FIELD_OWNED && !owned_field => {
                if !is_one_num(v) {
                    return None;
                }
                owned_field = true;
            }
            k if k == PtrProp::ByteOff.as_str() && byte_off.is_none() => {
                let Expr::Num(n) = v else {
                    return None;
                };
                if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 {
                    return None;
                }
                byte_off = Some(*n);
            }
            k if k == PtrProp::PrefixStride.as_str() && prefix_stride.is_none() => {
                let Expr::Num(n) = v else {
                    return None;
                };
                if !n.is_finite() || *n <= 0.0 || n.fract() != 0.0 {
                    return None;
                }
                prefix_stride = Some(*n);
            }
            _ => return None,
        }
    }
    Some(PlainOrFieldSlot {
        buf: buf?,
        off: off?,
        owned_field,
        byte_off,
        prefix_stride,
    })
}

pub(super) fn fold_single_field_pod_elem_view_with(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    from: TypeId,
    to: TypeId,
    value: &Expr,
    dag: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Expr> {
    fold_single_field_pod_view_with(table, interns, from, to, value, alloc_temp, |slot| {
        shim_call(
            ShimHelper::PodElemView,
            vec![slot, jsast::num(1.0), dag.clone()],
        )
    })
}

fn fold_single_field_pod_view_with(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    from: TypeId,
    to: TypeId,
    value: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
    make_fallback: impl FnOnce(Expr) -> Expr,
) -> Option<Expr> {
    let keys = single_field_struct_chain_for(table, interns, from, to)?;
    let is_obj_expr = |e: &Expr| {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
        )
    };
    let build_chain_cond_and_result = |alloc_t: &mut dyn FnMut() -> String,
                                       mut cond: Expr,
                                       first_read: Expr,
                                       initial_pr: Expr|
     -> (Expr, Expr) {
        let t0_name = alloc_t();
        let t0 = jsast::id(t0_name.clone());
        let step0 = jsast::seq(vec![
            jsast::assign(jsast::AssignTarget::ident(t0_name), first_read),
            is_obj_expr(&t0),
        ]);
        cond = jsast::binary(BinOp::And, cond, step0);
        let mut cur = t0;
        let mut prev_pr = initial_pr;
        for key in &keys[..keys.len() - 1] {
            prev_pr = jsast::object_of(vec![
                (BUF, cur.clone()),
                (OFF, jsast::string(key.as_str())),
                (PtrProp::Provenance.as_str(), prev_pr),
            ]);
            let next_name = alloc_t();
            let next_id = jsast::id(next_name.clone());
            let read = prop_access(cur, key);
            let step = jsast::seq(vec![
                jsast::assign(jsast::AssignTarget::ident(next_name), read),
                is_obj_expr(&next_id),
            ]);
            cond = jsast::binary(BinOp::And, cond, step);
            cur = next_id;
        }
        let last_key = keys.last().expect("non-empty chain");
        let result = jsast::object_of(vec![
            (BUF, cur),
            (OFF, jsast::string(last_key.as_str())),
            (PtrProp::Provenance.as_str(), prev_pr),
        ]);
        (cond, result)
    };

    // Shape A: syntactic field slot `{ $b: base, $o: "field"[, $f: 1][, $bo: N][, $ps: M] }`.
    let (mut prefix, tail) = peel_seq(value.clone());
    if let Some(slot) = parse_plain_or_owned_field_slot(&tail) {
        if let Expr::Str(field) = slot.off {
            if !is_non_object_literal(slot.buf) {
                let base = slot.buf.clone();
                let field = field.clone();
                let base_ref = if matches!(&base, Expr::Ident(_)) {
                    base
                } else {
                    let tb_name = alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::ident(tb_name.clone()),
                        base,
                    ));
                    jsast::id(tb_name)
                };
                let rebuilt = slot.rebuild(base_ref.clone(), jsast::string(field.as_str()));
                let first_read = prop_access(base_ref.clone(), &field);
                let (cond, fast) = build_chain_cond_and_result(
                    alloc_temp,
                    is_obj_expr(&base_ref),
                    first_read,
                    rebuilt.clone(),
                );
                let fallback = make_fallback(rebuilt);
                return Some(sequenced_vec(prefix, jsast::cond(cond, fast, fallback)));
            }
        }
    }

    // Shape C: local/parameter pointer `p` — check `typeof p.$o === "string"` (skipping
    // numeric-offset array/view paths cleanly without touching any private WeakMap tables).
    if prefix.is_empty() && matches!(&tail, Expr::Ident(_)) {
        let p = tail;
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        is_obj_expr(&p),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(p.clone(), ptr::SCALE),
                            jsast::undefined(),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::WINDOW),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                    jsast::string("string"),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) =
            build_chain_cond_and_result(alloc_temp, base_guard, first_read, p.clone());
        let fallback = make_fallback(p);
        return Some(jsast::cond(cond, fast, fallback));
    }

    None
}

/// Whether `from` and `to` are two distinct equal-size indirect structs/tuples whose JS object or
/// tuple field shapes differ (e.g. `Repr(*const (), [u8; 3], LastByte)` vs
/// `HeapBuffer { ptr, len }`), so an identity pointer cast would read/write wrong keys.
pub(crate) fn has_distinct_indirect_field_shape(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    has_distinct_indirect_field_shape_at(table, interns, pod_flat, from, to, 0, &mut visited)
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum ShapeKey {
    Name(String),
    Index(u32),
}

enum StructuralContainer {
    Struct { zst_keys: Vec<String> },
    Positional { arity: usize },
}

struct StructuralField {
    offset: u64,
    size: u64,
    ty: TypeId,
    key: ShapeKey,
}

struct StructuralAgg {
    container: StructuralContainer,
    live: Vec<StructuralField>,
}

fn collect_structural_agg(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ty: TypeId,
) -> Option<StructuralAgg> {
    let peeled = table.peeled(ty);
    if !table.is_indirect(peeled) || pod_flat.is_some_and(|pf| pf.contains(table, peeled)) {
        return None;
    }
    let desc = table.get(peeled)?;
    if desc.candidate().is_special_repr() {
        return None;
    }
    let (container, fields) = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut zst_keys = Vec::new();
            for f in fields {
                if table.is_zst(f.ty) {
                    zst_keys.push(value::key_name(interns, f.key)?);
                }
            }
            (StructuralContainer::Struct { zst_keys }, fields.as_slice())
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. } => {
            let fields = desc.js.positional_fields();
            if elems.is_empty() || fields.len() != elems.len() {
                return None;
            }
            (
                StructuralContainer::Positional { arity: elems.len() },
                fields,
            )
        }
        _ => return None,
    };
    let mut live = Vec::new();
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        let key = match f.key {
            FieldKey::Name(id) => ShapeKey::Name(interns.str(id)?.to_owned()),
            FieldKey::Index(idx) => {
                if let StructuralContainer::Positional { arity } = container {
                    if (idx as usize) >= arity {
                        return None;
                    }
                }
                ShapeKey::Index(idx)
            }
            FieldKey::Transparent => return None,
        };
        let size = size_of(table, f.ty).filter(|&s| s > 0)?;
        live.push(StructuralField {
            offset: f.offset,
            size,
            ty: table.peeled(f.ty),
            key,
        });
    }
    if live.is_empty() {
        return None;
    }
    live.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.key.cmp(&b.key)));
    for pair in live.windows(2) {
        if pair[0].offset.checked_add(pair[0].size)? > pair[1].offset {
            return None;
        }
    }
    Some(StructuralAgg { container, live })
}

fn match_structural_agg_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> Option<(StructuralAgg, StructuralAgg)> {
    let from_agg = collect_structural_agg(table, interns, pod_flat, from)?;
    let to_agg = collect_structural_agg(table, interns, pod_flat, to)?;
    if from_agg.live.len() != to_agg.live.len() {
        return None;
    }
    for (ff, tf) in from_agg.live.iter().zip(to_agg.live.iter()) {
        if ff.offset != tf.offset || ff.size != tf.size {
            return None;
        }
    }
    Some((from_agg, to_agg))
}

struct FieldShape {
    offset: u64,
    key: ShapeKey,
    ty: TypeId,
    size: u64,
}

struct VariantShape {
    tag: String,
    live: Vec<FieldShape>,
}

enum IndirectShape {
    Fields {
        /// `Some(arity)` for positional JS arrays (`Tuple` / `Closure` / `CoroutineClosure`),
        /// `None` for named JS objects (`Struct`).
        positional_arity: Option<usize>,
        live: Vec<FieldShape>,
    },
    Array {
        elem: TypeId,
        elem_size: u64,
        length: u64,
    },
    Enum {
        repr: EnumRepr,
        variants: Vec<VariantShape>,
    },
    /// Positional aggregate whose `js.fields` does not match its declared element/upvar count:
    /// fail closed so equal-size pointer casts never take the identity shortcut.
    MalformedPositional,
}

fn collect_live_field_shapes(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    fields: &[mires_object::jir::types::FieldDescriptor],
) -> Option<Vec<FieldShape>> {
    let mut live = Vec::new();
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        let key = match f.key {
            FieldKey::Name(id) => ShapeKey::Name(interns.str(id)?.to_owned()),
            FieldKey::Index(idx) => ShapeKey::Index(idx),
            FieldKey::Transparent => return None,
        };
        let size = size_of(table, f.ty)?;
        live.push(FieldShape {
            offset: f.offset,
            key,
            ty: table.peeled(f.ty),
            size,
        });
    }
    live.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.key.cmp(&b.key)));
    Some(live)
}

fn collect_indirect_shape(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    desc: &mires_object::jir::types::TypeDescriptor,
) -> Option<IndirectShape> {
    if let Some((element, length)) =
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, desc.id)
    {
        let elem = table.peeled(element);
        let elem_size = size_of(table, elem)?;
        return Some(IndirectShape::Array {
            elem,
            elem_size,
            length,
        });
    }
    let (positional_arity, fields) = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => (None, fields.as_slice()),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            let repr = table.enum_repr(desc.id)?;
            if !matches!(
                repr,
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            ) {
                return None;
            }
            let mut vshapes = Vec::with_capacity(variants.len());
            for (vi, variant) in variants.iter().enumerate() {
                let tag_expr = value::variant_tag(table, interns, desc.id, vi as u32)?;
                let live = collect_live_field_shapes(table, interns, variant.fields.as_slice())?;
                vshapes.push(VariantShape {
                    tag: jsast::expr_to_string(&tag_expr),
                    live,
                });
            }
            return Some(IndirectShape::Enum {
                repr,
                variants: vshapes,
            });
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. } => {
            let positional = desc.js.positional_fields();
            if positional.len() != elems.len() {
                return Some(IndirectShape::MalformedPositional);
            }
            (Some(elems.len()), positional)
        }
        TypeKind::Array { element, length } => {
            let elem = table.peeled(*element);
            let elem_size = size_of(table, elem)?;
            return Some(IndirectShape::Array {
                elem,
                elem_size,
                length: *length,
            });
        }
        _ => return None,
    };
    let live = collect_live_field_shapes(table, interns, fields)?;
    Some(IndirectShape::Fields {
        positional_arity,
        live,
    })
}

pub(super) fn has_distinct_indirect_field_shape_at(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
    depth: usize,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> bool {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if from == to {
        return false;
    }
    if depth > 32 {
        return true;
    }
    if !table.is_indirect(from) || !table.is_indirect(to) {
        return table.is_indirect(from) != table.is_indirect(to);
    }
    if !visited.insert((from, to)) {
        return false;
    }
    let (Some(fd), Some(td)) = (table.get(from), table.get(to)) else {
        return true;
    };
    if (fd.candidate().is_special_repr() || td.candidate().is_special_repr())
        && fd.candidate() != td.candidate()
    {
        return true;
    }
    let (Some(f_shape), Some(t_shape)) = (
        collect_indirect_shape(table, interns, pod_flat, fd),
        collect_indirect_shape(table, interns, pod_flat, td),
    ) else {
        return true;
    };
    let mut field_types_differ = |a: TypeId, b: TypeId| {
        let a_ind = table.is_indirect(a);
        if a_ind != table.is_indirect(b) {
            return true;
        }
        if !a_ind {
            direct_reprs_differ_at(table, interns, pod_flat, a, b, depth + 1, visited)
        } else {
            has_distinct_indirect_field_shape_at(table, interns, pod_flat, a, b, depth + 1, visited)
        }
    };
    let mut live_fields_differ = |a_live: &[FieldShape], b_live: &[FieldShape]| {
        if a_live.len() != b_live.len() {
            return true;
        }
        for (a, b) in a_live.iter().zip(b_live.iter()) {
            if a.offset != b.offset
                || a.key != b.key
                || a.size != b.size
                || field_types_differ(a.ty, b.ty)
            {
                return true;
            }
        }
        false
    };
    match (f_shape, t_shape) {
        (IndirectShape::MalformedPositional, _) | (_, IndirectShape::MalformedPositional) => true,
        (
            IndirectShape::Array {
                elem: e1,
                elem_size: s1,
                length: l1,
            },
            IndirectShape::Array {
                elem: e2,
                elem_size: s2,
                length: l2,
            },
        ) => l1 != l2 || s1 != s2 || field_types_differ(e1, e2),
        (
            IndirectShape::Enum {
                repr: r1,
                variants: v1,
            },
            IndirectShape::Enum {
                repr: r2,
                variants: v2,
            },
        ) => {
            if r1 != r2 || v1.len() != v2.len() {
                return true;
            }
            for (a, b) in v1.iter().zip(v2.iter()) {
                if a.tag != b.tag || live_fields_differ(&a.live, &b.live) {
                    return true;
                }
            }
            false
        }
        (IndirectShape::Enum { .. }, _) | (_, IndirectShape::Enum { .. }) => true,
        (
            IndirectShape::Fields {
                positional_arity: Some(arity),
                live,
            },
            IndirectShape::Array {
                elem,
                elem_size,
                length,
            },
        )
        | (
            IndirectShape::Array {
                elem,
                elem_size,
                length,
            },
            IndirectShape::Fields {
                positional_arity: Some(arity),
                live,
            },
        ) => {
            if elem_size == 0 || arity as u64 != length || live.len() as u64 != length {
                return true;
            }
            for (i, f) in live.iter().enumerate() {
                if Some(f.offset) != (i as u64).checked_mul(elem_size)
                    || f.key != ShapeKey::Index(i as u32)
                    || f.size != elem_size
                    || field_types_differ(f.ty, elem)
                {
                    return true;
                }
            }
            false
        }
        (
            IndirectShape::Fields {
                positional_arity: None,
                ..
            },
            IndirectShape::Array { .. },
        )
        | (
            IndirectShape::Array { .. },
            IndirectShape::Fields {
                positional_arity: None,
                ..
            },
        ) => true,
        (
            IndirectShape::Fields {
                positional_arity: f_pos,
                live: f_live,
            },
            IndirectShape::Fields {
                positional_arity: t_pos,
                live: t_live,
            },
        ) => f_pos.is_some() != t_pos.is_some() || live_fields_differ(&f_live, &t_live),
    }
}

/// Whether `from` and `to` are two distinct homogeneous-element aggregates over the same leaf type
/// whose JS field shapes differ even though their Rust byte sizes match.
pub(super) fn is_distinct_homogeneous_elems_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    if from == to || pod_flat.is_some_and(|pf| pf.contains(table, from) || pf.contains(table, to)) {
        return false;
    }
    if super::super::pod_codec::classify_common_pod_elem_dags(table, interns, from, to).is_some() {
        return true;
    }
    let Some((leaf_ty, _, _)) = super::super::pod_codec::classify_pod_elem_dag_auto_with_pod_flat(
        table, interns, from, pod_flat,
    ) else {
        return false;
    };
    super::super::pod_codec::classify_pod_elem_dag_with_pod_flat(
        table, interns, to, leaf_ty, true, pod_flat,
    )
    .is_some()
}

/// Whether `from` and `to` are two distinct homogeneous-byte aggregates (e.g.
/// `GenericArray<u8, U64>` vs `GenericArray<GenericArray<u8, U64>, U1>`) whose JS field shapes
/// differ even though their Rust byte sizes match.
pub(super) fn is_distinct_homogeneous_bytes_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    from != to
        && !pod_flat.is_some_and(|pf| pf.contains(table, from) || pf.contains(table, to))
        && matches!(
            super::super::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, from, pod_flat
            ),
            Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
        && matches!(
            super::super::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, to, pod_flat
            ),
            Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
}

/// Whether `from` and `to` are both `#[repr(C)]` structs where every non-ZST field of `to`
/// matches a field of `from` at the exact same byte offset, identical JS property key, and
/// compatible value representation (C-style flattened struct-prefix inheritance).
fn is_repr_c_layout_prefix_struct(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
    depth: usize,
) -> bool {
    use mires_object::jir::types::NominalAbi;

    if depth > 2 {
        return false;
    }
    let (Some(from_desc), Some(to_desc)) = (table.get(from), table.get(to)) else {
        return false;
    };
    if from_desc.abi() != NominalAbi::C || to_desc.abi() != NominalAbi::C {
        return false;
    }
    let (
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: from_f, .. },
            ..
        },
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: to_f, .. },
            ..
        },
    ) = (&from_desc.kind, &to_desc.kind)
    else {
        return false;
    };
    let mut matched = 0usize;
    for tf in to_f {
        if table.is_zst(tf.ty) {
            continue;
        }
        let tf_peeled = table.peeled(tf.ty);
        let found = from_f.iter().any(|ff| {
            if table.is_zst(ff.ty) || ff.offset != tf.offset || ff.key != tf.key {
                return false;
            }
            let ff_peeled = table.peeled(ff.ty);
            if ff_peeled == tf_peeled {
                return true;
            }
            match (
                table.get(ff_peeled).map(|d| &d.kind),
                table.get(tf_peeled).map(|d| &d.kind),
            ) {
                (
                    Some(TypeKind::RawPointer { pointee: p1, .. }),
                    Some(TypeKind::RawPointer { pointee: p2, .. }),
                ) => {
                    let mut visited = BTreeSet::new();
                    !pointee_reprs_differ(table, interns, pod_flat, *p1, *p2, 0, &mut visited)
                        || is_repr_c_layout_prefix_struct(
                            table,
                            interns,
                            pod_flat,
                            table.peeled(*p1),
                            table.peeled(*p2),
                            depth + 1,
                        )
                }
                (
                    Some(TypeKind::Integer {
                        signed: s1,
                        width: w1,
                    }),
                    Some(TypeKind::Integer {
                        signed: s2,
                        width: w2,
                    }),
                ) => s1 == s2 && w1 == w2,
                _ => false,
            }
        });
        if !found {
            return false;
        }
        matched += 1;
    }
    matched > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::item::JsName;
    use crate::jir::summary::ItemSummary;
    use crate::lower::js::ptr::cast::CastMaterialization;
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::jir::Interns;

    fn mk_test_type_desc(
        id: TypeId,
        kind: TypeKind,
        size: u64,
        is_indirect: bool,
        pf: Option<PointerForm>,
    ) -> TypeDescriptor {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect && size > 0,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = pf {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    }

    mod one_byte_wrapper_fixture {
        use super::*;

        pub const T_U8: TypeId = TypeId(0);
        pub const T_USIZE: TypeId = TypeId(1);
        pub const T_UC_USIZE: TypeId = TypeId(2);
        pub const T_ATOMIC_USIZE: TypeId = TypeId(3);
        pub const T_UC_U8: TypeId = TypeId(4);
        pub const T_ARR1_UC_U8: TypeId = TypeId(5);
        pub const T_WRAP_ARR1: TypeId = TypeId(6);
        pub const T_PAIR_U8: TypeId = TypeId(7);
        pub const T_PTR_UC_U8: TypeId = TypeId(8);
        pub const T_PTR_U8: TypeId = TypeId(9);
        pub const T_PTR_PAIR_U8: TypeId = TypeId(10);
        pub const T_ALIGN1_U8: TypeId = TypeId(20);
        pub const T_ATOMIC_U8: TypeId = TypeId(21);
        pub const T_PTR_ALIGN1_U8: TypeId = TypeId(22);
        pub const T_PTR_ATOMIC_U8: TypeId = TypeId(23);
        pub const T_BOOL: TypeId = TypeId(24);
        pub const T_CAS_RET: TypeId = TypeId(25);
        pub const T_I8: TypeId = TypeId(26);
        pub const T_ALIGN1_I8: TypeId = TypeId(27);
        pub const T_PTR_ALIGN1_I8: TypeId = TypeId(28);
        pub const T_PTR_I8: TypeId = TypeId(29);

        pub fn build_interns() -> (
            Interns,
            mires_object::jir::interns::StrId,
            mires_object::jir::interns::StrId,
            mires_object::jir::interns::StrId,
        ) {
            let mut interns = Interns::default();
            let s_uc = interns.intern_str("UnsafeCell");
            let s_atomic = interns.intern_str("AtomicUsize");
            let s_wrap = interns.intern_str("WrapArr1");
            let s_pair = interns.intern_str("PairU8");
            let s_value = interns.intern_str("value");
            let s_v = interns.intern_str("v");
            let s_inner = interns.intern_str("inner");
            let s_a = interns.intern_str("a");
            let s_b = interns.intern_str("b");
            let s_load = interns.intern_str("atomic_load_acquire");
            let s_align1 = interns.intern_str("Align1");
            let s_f0 = interns.intern_str("_0");
            let s_atomic_u8 = interns.intern_str("AtomicU8");
            let s_cxchg = interns.intern_str("atomic_cxchgweak_acqrel_acquire");
            let s_atomic_call = interns.intern_str("atomic_compare_exchange_weak");

            let mk_struct =
                |id: TypeId, hash: u64, name, fields: Vec<FieldDescriptor>, size: u64| {
                    mk_test_type_desc(
                        id,
                        TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 8,
                                local_hash: hash,
                            },
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: mires_object::jir::types::AdtKind::Struct {
                                name,
                                fields: mires_object::index_vec::IndexVec::from(fields),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        size,
                        true,
                        None,
                    )
                };
            let mk_ptr = |id: TypeId, pointee: TypeId| {
                mk_test_type_desc(
                    id,
                    TypeKind::RawPointer {
                        pointee,
                        mutable: true,
                    },
                    4,
                    false,
                    Some(PointerForm::Slot),
                )
            };

            interns.intern_type(mk_test_type_desc(
                T_U8,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                false,
                None,
            ));
            interns.intern_type(mk_test_type_desc(
                T_USIZE,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
                None,
            ));
            interns.intern_type(mk_struct(
                T_UC_USIZE,
                1,
                s_uc,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: T_USIZE,
                    offset: 0,
                }],
                4,
            ));
            interns.intern_type(mk_struct(
                T_ATOMIC_USIZE,
                2,
                s_atomic,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_v),
                    ty: T_UC_USIZE,
                    offset: 0,
                }],
                4,
            ));
            interns.intern_type(mk_struct(
                T_UC_U8,
                3,
                s_uc,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: T_U8,
                    offset: 0,
                }],
                1,
            ));
            interns.intern_type(mk_test_type_desc(
                T_ARR1_UC_U8,
                TypeKind::Array {
                    element: T_UC_U8,
                    length: 1,
                },
                1,
                true,
                None,
            ));
            interns.intern_type(mk_struct(
                T_WRAP_ARR1,
                4,
                s_wrap,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: T_ARR1_UC_U8,
                    offset: 0,
                }],
                1,
            ));
            interns.intern_type(mk_struct(
                T_PAIR_U8,
                5,
                s_pair,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: T_U8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: T_U8,
                        offset: 1,
                    },
                ],
                2,
            ));
            interns.intern_type(mk_ptr(T_PTR_UC_U8, T_UC_U8));
            interns.intern_type(mk_ptr(T_PTR_U8, T_U8));
            interns.intern_type(mk_ptr(T_PTR_PAIR_U8, T_PAIR_U8));
            interns.intern_type(mk_struct(
                T_ALIGN1_U8,
                20,
                s_align1,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: T_U8,
                    offset: 0,
                }],
                1,
            ));
            interns.intern_type(mk_struct(
                T_ATOMIC_U8,
                21,
                s_atomic_u8,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_v),
                    ty: T_ALIGN1_U8,
                    offset: 0,
                }],
                1,
            ));
            interns.intern_type(mk_ptr(T_PTR_ALIGN1_U8, T_ALIGN1_U8));
            interns.intern_type(mk_ptr(T_PTR_ATOMIC_U8, T_ATOMIC_U8));
            interns.intern_type(mk_test_type_desc(T_BOOL, TypeKind::Bool, 1, false, None));
            interns.intern_type(mk_test_type_desc(
                T_CAS_RET,
                TypeKind::Tuple(vec![T_U8, T_BOOL]),
                2,
                true,
                None,
            ));
            interns.intern_type(mk_test_type_desc(
                T_I8,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8,
                },
                1,
                false,
                None,
            ));
            interns.intern_type(mk_struct(
                T_ALIGN1_I8,
                27,
                s_align1,
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: T_I8,
                    offset: 0,
                }],
                1,
            ));
            interns.intern_type(mk_ptr(T_PTR_ALIGN1_I8, T_ALIGN1_I8));
            interns.intern_type(mk_ptr(T_PTR_I8, T_I8));

            (interns, s_load, s_cxchg, s_atomic_call)
        }

        pub fn check_bo_ps_folds(interns: &Interns) {
            let dag = jsast::array(vec![jsast::num(0.0)]);
            let mut next_t = 0usize;
            let mut alloc_t = || {
                let n = format!("$t{next_t}");
                next_t += 1;
                n
            };

            let slot_bo0 = jsast::object_of(vec![
                (BUF, jsast::id("a")),
                (OFF, jsast::string("v")),
                (ptr::FIELD_OWNED, jsast::num(1.0)),
                (PtrProp::ByteOff.as_str(), jsast::num(0.0)),
            ]);
            let folded_bo0 = fold_single_field_pod_elem_view_with(
                &interns.types,
                interns,
                T_ATOMIC_USIZE,
                T_USIZE,
                &slot_bo0,
                &dag,
                &mut alloc_t,
            )
            .expect("4-field { $b, $o, $f: 1, $bo: 0 } must fold");
            let js_bo0 = jsast::expr_to_string(&folded_bo0);
            assert!(
                js_bo0.contains("$bo: 0") && js_bo0.contains("$f: 1") && js_bo0.contains("$pr:"),
                "4-field fold must preserve $f and $bo on $pr and fallback: {js_bo0}"
            );

            let slot_bo_ps = jsast::object_of(vec![
                (BUF, jsast::id("a")),
                (OFF, jsast::string("w")),
                (ptr::FIELD_OWNED, jsast::num(1.0)),
                (PtrProp::ByteOff.as_str(), jsast::num(8.0)),
                (PtrProp::PrefixStride.as_str(), jsast::num(32.0)),
            ]);
            let folded_bo_ps = fold_single_field_pod_elem_view_with(
                &interns.types,
                interns,
                T_UC_USIZE,
                T_USIZE,
                &slot_bo_ps,
                &dag,
                &mut alloc_t,
            )
            .expect("5-field { $b, $o, $f: 1, $bo: 8, $ps: 32 } must fold");
            let js_bo_ps = jsast::expr_to_string(&folded_bo_ps);
            assert!(
                js_bo_ps.contains("$bo: 8") && js_bo_ps.contains("$ps: 32"),
                "5-field fold must preserve $bo and $ps: {js_bo_ps}"
            );

            // Scaled/windowed slots must NEVER fold!
            let slot_scaled = jsast::object_of(vec![
                (BUF, jsast::id("a")),
                (OFF, jsast::string("v")),
                (ptr::SCALE, jsast::num(4.0)),
            ]);
            assert!(
                fold_single_field_pod_elem_view_with(
                    &interns.types,
                    interns,
                    T_UC_USIZE,
                    T_USIZE,
                    &slot_scaled,
                    &dag,
                    &mut alloc_t,
                )
                .is_none(),
                "scaled slot must NOT fold"
            );
            let slot_windowed = jsast::object_of(vec![
                (BUF, jsast::id("a")),
                (OFF, jsast::string("v")),
                (ptr::WINDOW, jsast::num(4.0)),
            ]);
            assert!(
                fold_single_field_pod_elem_view_with(
                    &interns.types,
                    interns,
                    T_UC_USIZE,
                    T_USIZE,
                    &slot_windowed,
                    &dag,
                    &mut alloc_t,
                )
                .is_none(),
                "windowed slot must NOT fold"
            );
        }

        fn init_agg_cast(
            from: TypeId,
            to: TypeId,
            from_size: u64,
            to_size: u64,
            value: Expr,
        ) -> InitAggPtrCast {
            InitAggPtrCast {
                pair: AggregateCastPair {
                    from_pointee: from,
                    to_pointee: to,
                    from,
                    to,
                    from_size,
                    to_size,
                },
                value,
                depth: 0,
                allow_temp: true,
                materialization: CastMaterialization::AllowDeferred,
            }
        }

        pub fn check_uc_and_pair_casts(
            interns: &Interns,
            s_load: mires_object::jir::interns::StrId,
            opts: &crate::opts::Opts,
            summary: &ItemSummary,
        ) {
            let plans_raw = crate::lower::WholeProgramPlans {
                byte_views: ByteViewPlan::RawByteDerefs,
                ..crate::lower::WholeProgramPlans::default()
            };
            check_uc_non_arith_cast(interns, s_load, opts, summary, &plans_raw);
            check_escaping_uc_and_pair_casts(interns, opts, summary, &plans_raw);
        }

        fn check_uc_non_arith_cast(
            interns: &Interns,
            s_load: mires_object::jir::interns::StrId,
            opts: &crate::opts::Opts,
            summary: &ItemSummary,
            plans_raw: &crate::lower::WholeProgramPlans<'_>,
        ) {
            let vd = |ty| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };
            let func_non_arith = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![T_PTR_UC_U8],
                    result: T_U8,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![vd(T_PTR_UC_U8), vd(T_PTR_U8), vd(T_U8)]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op::value(
                            ValueId(1),
                            OriginId(0),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: T_PTR_UC_U8,
                                to: T_PTR_U8,
                            },
                        ),
                        Op::value(
                            ValueId(2),
                            OriginId(0),
                            OpKind::Intrinsic {
                                name: s_load,
                                types: vec![T_U8],
                                args: vec![ValueId(1)],
                                fallback: None,
                                track_caller: CallerLocation::None,
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(2))),
                }]),
            };
            let plan_na =
                crate::lower::fuse::plan_raw(&func_non_arith, None, &interns.types, interns, opts);
            let mut cx_raw_bytes = super::super::JsCx::for_test(
                &func_non_arith,
                &plan_na,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: plans_raw,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );

            let boxed_self = shim_call(ShimHelper::Box, vec![jsast::id("self")]);
            let res_boxed = cx_raw_bytes
                .cast_initialized_aggregate_ptr(init_agg_cast(T_UC_U8, T_U8, 1, 1, boxed_self))
                .unwrap()
                .expect("non-arithmetic UnsafeCell<u8> -> u8 cast");
            let js_boxed = jsast::expr_to_string(&res_boxed);
            assert!(
                !js_boxed.contains("pod_byte_view")
                    && !js_boxed.contains("pod_view")
                    && js_boxed.contains("$o: \"value\""),
                "non-arithmetic UnsafeCell<u8> -> u8 must unwrap __rt.box directly: {js_boxed}"
            );
        }

        fn check_escaping_uc_and_pair_casts(
            interns: &Interns,
            opts: &crate::opts::Opts,
            summary: &ItemSummary,
            plans_raw: &crate::lower::WholeProgramPlans<'_>,
        ) {
            let vd = |ty| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };
            let func_escape = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![T_PTR_PAIR_U8],
                    result: T_PTR_U8,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![vd(T_PTR_PAIR_U8), vd(T_PTR_U8)]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: T_PTR_PAIR_U8,
                            to: T_PTR_U8,
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(1))),
                }]),
            };
            let plan_esc =
                crate::lower::fuse::plan_raw(&func_escape, None, &interns.types, interns, opts);
            let mut cx_esc_raw = super::super::JsCx::for_test(
                &func_escape,
                &plan_esc,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: plans_raw,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let field_slot = jsast::object_of(vec![
                (BUF, jsast::id("m")),
                (OFF, jsast::string("state")),
                (ptr::FIELD_OWNED, jsast::num(1.0)),
                (PtrProp::ByteOff.as_str(), jsast::num(0.0)),
            ]);
            let res_esc_field = cx_esc_raw
                .cast_initialized_aggregate_ptr(init_agg_cast(T_UC_U8, T_U8, 1, 1, field_slot))
                .unwrap()
                .expect("escaping field UnsafeCell<u8> -> u8");
            let js_esc_field = jsast::expr_to_string(&res_esc_field);
            assert!(
                js_esc_field.contains("$o: \"value\"") && js_esc_field.contains("? "),
                "escaping field UnsafeCell<u8> -> u8 must use inline fast path: {js_esc_field}"
            );

            let arr_slot = ptr::slot(jsast::id("arr"), jsast::num(0.0));
            let res_esc_arr = cx_esc_raw
                .cast_initialized_aggregate_ptr(init_agg_cast(T_UC_U8, T_U8, 1, 1, arr_slot))
                .unwrap()
                .expect("escaping array UnsafeCell<u8> -> u8");
            let js_esc_arr = jsast::expr_to_string(&res_esc_arr);
            assert!(
                js_esc_arr.starts_with("__rt.pod_byte_view("),
                "numeric array slot UnsafeCell<u8> -> u8 MUST keep eager PodByteView for .add(1): {js_esc_arr}"
            );

            let plans_clean = crate::lower::WholeProgramPlans {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx_esc_clean = super::super::JsCx::for_test(
                &func_escape,
                &plan_esc,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_clean,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let res_wrap = cx_esc_clean
                .cast_initialized_aggregate_ptr(init_agg_cast(
                    T_WRAP_ARR1,
                    T_U8,
                    1,
                    1,
                    jsast::id("p"),
                ))
                .unwrap()
                .expect("1-byte Wrap([UnsafeCell<u8>; 1]) -> u8");
            let js_wrap = jsast::expr_to_string(&res_wrap);
            assert!(
                !js_wrap.contains("pod_view") && js_wrap.contains("$o: \"value\""),
                "1-byte single-field wrapper must hit cast_offset0_prefix instead of PodView: {js_wrap}"
            );

            let res_pair_raw = cx_esc_raw
                .cast_initialized_aggregate_ptr(init_agg_cast(
                    T_PAIR_U8,
                    T_U8,
                    2,
                    1,
                    jsast::id("p"),
                ))
                .unwrap()
                .expect("Pair -> u8 under RawByteDerefs");
            let js_pair_raw = jsast::expr_to_string(&res_pair_raw);
            assert!(
                js_pair_raw.starts_with("__rt.pod_byte_view("),
                "multi-byte Pair(u8, u8) -> u8 MUST keep PodByteView under RawByteDerefs: {js_pair_raw}"
            );

            let res_pair_clean = cx_esc_clean
                .cast_initialized_aggregate_ptr(init_agg_cast(
                    T_PAIR_U8,
                    T_U8,
                    2,
                    1,
                    jsast::id("p"),
                ))
                .unwrap()
                .expect("Pair -> u8 under ByteViewPlan::None");
            let js_pair_clean = jsast::expr_to_string(&res_pair_clean);
            assert!(
                js_pair_clean.contains("__rt.scale(") && !js_pair_clean.contains("$o: \"a\""),
                "multi-byte Pair(u8, u8) -> u8 MUST NOT hit cast_offset0_prefix: {js_pair_clean}"
            );
        }

        fn build_cas_and_align1_funcs(
            s_load: mires_object::jir::interns::StrId,
            s_cxchg: mires_object::jir::interns::StrId,
        ) -> (Func, Func) {
            let vd = |ty| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };
            let func_cas_atomic_u8 = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 20,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![T_PTR_ATOMIC_U8, T_U8, T_U8],
                    result: T_CAS_RET,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![
                    vd(T_PTR_ATOMIC_U8),
                    vd(T_U8),
                    vd(T_U8),
                    vd(T_PTR_U8),
                    vd(T_CAS_RET),
                ]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![
                        Op::value(
                            ValueId(3),
                            OriginId(0),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: T_PTR_ATOMIC_U8,
                                to: T_PTR_U8,
                            },
                        ),
                        Op::value(
                            ValueId(4),
                            OriginId(0),
                            OpKind::Intrinsic {
                                name: s_cxchg,
                                types: vec![T_U8],
                                args: vec![ValueId(3), ValueId(1), ValueId(2)],
                                fallback: None,
                                track_caller: CallerLocation::None,
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(4))),
                }]),
            };
            let func_load_align1_i8 = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 21,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![T_PTR_ALIGN1_I8],
                    result: T_I8,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![vd(T_PTR_ALIGN1_I8), vd(T_PTR_I8), vd(T_I8)]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op::value(
                            ValueId(1),
                            OriginId(0),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: T_PTR_ALIGN1_I8,
                                to: T_PTR_I8,
                            },
                        ),
                        Op::value(
                            ValueId(2),
                            OriginId(0),
                            OpKind::Intrinsic {
                                name: s_load,
                                types: vec![T_I8],
                                args: vec![ValueId(1)],
                                fallback: None,
                                track_caller: CallerLocation::None,
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(2))),
                }]),
            };
            (func_cas_atomic_u8, func_load_align1_i8)
        }

        pub fn check_atomic_u8_and_align1_i8_casts(
            interns: &Interns,
            s_load: mires_object::jir::interns::StrId,
            s_cxchg: mires_object::jir::interns::StrId,
            opts: &crate::opts::Opts,
            summary: &ItemSummary,
        ) {
            let (func_cas_atomic_u8, func_load_align1_i8) =
                build_cas_and_align1_funcs(s_load, s_cxchg);

            let plans_clean = crate::lower::WholeProgramPlans {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                ..crate::lower::WholeProgramPlans::default()
            };
            let plan_cas = crate::lower::fuse::plan_raw(
                &func_cas_atomic_u8,
                None,
                &interns.types,
                interns,
                opts,
            );
            let mut cx_cas = super::super::JsCx::for_test(
                &func_cas_atomic_u8,
                &plan_cas,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_clean,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            assert!(
                cx_cas.prefers_non_arithmetic_byte_struct_cast(T_ATOMIC_U8, T_U8),
                "non-arithmetic AtomicU8 -> u8 must prefer zero-Proxy offset0 fast path"
            );
            assert!(
                !cx_cas.prefers_non_arithmetic_byte_struct_cast(T_PAIR_U8, T_U8),
                "multi-byte Pair(u8, u8) -> u8 must NOT prefer 1-byte offset0 fast path"
            );
            let cas_field = jsast::object_of(vec![
                (BUF, jsast::id("mutex")),
                (OFF, jsast::string("state")),
                (ptr::FIELD_OWNED, jsast::num(1.0)),
            ]);
            let cas_field_expr = cx_cas
                .cast_initialized_aggregate_ptr(init_agg_cast(T_ATOMIC_U8, T_U8, 1, 1, cas_field))
                .unwrap()
                .expect("AtomicU8 -> u8 field cast");
            let cas_field_js = jsast::expr_to_string(&cas_field_expr);
            assert!(
                cas_field_js.contains("$o: \"_0\"") && cas_field_js.contains("? "),
                "AtomicU8 field cast must emit zero-Proxy `_0` slot fast path with conditional fallback: {cas_field_js}"
            );
            let cas_param_expr = cx_cas
                .cast_initialized_aggregate_ptr(init_agg_cast(
                    T_ATOMIC_U8,
                    T_U8,
                    1,
                    1,
                    jsast::id("p"),
                ))
                .unwrap()
                .expect("AtomicU8 -> u8 param cast");
            let cas_param_js = jsast::expr_to_string(&cas_param_expr);
            assert!(
                cas_param_js.contains("$o: \"_0\"") && cas_param_js.contains("__rt.pod_view("),
                "AtomicU8 param cast must fast-path `{{ $b, $o: \"_0\" }}` and fall back to pod_view: {cas_param_js}"
            );

            let plan_load_i8 = crate::lower::fuse::plan_raw(
                &func_load_align1_i8,
                None,
                &interns.types,
                interns,
                opts,
            );
            let mut cx_load_i8 = super::super::JsCx::for_test(
                &func_load_align1_i8,
                &plan_load_i8,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_clean,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            assert!(cx_load_i8.prefers_non_arithmetic_byte_struct_cast(T_ALIGN1_I8, T_I8));
            let load_i8_expr = cx_load_i8
                .cast_initialized_aggregate_ptr(init_agg_cast(
                    T_ALIGN1_I8,
                    T_I8,
                    1,
                    1,
                    jsast::id("p"),
                ))
                .unwrap()
                .expect("ReadOnly Align1<i8> -> i8 param cast");
            let load_i8_js = jsast::expr_to_string(&load_i8_expr);
            assert!(
                load_i8_js.contains("$o: \"_0\"") && load_i8_js.contains("__rt.pod_view("),
                "ReadOnly Align1<i8> -> i8 must STILL emit pod_view fallback (not bare slot): {load_i8_js}"
            );

            let cas_temps = cx_cas.temps().join(", ");
            let load_temps = cx_load_i8.temps().join(", ");
            let script = format!(
                "{shim}\n\
                 let podViewCalls = 0;\n\
                 const origPodView = __rt.pod_view;\n\
                 __rt.pod_view = (...a) => {{ podViewCalls++; return origPodView(...a); }};\n\
                 const castField = (mutex) => {{ let {cas_temps}; return {cas_field_js}; }};\n\
                 const castParam = (p) => {{ let {cas_temps}; return {cas_param_js}; }};\n\
                 const castLoadI8 = (p) => {{ let {load_temps}; return {load_i8_js}; }};\n\
                 const mutex = {{ state: {{ v: {{ _0: 0 }} }} }};\n\
                 const s1 = castField(mutex);\n\
                 if (s1.$b[s1.$o] !== 0) throw new Error('init read');\n\
                 s1.$b[s1.$o] = 1;\n\
                 if (mutex.state.v._0 !== 1) throw new Error('aliasing write field');\n\
                 const s2 = castParam({{ $b: [{{ v: {{ _0: 7 }} }}], $o: 0 }});\n\
                 if (s2.$b[s2.$o] !== 7) throw new Error('param read');\n\
                 s2.$b[s2.$o] = 9;\n\
                 if (s2.$b._0 !== 9) throw new Error('param write');\n\
                 const s3 = castLoadI8({{ $b: [{{ _0: -5 }}], $o: 0 }});\n\
                 if (s3.$b[s3.$o] !== -5) throw new Error('load i8');\n\
                 if (podViewCalls !== 0) throw new Error('expected 0 pod_view calls, got ' + podViewCalls);\n\
                 console.log('OK');\n",
                shim = crate::runtime_shim::SHIM,
            );
            let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
            assert!(
                out.status.success(),
                "stderr: {}\nstdout: {}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout),
            );
        }

        pub fn check_call_escaping_align1_u8_casts(
            interns: &Interns,
            s_atomic_call: mires_object::jir::interns::StrId,
            opts: &crate::opts::Opts,
            summary: &ItemSummary,
        ) {
            let vd = |ty| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };
            let func_call_escape = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 22,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![T_PTR_ALIGN1_U8],
                    result: T_U8,
                    abi: AbiSignature::default(),
                },
                values: IndexVec::from(vec![vd(T_PTR_ALIGN1_U8), vd(T_PTR_U8), vd(T_U8)]),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op::value(
                            ValueId(1),
                            OriginId(0),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(0),
                                from: T_PTR_ALIGN1_U8,
                                to: T_PTR_U8,
                            },
                        ),
                        Op::value(
                            ValueId(2),
                            OriginId(0),
                            OpKind::Call {
                                callee: mires_jir_ssa::repr::RCallee::Direct {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 8,
                                            local_hash: 99,
                                        },
                                        instantiation: 0,
                                    },
                                    link_name: s_atomic_call,
                                },
                                args: vec![ValueId(1)],
                                semantic: mires_object::jir::semantic::CallSemantic::Ordinary,
                                track_caller: CallerLocation::None,
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(2))),
                }]),
            };

            let plans_clean = crate::lower::WholeProgramPlans {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                ..crate::lower::WholeProgramPlans::default()
            };
            let plan_call = crate::lower::fuse::plan_raw(
                &func_call_escape,
                None,
                &interns.types,
                interns,
                opts,
            );
            let mut cx_call = super::super::JsCx::for_test(
                &func_call_escape,
                &plan_call,
                &interns.types,
                interns,
                opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_clean,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            assert!(
                !cx_call.prefers_non_arithmetic_byte_struct_cast(T_ALIGN1_U8, T_U8),
                "call-escaping Align1<u8> -> u8 must NOT drop $pr via offset0 fast path"
            );
            let call_field_slot = jsast::object_of(vec![
                (BUF, jsast::id("mutex")),
                (OFF, jsast::string("v")),
                (ptr::FIELD_OWNED, jsast::num(1.0)),
                (PtrProp::ByteOff.as_str(), jsast::num(0.0)),
            ]);
            let call_field_expr = cx_call
                .cast(
                    CastKind::PtrToPtr,
                    T_PTR_ALIGN1_U8,
                    T_PTR_U8,
                    call_field_slot.clone(),
                )
                .expect("call-escaping field cast");
            let call_field_js = jsast::expr_to_string(&call_field_expr);
            assert!(
                call_field_js.contains("$o: \"_0\"")
                    && call_field_js.contains("$pr:")
                    && call_field_js.contains("__rt.pod_view("),
                "call-escaping field cast must emit `$o: \"_0\"` + `$pr` with lazy pod_view fallback:\n{call_field_js}"
            );

            let size_opts =
                crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSize);
            let plan_call_size = crate::lower::fuse::plan_raw(
                &func_call_escape,
                None,
                &interns.types,
                interns,
                &size_opts,
            );
            let mut cx_call_size = super::super::JsCx::for_test(
                &func_call_escape,
                &plan_call_size,
                &interns.types,
                interns,
                &size_opts,
                summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans_clean,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let size_field_expr = cx_call_size
                .cast(
                    CastKind::PtrToPtr,
                    T_PTR_ALIGN1_U8,
                    T_PTR_U8,
                    call_field_slot,
                )
                .expect("ReleaseSize field cast");
            let size_field_js = jsast::expr_to_string(&size_field_expr);
            assert!(
                size_field_js.starts_with("__rt.pod_view(") && !size_field_js.contains("$pr:"),
                "ReleaseSize must emit compact __rt.pod_view without inline fast-path ternary:\n{size_field_js}"
            );
            let call_ident_expr = cx_call
                .cast(
                    CastKind::PtrToPtr,
                    T_PTR_ALIGN1_U8,
                    T_PTR_U8,
                    jsast::id("p"),
                )
                .expect("call-escaping ident cast");
            let call_ident_js = jsast::expr_to_string(&call_ident_expr);
            assert!(
                call_ident_js.contains("typeof p.$o === \"string\"")
                    && call_ident_js.contains("$o: \"_0\"")
                    && call_ident_js.contains("$pr: p")
                    && call_ident_js.contains("__rt.pod_view("),
                "call-escaping ident cast must guard string `$o`, preserve `$pr: p`, and fall back to pod_view:\n{call_ident_js}"
            );
            let call_temps = cx_call.temps().join(", ");
            let script_call = format!(
                "{shim}\n\
                 let podViewCalls = 0;\n\
                 const origPodView = __rt.pod_view;\n\
                 __rt.pod_view = (...a) => {{ podViewCalls++; return origPodView(...a); }};\n\
                 const castField = (mutex) => {{ let {call_temps}; return {call_field_js}; }};\n\
                 const castIdent = (p) => {{ let {call_temps}; return {call_ident_js}; }};\n\
                 const mutex = {{ v: {{ _0: 3 }} }};\n\
                 const origSlot = {{ $b: mutex, $o: 'v', $f: 1, $bo: 0 }};\n\
                 const s1 = castField(mutex);\n\
                 if (s1.$b[s1.$o] !== 3) throw new Error('call field init');\n\
                 s1.$b[s1.$o] = 11;\n\
                 if (mutex.v._0 !== 11) throw new Error('call field alias write');\n\
                 if (__rt.addr(s1) !== __rt.addr(origSlot)) throw new Error('call field addr provenance');\n\
                 const s2 = castIdent(origSlot);\n\
                 if (s2.$b[s2.$o] !== 11) throw new Error('call ident read');\n\
                 s2.$b[s2.$o] = 22;\n\
                 if (mutex.v._0 !== 22) throw new Error('call ident write');\n\
                 if (__rt.addr(s2) !== __rt.addr(origSlot)) throw new Error('call ident addr provenance');\n\
                 if (podViewCalls !== 0) throw new Error('expected 0 pod_view on initialized field slots, got ' + podViewCalls);\n\
                 const arr = [{{ _0: 5 }}, {{ _0: 9 }}];\n\
                 const sArr = castIdent({{ $b: arr, $o: 0 }});\n\
                 if (sArr.$b[sArr.$o] !== 5 || sArr.$b[sArr.$o + 1] !== 9) throw new Error('numeric array fallback read');\n\
                 sArr.$b[sArr.$o] = 42;\n\
                 if (arr[0]._0 !== 42) throw new Error('numeric array fallback write');\n\
                 if (podViewCalls !== 1) throw new Error('expected 1 pod_view for numeric array slot, got ' + podViewCalls);\n\
                 const uninit = {{ v: undefined }};\n\
                 const sUninit = castField(uninit);\n\
                 if (podViewCalls !== 2 || !sUninit) throw new Error('expected pod_view fallback on uninit field');\n\
                 console.log('OK');\n",
                shim = crate::runtime_shim::SHIM,
            );
            let out_call =
                test_node::run(test_node::Node::Stdin(&script_call)).expect("node failed");
            assert!(
                out_call.status.success(),
                "stderr: {}\nstdout: {}",
                String::from_utf8_lossy(&out_call.stderr),
                String::from_utf8_lossy(&out_call.stdout),
            );
        }
    }

    #[test]
    fn fold_owned_field_bo_ps_and_one_byte_wrapper_casts() {
        let (interns, s_load, s_cxchg, s_atomic_call) = one_byte_wrapper_fixture::build_interns();
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = ItemSummary::synthetic_available(JsName::from("cast_u8_test"), None);
        one_byte_wrapper_fixture::check_bo_ps_folds(&interns);
        one_byte_wrapper_fixture::check_uc_and_pair_casts(&interns, s_load, &opts, &summary);
        one_byte_wrapper_fixture::check_atomic_u8_and_align1_i8_casts(
            &interns, s_load, s_cxchg, &opts, &summary,
        );
        one_byte_wrapper_fixture::check_call_escaping_align1_u8_casts(
            &interns,
            s_atomic_call,
            &opts,
            &summary,
        );
    }

    #[test]
    fn slice_to_scalar_ptr_cast_does_not_inherit_deferred_thin_unscale() {
        const T_U8: TypeId = TypeId(0);
        const T_U32: TypeId = TypeId(1);
        const T_SLICE_U8: TypeId = TypeId(2);
        const T_PTR_U8: TypeId = TypeId(3);
        const T_PTR_U32: TypeId = TypeId(4);
        const T_PTR_SLICE_U8: TypeId = TypeId(5);

        let mut interns = Interns::default();
        let mk = |id: TypeId,
                  kind: TypeKind,
                  size: u64,
                  unsized_ty: bool,
                  pf: Option<PointerForm>| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            let byte_element = size == 1
                && matches!(
                    kind,
                    TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    }
                );
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if unsized_ty {
                    LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                } else {
                    LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap())
                },
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    byte_element,
                    shape: if let Some(__v) = int {
                        mires_object::jir::types::JsShape::Int(__v)
                    } else if let Some(__v) = pf {
                        mires_object::jir::types::JsShape::Pointer(__v)
                    } else {
                        mires_object::jir::types::JsShape::Plain
                    },
                    is_freeze: false,
                },
            }
        };
        interns.intern_type(mk(
            T_U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            None,
        ));
        interns.intern_type(mk(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk(T_SLICE_U8, TypeKind::Slice(T_U8), 0, true, None));
        interns.intern_type(mk(
            T_PTR_U8,
            TypeKind::RawPointer {
                pointee: T_U8,
                mutable: true,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_PTR_U32,
            TypeKind::RawPointer {
                pointee: T_U32,
                mutable: true,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_PTR_SLICE_U8,
            TypeKind::RawPointer {
                pointee: T_SLICE_U8,
                mutable: false,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));

        // One function containing BOTH:
        //   (a) closed thin `*mut u8 -> *mut u32` used by two `Read`s (non-inline -> eligible for
        //       deferred unscale `{ $b: p, $o: 0 }`),
        //   (b) escaping fat `*const [u8] -> *mut u32` returned directly (peels `Slice(u8) -> u8`
        //       recursively, which MUST materialize `__rt.unscale_scalar` instead of `{ $b, $o: 0 }`).
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 403,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_PTR_U8, T_PTR_SLICE_U8],
                result: T_PTR_U32,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                ValueDef {
                    ty: T_PTR_U8,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_PTR_SLICE_U8,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_PTR_U32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_U32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_U32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_PTR_U32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: T_PTR_U8,
                            to: T_PTR_U32,
                        },
                    ),
                    Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(2))),
                    Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(2))),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: T_PTR_SLICE_U8,
                            to: T_PTR_U32,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };

        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = ItemSummary::synthetic_available(JsName::from("slice_unscale_403"), None);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig::default(),
        );

        let thin_expr = cx
            .cast_pointer(T_U8, T_U32, jsast::id("p_thin"))
            .expect("thin u8 -> u32 cast");
        let thin_js = jsast::expr_to_string(&thin_expr);
        assert!(
            !thin_js.contains("unscale_scalar") && thin_js.contains("$b: p_thin"),
            "direct closed thin *mut u8 -> *mut u32 should still defer unscale_scalar: {thin_js}"
        );

        let slice_expr = cx
            .cast_pointer(T_SLICE_U8, T_U32, jsast::id("p_slice"))
            .expect("slice [u8] -> u32 cast");
        let slice_js = jsast::expr_to_string(&slice_expr);
        assert!(
            slice_js.contains("__rt.unscale_scalar("),
            "peeled *const [u8] -> *mut u32 MUST materialize unscale_scalar instead of inheriting deferred thin unscale: {slice_js}"
        );

        let mat_expr = cx
            .cast_pointer_materialized(T_U8, T_U32, jsast::id("p_off"))
            .expect("materialized u8 -> u32 cast");
        let mat_js = jsast::expr_to_string(&mat_expr);
        assert!(
            mat_js.contains("__rt.unscale_scalar("),
            "cast_pointer_materialized must always emit unscale_scalar: {mat_js}"
        );
    }

    mod closure_cast_fixture {
        use super::*;
        use mires_object::jir::types::TransparentField;

        pub const T_UNIT: TypeId = TypeId(0);
        pub const T_U8: TypeId = TypeId(1);
        pub const T_U32: TypeId = TypeId(2);
        pub const T_U64: TypeId = TypeId(3);
        pub const T_STRING: TypeId = TypeId(4);
        pub const T_SIG: TypeId = TypeId(5);
        pub const T_NONPOD_SIG: TypeId = TypeId(6);
        pub const T_HANDLE: TypeId = TypeId(7);
        pub const T_MU_SIG: TypeId = TypeId(8);
        pub const T_MU_NONPOD: TypeId = TypeId(9);
        pub const T_MU_U32: TypeId = TypeId(10);
        pub const T_MU_HANDLE: TypeId = TypeId(11);
        pub const T_MU_U8: TypeId = TypeId(12);
        pub const T_CLOS_SIG: TypeId = TypeId(13);
        pub const T_CLOS_NONPOD: TypeId = TypeId(14);
        pub const T_CLOS_ZST_SIG: TypeId = TypeId(15);
        pub const T_CORO_SIG: TypeId = TypeId(16);
        pub const T_CLOS_U32: TypeId = TypeId(17);
        pub const T_CLOS_HANDLE: TypeId = TypeId(18);
        pub const T_CLOS_U8: TypeId = TypeId(19);
        pub const T_TUP_SIG: TypeId = TypeId(20);
        pub const T_ARR_U32_4: TypeId = TypeId(21);
        pub const T_ARR_U32_1: TypeId = TypeId(22);
        pub const T_CLOS_2U64: TypeId = TypeId(23);
        pub const T_CLOS_WRONG_SZ: TypeId = TypeId(24);
        pub const T_CLOS_PADDED: TypeId = TypeId(25);
        pub const T_CLOS_OFF4: TypeId = TypeId(26);
        pub const T_CLOS_MALFORMED: TypeId = TypeId(27);
        pub const T_CLOS_U32_ZST: TypeId = TypeId(28);
        pub const T_REF_SIG: TypeId = TypeId(30);
        pub const T_REF_NONPOD: TypeId = TypeId(31);
        pub const T_REF_U32: TypeId = TypeId(32);
        pub const T_REF_HANDLE: TypeId = TypeId(33);
        pub const T_REF_U8: TypeId = TypeId(34);
        pub const T_REF_CLOS_SIG: TypeId = TypeId(35);
        pub const T_REF_CLOS_NONPOD: TypeId = TypeId(36);
        pub const T_REF_CLOS_ZST_SIG: TypeId = TypeId(37);
        pub const T_REF_CORO_SIG: TypeId = TypeId(38);
        pub const T_REF_CLOS_U32: TypeId = TypeId(39);
        pub const T_REF_CLOS_HANDLE: TypeId = TypeId(40);
        pub const T_REF_CLOS_U8: TypeId = TypeId(41);
        pub const T_REF_CLOS_2U64: TypeId = TypeId(42);
        pub const T_REF_CLOS_WRONG_SZ: TypeId = TypeId(43);
        pub const T_REF_CLOS_PADDED: TypeId = TypeId(44);
        pub const T_REF_CLOS_OFF4: TypeId = TypeId(45);
        pub const T_REF_CLOS_MALFORMED: TypeId = TypeId(46);
        pub const T_REF_ARR_U32_4: TypeId = TypeId(47);

        fn intern_base_and_structs(interns: &mut Interns) {
            let s_string = interns.intern_str("String");
            let s_sig = interns.intern_str("Sig");
            let s_nonpod = interns.intern_str("NonPodSig");
            let s_handle = interns.intern_str("Handle");
            let s_mu = interns.intern_str("MaybeUninit");
            let f_value = interns.intern_str("value");
            let f_scope = interns.intern_str("origin_scope");
            let f_label = interns.intern_str("label");
            let f_0 = interns.intern_str("_0");
            let mk_base =
                |id, kind, size, is_indirect| mk_test_type_desc(id, kind, size, is_indirect, None);

            interns.intern_type(mk_base(T_UNIT, TypeKind::Tuple(Vec::new()), 0, true));
            for (id, width, size) in [
                (T_U8, IntWidth::W8, 1),
                (T_U32, IntWidth::W32, 4),
                (T_U64, IntWidth::W64, 8),
            ] {
                interns.intern_type(mk_base(
                    id,
                    TypeKind::Integer {
                        signed: false,
                        width,
                    },
                    size,
                    false,
                ));
            }
            interns.intern_type(mk_base(
                T_STRING,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_string,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            candidate: mires_object::jir::types::StructCandidate::String,
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                12,
                true,
            ));

            let sig_fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: T_U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_scope),
                    ty: T_U32,
                    offset: 4,
                },
            ];
            let d_sig = mk_base(
                T_SIG,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_sig,
                        fields: mires_object::index_vec::IndexVec::from(sig_fields),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                8,
                true,
            );
            interns.intern_type(d_sig);

            let nonpod_fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: T_U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_label),
                    ty: T_STRING,
                    offset: 4,
                },
            ];
            let d_nonpod = mk_base(
                T_NONPOD_SIG,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_nonpod,
                        fields: mires_object::index_vec::IndexVec::from(nonpod_fields),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                16,
                true,
            );
            interns.intern_type(d_nonpod);

            let mut d_handle = mk_base(
                T_HANDLE,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: 3,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_handle,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f_0),
                            ty: T_U32,
                            offset: 0,
                        }]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                4,
                false,
            );
            d_handle.js.transparent = Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: T_U32,
            });
            d_handle.js.peeled = T_U32;
            d_handle.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            });
            interns.intern_type(d_handle);

            let mk_mu = |id: TypeId, inner: TypeId, peeled: TypeId, size: u64, hash: u64| {
                let mut d = mk_base(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: hash,
                        },
                        args: vec![inner],
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Union {
                            name: s_mu,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Transparent,
                                    ty: inner,
                                    offset: 0,
                                },
                            ]),
                            opaque: false,
                        },
                    },
                    size,
                    false,
                );
                d.js.crosses_transparent_union = true;
                d.js.transparent = Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: inner,
                });
                d.js.peeled = peeled;
                d
            };
            interns.intern_type(mk_mu(T_MU_SIG, T_SIG, T_SIG, 8, 10));
            interns.intern_type(mk_mu(T_MU_NONPOD, T_NONPOD_SIG, T_NONPOD_SIG, 16, 11));
            interns.intern_type(mk_mu(T_MU_U32, T_U32, T_U32, 4, 12));
            interns.intern_type(mk_mu(T_MU_HANDLE, T_HANDLE, T_U32, 4, 13));
            interns.intern_type(mk_mu(T_MU_U8, T_U8, T_U8, 1, 14));
        }

        fn intern_closures_and_refs(interns: &mut Interns) {
            let mk_base =
                |id, kind, size, is_indirect| mk_test_type_desc(id, kind, size, is_indirect, None);
            let mk_closure = |id: TypeId,
                              hash: u64,
                              upvars: Vec<TypeId>,
                              fields: Vec<FieldDescriptor>,
                              size: u64| {
                let mut d = mk_base(
                    id,
                    TypeKind::Closure {
                        def: DefinitionId {
                            crate_id: 4,
                            local_hash: hash,
                        },
                        upvars,
                        fn_pointer_shim: None,
                    },
                    size,
                    true,
                );
                d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(fields),
                );
                d
            };
            let field0 = |ty, offset| FieldDescriptor {
                key: FieldKey::Index(0),
                ty,
                offset,
            };
            let field1 = |ty, offset| FieldDescriptor {
                key: FieldKey::Index(1),
                ty,
                offset,
            };

            interns.intern_type(mk_closure(
                T_CLOS_SIG,
                1,
                vec![T_MU_SIG],
                vec![field0(T_MU_SIG, 0)],
                8,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_NONPOD,
                2,
                vec![T_MU_NONPOD],
                vec![field0(T_MU_NONPOD, 0)],
                16,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_ZST_SIG,
                3,
                vec![T_UNIT, T_MU_SIG],
                vec![field0(T_UNIT, 0), field1(T_MU_SIG, 0)],
                8,
            ));
            let mut d_coro = mk_base(
                T_CORO_SIG,
                TypeKind::CoroutineClosure {
                    def: DefinitionId {
                        crate_id: 4,
                        local_hash: 4,
                    },
                    upvars: vec![T_MU_SIG],
                },
                8,
                true,
            );
            d_coro.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(vec![field0(T_MU_SIG, 0)]),
            );
            interns.intern_type(d_coro);
            interns.intern_type(mk_closure(
                T_CLOS_U32,
                5,
                vec![T_MU_U32],
                vec![field0(T_MU_U32, 0)],
                4,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_HANDLE,
                6,
                vec![T_MU_HANDLE],
                vec![field0(T_MU_HANDLE, 0)],
                4,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_U8,
                7,
                vec![T_MU_U8],
                vec![field0(T_MU_U8, 0)],
                1,
            ));
            let mut d_tup = mk_base(T_TUP_SIG, TypeKind::Tuple(vec![T_MU_SIG]), 8, true);
            d_tup.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(vec![field0(T_MU_SIG, 0)]),
            );
            interns.intern_type(d_tup);
            interns.intern_type(mk_base(
                T_ARR_U32_4,
                TypeKind::Array {
                    element: T_U32,
                    length: 4,
                },
                16,
                true,
            ));
            interns.intern_type(mk_base(
                T_ARR_U32_1,
                TypeKind::Array {
                    element: T_U32,
                    length: 1,
                },
                4,
                true,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_2U64,
                20,
                vec![T_U64, T_U64],
                vec![field0(T_U64, 0), field1(T_U64, 8)],
                16,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_WRONG_SZ,
                21,
                vec![T_U32],
                vec![field0(T_U32, 0)],
                4,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_PADDED,
                22,
                vec![T_MU_NONPOD],
                vec![field0(T_MU_NONPOD, 0)],
                24,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_OFF4,
                23,
                vec![T_MU_NONPOD],
                vec![field0(T_MU_NONPOD, 4)],
                20,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_MALFORMED,
                24,
                vec![T_MU_NONPOD],
                Vec::new(),
                16,
            ));
            interns.intern_type(mk_closure(
                T_CLOS_U32_ZST,
                25,
                vec![T_U32, T_UNIT],
                vec![field0(T_U32, 0), field1(T_UNIT, 0)],
                4,
            ));

            for (id, pointee, indirect_pt) in [
                (T_REF_SIG, T_SIG, true),
                (T_REF_NONPOD, T_NONPOD_SIG, true),
                (T_REF_U32, T_U32, false),
                (T_REF_HANDLE, T_HANDLE, false),
                (T_REF_U8, T_U8, false),
                (T_REF_CLOS_SIG, T_CLOS_SIG, true),
                (T_REF_CLOS_NONPOD, T_CLOS_NONPOD, true),
                (T_REF_CLOS_ZST_SIG, T_CLOS_ZST_SIG, true),
                (T_REF_CORO_SIG, T_CORO_SIG, true),
                (T_REF_CLOS_U32, T_CLOS_U32, true),
                (T_REF_CLOS_HANDLE, T_CLOS_HANDLE, true),
                (T_REF_CLOS_U8, T_CLOS_U8, true),
                (T_REF_CLOS_2U64, T_CLOS_2U64, true),
                (T_REF_CLOS_WRONG_SZ, T_CLOS_WRONG_SZ, true),
                (T_REF_CLOS_PADDED, T_CLOS_PADDED, true),
                (T_REF_CLOS_OFF4, T_CLOS_OFF4, true),
                (T_REF_CLOS_MALFORMED, T_CLOS_MALFORMED, true),
                (T_REF_ARR_U32_4, T_ARR_U32_4, true),
            ] {
                let pf = if indirect_pt {
                    PointerForm::Thin
                } else {
                    PointerForm::Slot
                };
                interns.intern_type(mk_test_type_desc(
                    id,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    },
                    4,
                    false,
                    Some(pf),
                ));
            }
        }

        pub fn build_interns() -> Interns {
            let mut interns = Interns::default();
            intern_base_and_structs(&mut interns);
            intern_closures_and_refs(&mut interns);
            interns
        }

        pub fn verify_profile(
            interns: &Interns,
            func: &Func,
            summary: &ItemSummary,
            profile: mires_object::opts::Profile,
        ) {
            let opts = crate::opts::Opts::for_profile(profile);
            let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, interns, &opts);
            let mut cx = super::super::JsCx::for_test(
                func,
                &plan,
                &interns.types,
                interns,
                &opts,
                summary,
                crate::lower::js::TestLowerConfig::default(),
            );

            let lower_tx = |cx: &mut super::super::JsCx<'_>, from: TypeId, to: TypeId| {
                jsast::expr_to_string(
                    &cx.transmute(from, to, jsast::id("p"))
                        .expect("transmute lowers"),
                )
            };

            let sig_to_clos = lower_tx(&mut cx, T_REF_SIG, T_REF_CLOS_SIG);
            let nonpod_to_clos = lower_tx(&mut cx, T_REF_NONPOD, T_REF_CLOS_NONPOD);
            let sig_to_zst_clos = lower_tx(&mut cx, T_REF_SIG, T_REF_CLOS_ZST_SIG);
            let sig_to_coro = lower_tx(&mut cx, T_REF_SIG, T_REF_CORO_SIG);
            let u32_to_clos = lower_tx(&mut cx, T_REF_U32, T_REF_CLOS_U32);
            let handle_to_clos = lower_tx(&mut cx, T_REF_HANDLE, T_REF_CLOS_HANDLE);
            let u8_to_clos = lower_tx(&mut cx, T_REF_U8, T_REF_CLOS_U8);
            let clos_to_sig = lower_tx(&mut cx, T_REF_CLOS_SIG, T_REF_SIG);
            let clos_to_u32 = lower_tx(&mut cx, T_REF_CLOS_U32, T_REF_U32);

            assert!(
                sig_to_clos.contains("__rt.pod_unelem_view("),
                "[{profile:?}] &Sig -> &Closure must use pod_unelem_view, got: {sig_to_clos}"
            );
            assert!(
                nonpod_to_clos.contains("__rt.pod_unelem_view("),
                "[{profile:?}] &NonPodSig -> &Closure must use pod_unelem_view, got: {nonpod_to_clos}"
            );
            assert!(
                sig_to_zst_clos.contains("__rt.pod_unelem_view(")
                    && sig_to_zst_clos.contains("[\"t\", 2, [0, 1, 0, 1]]"),
                "[{profile:?}] &Sig -> &Closure([(), MaybeUninit<Sig>]) must preserve arity 2 & index 1: {sig_to_zst_clos}"
            );
            assert!(
                sig_to_coro.contains("__rt.pod_unelem_view("),
                "[{profile:?}] &Sig -> &CoroutineClosure must use pod_unelem_view: {sig_to_coro}"
            );
            assert!(
                u32_to_clos.contains("__rt.pod_unelem_view("),
                "[{profile:?}] &u32 -> &Closure must use pod_unelem_view: {u32_to_clos}"
            );
            assert!(
                handle_to_clos.contains("__rt.pod_unelem_view("),
                "[{profile:?}] &Handle -> &Closure must use pod_unelem_view: {handle_to_clos}"
            );
            assert!(
                u8_to_clos.contains("__rt.pod_view("),
                "[{profile:?}] &u8 -> &Closure must use pod_view: {u8_to_clos}"
            );

            for (label, from, to) in [
                (
                    "NonPodSig -> Closure([u64, u64])",
                    T_REF_NONPOD,
                    T_REF_CLOS_2U64,
                ),
                (
                    "NonPodSig -> Closure([u32])",
                    T_REF_NONPOD,
                    T_REF_CLOS_WRONG_SZ,
                ),
                (
                    "NonPodSig -> malformed Closure",
                    T_REF_NONPOD,
                    T_REF_CLOS_MALFORMED,
                ),
                (
                    "Closure([NonPodSig]) -> [u32; 4]",
                    T_REF_CLOS_NONPOD,
                    T_REF_ARR_U32_4,
                ),
            ] {
                let bad_js = lower_tx(&mut cx, from, to);
                assert!(
                    bad_js.contains("mires cannot cast") && bad_js != "p",
                    "[{profile:?}] adversarial {label} MUST fail closed as zombie, got: {bad_js}"
                );
            }
            let padded_js = lower_tx(&mut cx, T_REF_NONPOD, T_REF_CLOS_PADDED);
            let off4_js = lower_tx(&mut cx, T_REF_NONPOD, T_REF_CLOS_OFF4);
            assert!(
                padded_js != "p" && padded_js.contains("__rt.unproject("),
                "[{profile:?}] padded closure must guard via __rt.unproject (never identity): {padded_js}"
            );
            assert!(
                off4_js != "p" && off4_js.contains("__rt.unproject_field("),
                "[{profile:?}] offset-4 closure must guard via __rt.unproject_field (never identity): {off4_js}"
            );

            let temp_decl = if cx.temps().is_empty() {
                String::new()
            } else {
                format!("let {}; ", cx.temps().join(", "))
            };
            let script = format!(
                "{shim}\n\
                 const sigToClos = (p) => {{ {temp_decl}return ({sig_to_clos}); }};\n\
                 const nonpodToClos = (p) => {{ {temp_decl}return ({nonpod_to_clos}); }};\n\
                 const sigToZstClos = (p) => {{ {temp_decl}return ({sig_to_zst_clos}); }};\n\
                 const sigToCoro = (p) => {{ {temp_decl}return ({sig_to_coro}); }};\n\
                 const u32ToClos = (p) => {{ {temp_decl}return ({u32_to_clos}); }};\n\
                 const handleToClos = (p) => {{ {temp_decl}return ({handle_to_clos}); }};\n\
                 const u8ToClos = (p) => {{ {temp_decl}return ({u8_to_clos}); }};\n\
                 const closToSig = (p) => {{ {temp_decl}return ({clos_to_sig}); }};\n\
                 const closToU32 = (p) => {{ {temp_decl}return ({clos_to_u32}); }};\n\
                 const paddedCast = (p) => {{ {temp_decl}return ({padded_js}); }};\n\
                 const off4Cast = (p) => {{ {temp_decl}return ({off4_js}); }};\n\
                 const sig = {{ value: 42, origin_scope: 7 }};\n\
                 const cSig = sigToClos(sig);\n\
                 const dynFn = {{ $p: cSig, $m: [(env) => env[0].value + env[0].origin_scope] }};\n\
                 if (dynFn.$m[0](dynFn.$p) !== 49) throw new Error('dyn Fn Sig read failed');\n\
                 sig.value = 100;\n\
                 if (dynFn.$m[0](dynFn.$p) !== 107) throw new Error('Sig live alias failed');\n\
                 const np = {{ value: 11, label: 'dioxus' }};\n\
                 const cNp = nonpodToClos(np);\n\
                 if (cNp[0].value !== 11 || cNp[0].label !== 'dioxus') throw new Error('NonPodSig read failed');\n\
                 const cZst = sigToZstClos(sig);\n\
                 if (cZst.length !== 2 || cZst[0] !== undefined || cZst[1].value !== 100) throw new Error('ZST+Sig closure failed');\n\
                 const cCoro = sigToCoro(sig);\n\
                 if (cCoro[0].value !== 100 || cCoro[0].origin_scope !== 7) throw new Error('CoroutineClosure failed');\n\
                 const cell = [123];\n\
                 const cU32 = u32ToClos({{ $b: cell, $o: 0 }});\n\
                 if (cU32[0] !== 123) throw new Error('u32 closure read failed');\n\
                 cell[0] = 456;\n\
                 if (cU32[0] !== 456) throw new Error('u32 closure alias read failed');\n\
                 cU32[0] = 789;\n\
                 if (cell[0] !== 789) throw new Error('u32 closure alias write failed');\n\
                 const hCell = [321];\n\
                 const cHandle = handleToClos({{ $b: hCell, $o: 0 }});\n\
                 if (cHandle[0] !== 321) throw new Error('transparent Handle closure failed');\n\
                 const bCell = [77];\n\
                 const cU8 = u8ToClos({{ $b: bCell, $o: 0 }});\n\
                 if (cU8[0] !== 77) throw new Error('u8 closure failed');\n\
                 if (closToSig([sig]) !== sig) throw new Error('Closure -> Sig failed');\n\
                 if (closToSig(cSig) !== sig) throw new Error('Sig -> Closure -> Sig roundtrip failed');\n\
                 const rawArr = [55];\n\
                 const u32Slot = closToU32(rawArr);\n\
                 if (u32Slot.$b[u32Slot.$o] !== 55) throw new Error('Closure -> u32 read failed');\n\
                 u32Slot.$b[u32Slot.$o] = 66;\n\
                 if (rawArr[0] !== 66) throw new Error('Closure -> u32 write alias failed');\n\
                 let threwPadded = false;\n\
                 try {{ const x = paddedCast(np); void x[0]; }} catch (_e) {{ threwPadded = true; }}\n\
                 if (!threwPadded) throw new Error('padded closure cast must fail closed on standalone struct');\n\
                 let threwOff4 = false;\n\
                 try {{ const x = off4Cast(np); void x[0]; }} catch (_e) {{ threwOff4 = true; }}\n\
                 if (!threwOff4) throw new Error('offset-4 closure cast must fail closed on standalone struct');\n\
                 console.log('OK');\n",
                shim = crate::runtime_shim::SHIM,
            );
            let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
            assert!(
                out.status.success(),
                "[{profile:?}] stderr: {}\nstdout: {}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout),
            );
        }
    }

    #[test]
    fn closure_and_coroutine_closure_ref_casts_lower_and_execute_in_node() {
        use closure_cast_fixture::*;
        let interns = build_interns();

        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_SIG,
            T_CLOS_SIG,
        ));
        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_SIG,
            T_CORO_SIG,
        ));
        assert!(!has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_CLOS_SIG,
            T_TUP_SIG,
        ));
        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_CLOS_ZST_SIG,
            T_CLOS_SIG,
        ));
        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_CLOS_MALFORMED,
            T_CLOS_NONPOD,
        ));
        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_CLOS_NONPOD,
            T_ARR_U32_4,
        ));
        assert!(has_distinct_indirect_field_shape(
            &interns.types,
            &interns,
            None,
            T_CLOS_U32_ZST,
            T_ARR_U32_1,
        ));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 707,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: T_UNIT,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let summary = ItemSummary::synthetic_available(JsName::from("closure_cast_707"), None);
        for profile in [
            mires_object::opts::Profile::Dev,
            mires_object::opts::Profile::ReleaseSpeed,
        ] {
            verify_profile(&interns, &func, &summary, profile);
        }
    }

    #[test]
    fn has_distinct_indirect_field_shape_catches_direct_repr_nested_array_and_enum_mismatches() {
        use mires_object::jir::types::{
            EnumTagLayout, FloatWidth, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::new();
        let k_x = interns.intern_str("x");
        let k_y = interns.intern_str("y");
        let k_arr = interns.intern_str("arr");
        let k_f0 = interns.intern_str("_0");
        let k_a = interns.intern_str("A");
        let k_struct = interns.intern_str("S");
        let k_enum = interns.intern_str("E");
        let k_tag = interns.intern_str("TAG");

        const T_U8: TypeId = TypeId(1);
        const T_U32: TypeId = TypeId(2);
        const T_I32: TypeId = TypeId(3);
        const T_F32: TypeId = TypeId(4);
        const T_PAIR_U32: TypeId = TypeId(10);
        const T_PAIR_U32_B: TypeId = TypeId(11);
        const T_PAIR_I32: TypeId = TypeId(12);
        const T_PAIR_F32: TypeId = TypeId(13);
        const T_ARR_U32_2: TypeId = TypeId(20);
        const T_ARR_I32_2: TypeId = TypeId(21);
        const T_ARR_U8_8: TypeId = TypeId(22);
        const T_WRAP_ARR_U32: TypeId = TypeId(23);
        const T_WRAP_ARR_I32: TypeId = TypeId(24);
        const T_WRAP_ARR_U8: TypeId = TypeId(25);
        const T_CLOS_2U32: TypeId = TypeId(30);
        const T_ENUM_U32: TypeId = TypeId(40);
        const T_ENUM_I32: TypeId = TypeId(41);

        let mk = |id, kind, size, is_indirect| mk_test_type_desc(id, kind, size, is_indirect, None);
        let mk_struct = |id: TypeId, fields: Vec<FieldDescriptor>, size: u64| {
            mk(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 5,
                        local_hash: id.0 as u64,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: k_struct,
                        fields: mires_object::index_vec::IndexVec::from(fields),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                size,
                true,
            )
        };
        let mk_enum = |id: TypeId, payload_ty: TypeId| {
            let mut d = mk(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 5,
                        local_hash: id.0 as u64,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: k_a,
                                logical_discr: 0,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: FieldKey::Name(k_f0),
                                        ty: payload_ty,
                                        offset: 0,
                                    },
                                ]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: Some(k_tag),
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                8,
                true,
            );
            d.name = Some(k_enum);
            d.js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            d
        };

        for (id, signed, width, size) in [
            (T_U8, false, IntWidth::W8, 1),
            (T_U32, false, IntWidth::W32, 4),
            (T_I32, true, IntWidth::W32, 4),
        ] {
            interns.intern_type(mk(id, TypeKind::Integer { signed, width }, size, false));
        }
        interns.intern_type(mk(T_F32, TypeKind::Float(FloatWidth::F32), 4, false));

        for (id, ty) in [
            (T_PAIR_U32, T_U32),
            (T_PAIR_U32_B, T_U32),
            (T_PAIR_I32, T_I32),
            (T_PAIR_F32, T_F32),
        ] {
            interns.intern_type(mk_struct(
                id,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_x),
                        ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k_y),
                        ty,
                        offset: 4,
                    },
                ],
                8,
            ));
        }
        for (id, element, length) in [
            (T_ARR_U32_2, T_U32, 2),
            (T_ARR_I32_2, T_I32, 2),
            (T_ARR_U8_8, T_U8, 8),
        ] {
            interns.intern_type(mk(id, TypeKind::Array { element, length }, 8, true));
        }
        for (id, arr) in [
            (T_WRAP_ARR_U32, T_ARR_U32_2),
            (T_WRAP_ARR_I32, T_ARR_I32_2),
            (T_WRAP_ARR_U8, T_ARR_U8_8),
        ] {
            interns.intern_type(mk_struct(
                id,
                vec![FieldDescriptor {
                    key: FieldKey::Name(k_arr),
                    ty: arr,
                    offset: 0,
                }],
                8,
            ));
        }
        let mut clos = mk(
            T_CLOS_2U32,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 5,
                    local_hash: 1,
                },
                upvars: vec![T_U32, T_U32],
                fn_pointer_shim: None,
            },
            8,
            true,
        );
        clos.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: T_U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: T_U32,
                    offset: 4,
                },
            ]),
        );
        interns.intern_type(clos);
        interns.intern_type(mk_enum(T_ENUM_U32, T_U32));
        interns.intern_type(mk_enum(T_ENUM_I32, T_I32));

        let t = &interns.types;
        assert!(!has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_PAIR_U32,
            T_PAIR_U32_B
        ));
        assert!(has_distinct_indirect_field_shape(
            t, &interns, None, T_PAIR_U32, T_PAIR_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t, &interns, None, T_PAIR_F32, T_PAIR_U32
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_WRAP_ARR_U32,
            T_WRAP_ARR_U8
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_WRAP_ARR_U32,
            T_WRAP_ARR_I32
        ));
        assert!(!has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_CLOS_2U32,
            T_ARR_U32_2
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_CLOS_2U32,
            T_ARR_I32_2
        ));
        assert!(has_distinct_indirect_field_shape(
            t, &interns, None, T_ENUM_U32, T_ENUM_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t, &interns, None, T_ENUM_U32, T_PAIR_U32
        ));
    }

    mod nested_ptr_shape_fixture {
        use super::*;

        pub const T_U8: TypeId = TypeId(0);
        pub const T_U32: TypeId = TypeId(1);
        pub const T_I32: TypeId = TypeId(2);
        pub const T_PAIR_U32: TypeId = TypeId(3);
        pub const T_TUP_U32: TypeId = TypeId(4);
        pub const T_PTR_U32: TypeId = TypeId(5);
        pub const T_PTR_I32: TypeId = TypeId(6);
        pub const T_PTR_U8: TypeId = TypeId(7);
        pub const T_REF_PAIR: TypeId = TypeId(8);
        pub const T_REF_TUP: TypeId = TypeId(9);
        pub const T_SLICE_U32: TypeId = TypeId(10);
        pub const T_SLICE_I32: TypeId = TypeId(11);
        pub const T_REF_SLICE_U32: TypeId = TypeId(12);
        pub const T_REF_SLICE_I32: TypeId = TypeId(13);
        pub const T_REF_U32: TypeId = TypeId(14);
        pub const T_REF_I32: TypeId = TypeId(15);
        pub const T_OPT_REF_U32: TypeId = TypeId(16);
        pub const T_OPT_REF_I32: TypeId = TypeId(17);
        pub const T_S_PTR_U32: TypeId = TypeId(18);
        pub const T_S_PTR_I32: TypeId = TypeId(19);
        pub const T_S_PTR_U8: TypeId = TypeId(20);
        pub const T_S_REF_PAIR: TypeId = TypeId(21);
        pub const T_S_REF_TUP: TypeId = TypeId(22);
        pub const T_S_SLICE_U32: TypeId = TypeId(23);
        pub const T_S_SLICE_I32: TypeId = TypeId(24);
        pub const T_S_OPT_U32: TypeId = TypeId(25);
        pub const T_S_OPT_I32: TypeId = TypeId(26);
        pub const T_UNION_A: TypeId = TypeId(27);
        pub const T_UNION_B: TypeId = TypeId(28);
        pub const T_REC_A: TypeId = TypeId(29);
        pub const T_REC_B: TypeId = TypeId(30);
        pub const T_PTR_REC_A: TypeId = TypeId(31);
        pub const T_PTR_REC_B: TypeId = TypeId(32);

        pub fn build_interns() -> Interns {
            use mires_object::jir::types::{EnumTagLayout, VariantDescriptor, WireEnumRepr};
            let mut interns = Interns::default();
            let k_a = interns.intern_str("a");
            let k_b = interns.intern_str("b");
            let k_p = interns.intern_str("p");
            let k_tag = interns.intern_str("tag");
            let k_next = interns.intern_str("next");
            let k_none = interns.intern_str("None");
            let k_some = interns.intern_str("Some");
            let k_0 = interns.intern_str("_0");
            let k_name = interns.intern_str("S");

            let mk =
                |id, kind, size, is_indirect| mk_test_type_desc(id, kind, size, is_indirect, None);
            let mk_ptr = |id, kind, size, pf| mk_test_type_desc(id, kind, size, false, Some(pf));
            let mk_struct = |id: TypeId, fields: Vec<FieldDescriptor>, size: u64| {
                let mut d = mk(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 9,
                            local_hash: id.0 as u64,
                        },
                        args: vec![],
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Struct {
                            name: k_name,
                            fields: mires_object::index_vec::IndexVec::from(fields),
                            meta: mires_object::jir::types::StructMeta::default(),
                        },
                    },
                    size,
                    true,
                );
                d.name = Some(k_name);
                d
            };

            for (id, signed, width, size) in [
                (T_U8, false, IntWidth::W8, 1),
                (T_U32, false, IntWidth::W32, 4),
                (T_I32, true, IntWidth::W32, 4),
            ] {
                interns.intern_type(mk(id, TypeKind::Integer { signed, width }, size, false));
            }
            interns.intern_type(mk_struct(
                T_PAIR_U32,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_a),
                        ty: T_U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k_b),
                        ty: T_U32,
                        offset: 4,
                    },
                ],
                8,
            ));
            let mut d_tup = mk(T_TUP_U32, TypeKind::Tuple(vec![T_U32, T_U32]), 8, true);
            d_tup.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: T_U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: T_U32,
                        offset: 4,
                    },
                ]),
            );
            interns.intern_type(d_tup);
            for (id, pointee, raw, size, pf) in [
                (T_PTR_U32, T_U32, true, 4, PointerForm::Slot),
                (T_PTR_I32, T_I32, true, 4, PointerForm::Slot),
                (T_PTR_U8, T_U8, true, 4, PointerForm::Slot),
                (T_REF_PAIR, T_PAIR_U32, false, 4, PointerForm::Thin),
                (T_REF_TUP, T_TUP_U32, false, 4, PointerForm::Thin),
                (
                    T_REF_SLICE_U32,
                    T_SLICE_U32,
                    false,
                    8,
                    PointerForm::FatSlice,
                ),
                (
                    T_REF_SLICE_I32,
                    T_SLICE_I32,
                    false,
                    8,
                    PointerForm::FatSlice,
                ),
                (T_REF_U32, T_U32, false, 4, PointerForm::Slot),
                (T_REF_I32, T_I32, false, 4, PointerForm::Slot),
                (T_PTR_REC_A, T_REC_A, true, 4, PointerForm::Slot),
                (T_PTR_REC_B, T_REC_B, true, 4, PointerForm::Slot),
            ] {
                let kind = if raw {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }
                } else {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                };
                interns.intern_type(mk_ptr(id, kind, size, pf));
            }
            for (id, elem) in [(T_SLICE_U32, T_U32), (T_SLICE_I32, T_I32)] {
                let mut d = mk(id, TypeKind::Slice(elem), 0, true);
                d.layout = LayoutFacts::unknown(false);
                interns.intern_type(d);
            }
            for (id, ref_ty) in [(T_OPT_REF_U32, T_REF_U32), (T_OPT_REF_I32, T_REF_I32)] {
                let mut d = mk(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 9,
                            local_hash: id.0 as u64,
                        },
                        args: vec![ref_ty],
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Enum {
                            variants: mires_object::index_vec::IndexVec::from(vec![
                                VariantDescriptor {
                                    name: k_none,
                                    logical_discr: 0,
                                    fields: mires_object::index_vec::IndexVec::new(),
                                },
                                VariantDescriptor {
                                    name: k_some,
                                    logical_discr: 1,
                                    fields: mires_object::index_vec::IndexVec::from(vec![
                                        FieldDescriptor {
                                            key: FieldKey::Name(k_0),
                                            ty: ref_ty,
                                            offset: 0,
                                        },
                                    ]),
                                },
                            ]),
                            tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                            result_ok_variant: None,
                            tag_key: Some(k_tag),
                            meta: mires_object::jir::types::EnumMeta::default(),
                        },
                    },
                    4,
                    false,
                );
                d.name = Some(k_name);
                d.js.shape =
                    mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
                interns.intern_type(d);
                interns.types.set_specialized_enum_repr(
                    id,
                    mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                        none_variant: mires_object::jir::types::VariantIdx(0),
                        some_variant: mires_object::jir::types::VariantIdx(1),
                    },
                );
            }
            for (id, fty, fsz) in [
                (T_S_PTR_U32, T_PTR_U32, 4),
                (T_S_PTR_I32, T_PTR_I32, 4),
                (T_S_PTR_U8, T_PTR_U8, 4),
                (T_S_REF_PAIR, T_REF_PAIR, 4),
                (T_S_REF_TUP, T_REF_TUP, 4),
                (T_S_SLICE_U32, T_REF_SLICE_U32, 8),
                (T_S_SLICE_I32, T_REF_SLICE_I32, 8),
                (T_S_OPT_U32, T_OPT_REF_U32, 4),
                (T_S_OPT_I32, T_OPT_REF_I32, 4),
            ] {
                interns.intern_type(mk_struct(
                    id,
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_p),
                            ty: fty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_tag),
                            ty: T_U32,
                            offset: fsz,
                        },
                    ],
                    fsz + 4,
                ));
            }
            for (id, fty) in [(T_UNION_A, T_U32), (T_UNION_B, T_I32)] {
                let mut d = mk(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 9,
                            local_hash: id.0 as u64,
                        },
                        args: vec![],
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Union {
                            name: k_name,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(k_a),
                                    ty: fty,
                                    offset: 0,
                                },
                            ]),
                            opaque: false,
                        },
                    },
                    4,
                    true,
                );
                d.name = Some(k_name);
                interns.intern_type(d);
            }
            for (id, ptr_ty) in [(T_REC_A, T_PTR_REC_A), (T_REC_B, T_PTR_REC_B)] {
                interns.intern_type(mk_struct(
                    id,
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_next),
                            ty: ptr_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_tag),
                            ty: T_U32,
                            offset: 4,
                        },
                    ],
                    8,
                ));
            }
            interns
        }
    }

    #[test]
    fn has_distinct_indirect_field_shape_catches_nested_ptr_ref_slice_option_and_union() {
        use nested_ptr_shape_fixture::*;
        let interns = build_interns();
        let t = &interns.types;
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_S_PTR_U32,
            T_S_PTR_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_S_PTR_U8,
            T_S_PTR_U32
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_S_REF_PAIR,
            T_S_REF_TUP
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_S_SLICE_U32,
            T_S_SLICE_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_S_OPT_U32,
            T_S_OPT_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t, &interns, None, T_UNION_A, T_UNION_B
        ));
        assert!(!has_distinct_indirect_field_shape(
            t, &interns, None, T_REC_A, T_REC_B
        ));
    }

    mod unsized_tail_and_enum_shape_fixture {
        use super::*;
        use mires_object::jir::types::{
            EnumTagLayout, FieldIdx, JsShape, SpecializedEnumRepr, TransparentField,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        pub const T_U32: TypeId = TypeId(1);
        pub const T_I32: TypeId = TypeId(2);
        pub const T_DYN_FN_A: TypeId = TypeId(3);
        pub const T_DYN_FN_B: TypeId = TypeId(4);
        pub const T_DYN_OTHER: TypeId = TypeId(5);
        pub const T_DYN_AUTO: TypeId = TypeId(6);
        pub const T_SLICE_U32: TypeId = TypeId(7);
        pub const T_SLICE_I32: TypeId = TypeId(8);
        pub const T_ARC_INNER_A: TypeId = TypeId(10);
        pub const T_ARC_INNER_B: TypeId = TypeId(11);
        pub const T_ARC_INNER_OTHER: TypeId = TypeId(12);
        pub const T_ARC_INNER_AUTO: TypeId = TypeId(13);
        pub const T_ARC_INNER_BAD_HDR: TypeId = TypeId(14);
        pub const T_ARC_INNER_SLICE_U32: TypeId = TypeId(15);
        pub const T_ARC_INNER_SLICE_I32: TypeId = TypeId(16);
        pub const T_PTR_ARC_A: TypeId = TypeId(20);
        pub const T_PTR_ARC_B: TypeId = TypeId(21);
        pub const T_REF_ARC_A: TypeId = TypeId(22);
        pub const T_PTR_ARC_OTHER: TypeId = TypeId(23);
        pub const T_PTR_ARC_AUTO: TypeId = TypeId(24);
        pub const T_PTR_ARC_BAD_HDR: TypeId = TypeId(25);
        pub const T_PTR_ARC_SLICE_U32: TypeId = TypeId(26);
        pub const T_PTR_ARC_SLICE_I32: TypeId = TypeId(27);
        pub const T_PTR_DYN_A: TypeId = TypeId(30);
        pub const T_PTR_DYN_B: TypeId = TypeId(31);
        pub const T_PTR_DYN_OTHER: TypeId = TypeId(32);
        pub const T_WRAP_DYN_A: TypeId = TypeId(33);
        pub const T_WRAP_DYN_B: TypeId = TypeId(34);
        pub const T_OPT_WRAP_DYN_A: TypeId = TypeId(35);
        pub const T_OPT_WRAP_DYN_B: TypeId = TypeId(36);
        pub const T_OPT_PTR_DYN_A: TypeId = TypeId(37);
        pub const T_OPT_PTR_DYN_B: TypeId = TypeId(38);
        pub const T_OPT_PTR_DYN_OTHER: TypeId = TypeId(39);
        pub const T_SENT_A: TypeId = TypeId(40);
        pub const T_SENT_B: TypeId = TypeId(41);
        pub const T_SENT_BAD: TypeId = TypeId(42);
        pub const T_ERRBOX_A: TypeId = TypeId(43);
        pub const T_ERRBOX_B: TypeId = TypeId(44);
        pub const T_ERRBOX_BAD: TypeId = TypeId(45);
        pub const T_STORE_A: TypeId = TypeId(50);
        pub const T_STORE_B: TypeId = TypeId(51);
        pub const T_STORE_BAD_TRAMP: TypeId = TypeId(52);
        pub const T_STORE_BAD_REF: TypeId = TypeId(53);
        pub const T_STORE_BAD_HDR: TypeId = TypeId(54);
        pub const T_STORE_BAD_AUTO: TypeId = TypeId(55);
        pub const T_STORE_SLICE_U32: TypeId = TypeId(56);
        pub const T_STORE_SLICE_I32: TypeId = TypeId(57);
        pub const T_STORE_BAD_OPT: TypeId = TypeId(58);
        pub const T_STORE_SENT_A: TypeId = TypeId(59);
        pub const T_STORE_SENT_B: TypeId = TypeId(60);
        pub const T_STORE_SENT_BAD: TypeId = TypeId(61);
        pub const T_STORE_ERR_A: TypeId = TypeId(62);
        pub const T_STORE_ERR_B: TypeId = TypeId(63);
        pub const T_STORE_ERR_BAD: TypeId = TypeId(64);

        fn mk_struct(
            id: TypeId,
            k_name: mires_object::jir::interns::StrId,
            fields: Vec<FieldDescriptor>,
            size: u64,
        ) -> TypeDescriptor {
            let mut d = mk_test_type_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 11,
                        local_hash: id.0 as u64,
                    },
                    args: vec![],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: k_name,
                        fields: mires_object::index_vec::IndexVec::from(fields),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                size,
                true,
                None,
            );
            d.name = Some(k_name);
            d
        }

        fn intern_arc_and_dyn_types(
            interns: &mut Interns,
            k_name: mires_object::jir::interns::StrId,
            k_0: mires_object::jir::interns::StrId,
        ) {
            let k_strong = interns.intern_str("strong");
            let k_weak = interns.intern_str("weak");
            let k_data = interns.intern_str("data");
            let fn_def = DefinitionId {
                crate_id: 1,
                local_hash: 100,
            };
            let other_def = DefinitionId {
                crate_id: 1,
                local_hash: 200,
            };

            interns.intern_type(mk_test_type_desc(
                T_U32,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
                None,
            ));
            interns.intern_type(mk_test_type_desc(
                T_I32,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                4,
                false,
                None,
            ));
            for (id, principal) in [
                (T_DYN_FN_A, Some(fn_def)),
                (T_DYN_FN_B, Some(fn_def)),
                (T_DYN_OTHER, Some(other_def)),
                (T_DYN_AUTO, None),
            ] {
                let mut d = mk_test_type_desc(
                    id,
                    TypeKind::Dynamic {
                        principal: principal
                            .map(mires_object::jir::semantic::TraitRefKey::non_generic),
                        auto: vec![],
                    },
                    0,
                    true,
                    None,
                );
                d.layout = LayoutFacts::unknown(false);
                interns.intern_type(d);
            }
            for (id, elem) in [(T_SLICE_U32, T_U32), (T_SLICE_I32, T_I32)] {
                let mut d = mk_test_type_desc(id, TypeKind::Slice(elem), 0, true, None);
                d.layout = LayoutFacts::unknown(false);
                interns.intern_type(d);
            }

            let mk_arc_inner = |id: TypeId, hdr_ty: TypeId, tail_ty: TypeId| {
                let mut d = mk_struct(
                    id,
                    k_name,
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_strong),
                            ty: hdr_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_weak),
                            ty: T_U32,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_data),
                            ty: tail_ty,
                            offset: 8,
                        },
                    ],
                    8,
                );
                d.layout = LayoutFacts::unknown(false);
                d.js.shape = JsShape::UnsizedTail(TransparentField {
                    field: FieldIdx(2),
                    ty: tail_ty,
                });
                d
            };
            for (id, hdr, tail) in [
                (T_ARC_INNER_A, T_U32, T_DYN_FN_A),
                (T_ARC_INNER_B, T_U32, T_DYN_FN_B),
                (T_ARC_INNER_OTHER, T_U32, T_DYN_OTHER),
                (T_ARC_INNER_AUTO, T_U32, T_DYN_AUTO),
                (T_ARC_INNER_BAD_HDR, T_I32, T_DYN_FN_B),
                (T_ARC_INNER_SLICE_U32, T_U32, T_SLICE_U32),
                (T_ARC_INNER_SLICE_I32, T_U32, T_SLICE_I32),
            ] {
                interns.intern_type(mk_arc_inner(id, hdr, tail));
            }
            for (id, pointee, raw, pf) in [
                (T_PTR_ARC_A, T_ARC_INNER_A, true, PointerForm::FatTail),
                (T_PTR_ARC_B, T_ARC_INNER_B, true, PointerForm::FatTail),
                (T_REF_ARC_A, T_ARC_INNER_A, false, PointerForm::FatTail),
                (
                    T_PTR_ARC_OTHER,
                    T_ARC_INNER_OTHER,
                    true,
                    PointerForm::FatTail,
                ),
                (T_PTR_ARC_AUTO, T_ARC_INNER_AUTO, true, PointerForm::FatTail),
                (
                    T_PTR_ARC_BAD_HDR,
                    T_ARC_INNER_BAD_HDR,
                    true,
                    PointerForm::FatTail,
                ),
                (
                    T_PTR_ARC_SLICE_U32,
                    T_ARC_INNER_SLICE_U32,
                    true,
                    PointerForm::FatTail,
                ),
                (
                    T_PTR_ARC_SLICE_I32,
                    T_ARC_INNER_SLICE_I32,
                    true,
                    PointerForm::FatTail,
                ),
                (T_PTR_DYN_A, T_DYN_FN_A, true, PointerForm::FatDyn),
                (T_PTR_DYN_B, T_DYN_FN_B, true, PointerForm::FatDyn),
                (T_PTR_DYN_OTHER, T_DYN_OTHER, true, PointerForm::FatDyn),
            ] {
                let kind = if raw {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }
                } else {
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }
                };
                interns.intern_type(mk_test_type_desc(id, kind, 8, false, Some(pf)));
            }
            for (id, inner) in [(T_WRAP_DYN_A, T_PTR_DYN_A), (T_WRAP_DYN_B, T_PTR_DYN_B)] {
                interns.intern_type(mk_struct(
                    id,
                    k_name,
                    vec![FieldDescriptor {
                        key: FieldKey::Name(k_0),
                        ty: inner,
                        offset: 0,
                    }],
                    8,
                ));
            }
        }

        fn intern_specialized_enums(
            interns: &mut Interns,
            k_name: mires_object::jir::interns::StrId,
            k_0: mires_object::jir::interns::StrId,
        ) {
            let k_none = interns.intern_str("None");
            let k_some = interns.intern_str("Some");
            let k_ok = interns.intern_str("Ok");
            let k_err = interns.intern_str("Err");
            let k_tag = interns.intern_str("TAG");

            let intern_direct_opt =
                |interns: &mut Interns, id: TypeId, payload: TypeId, spec: SpecializedEnumRepr| {
                    let mut d = mk_test_type_desc(
                        id,
                        TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 11,
                                local_hash: id.0 as u64,
                            },
                            args: vec![payload],
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: mires_object::jir::types::AdtKind::Enum {
                                variants: mires_object::index_vec::IndexVec::from(vec![
                                    VariantDescriptor {
                                        name: k_none,
                                        logical_discr: 0,
                                        fields: mires_object::index_vec::IndexVec::new(),
                                    },
                                    VariantDescriptor {
                                        name: k_some,
                                        logical_discr: 1,
                                        fields: mires_object::index_vec::IndexVec::from(vec![
                                            FieldDescriptor {
                                                key: FieldKey::Name(k_0),
                                                ty: payload,
                                                offset: 0,
                                            },
                                        ]),
                                    },
                                ]),
                                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                                result_ok_variant: None,
                                tag_key: Some(k_tag),
                                meta: mires_object::jir::types::EnumMeta::default(),
                            },
                        },
                        8,
                        false,
                        None,
                    );
                    d.name = Some(k_name);
                    d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
                    interns.intern_type(d);
                    interns.types.set_specialized_enum_repr(id, spec);
                };

            let null_niche = SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            };
            let sent_niche = SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            };
            interns.types.set_sentinel_none(Some("$sn".to_owned()));
            interns.types.set_err_box_ctor(Some("$er".to_owned()));

            for (id, payload, spec) in [
                (T_OPT_WRAP_DYN_A, T_WRAP_DYN_A, null_niche),
                (T_OPT_WRAP_DYN_B, T_WRAP_DYN_B, null_niche),
                (T_OPT_PTR_DYN_A, T_PTR_DYN_A, null_niche),
                (T_OPT_PTR_DYN_B, T_PTR_DYN_B, null_niche),
                (T_OPT_PTR_DYN_OTHER, T_PTR_DYN_OTHER, null_niche),
                (T_SENT_A, T_PTR_DYN_A, sent_niche),
                (T_SENT_B, T_PTR_DYN_B, sent_niche),
                (T_SENT_BAD, T_PTR_DYN_OTHER, sent_niche),
            ] {
                intern_direct_opt(interns, id, payload, spec);
            }

            let err_box = SpecializedEnumRepr::ErrBox {
                ok_variant: VariantIdx(0),
                ok_field: FieldIdx(0),
                err_variant: VariantIdx(1),
                err_field: FieldIdx(0),
            };
            for (id, ok_ty, err_ty) in [
                (T_ERRBOX_A, T_PTR_DYN_A, T_U32),
                (T_ERRBOX_B, T_PTR_DYN_B, T_U32),
                (T_ERRBOX_BAD, T_PTR_DYN_B, T_I32),
            ] {
                let mut d = mk_test_type_desc(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 11,
                            local_hash: id.0 as u64,
                        },
                        args: vec![ok_ty, err_ty],
                        abi: mires_object::jir::types::NominalAbi::Rust,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Enum {
                            variants: mires_object::index_vec::IndexVec::from(vec![
                                VariantDescriptor {
                                    name: k_ok,
                                    logical_discr: 0,
                                    fields: mires_object::index_vec::IndexVec::from(vec![
                                        FieldDescriptor {
                                            key: FieldKey::Name(k_0),
                                            ty: ok_ty,
                                            offset: 0,
                                        },
                                    ]),
                                },
                                VariantDescriptor {
                                    name: k_err,
                                    logical_discr: 1,
                                    fields: mires_object::index_vec::IndexVec::from(vec![
                                        FieldDescriptor {
                                            key: FieldKey::Name(k_0),
                                            ty: err_ty,
                                            offset: 0,
                                        },
                                    ]),
                                },
                            ]),
                            tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                            result_ok_variant: Some(VariantIdx(0)),
                            tag_key: Some(k_tag),
                            meta: mires_object::jir::types::EnumMeta::default(),
                        },
                    },
                    12,
                    false,
                    None,
                );
                d.name = Some(k_name);
                d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
                interns.intern_type(d);
                interns.types.set_specialized_enum_repr(id, err_box);
            }
        }

        pub fn build_interns() -> Interns {
            let mut interns = Interns::default();
            let k_name = interns.intern_str("S");
            let k_0 = interns.intern_str("_0");
            let k_ptr = interns.intern_str("ptr");
            let k_limiter = interns.intern_str("limiter");
            let k_tramp = interns.intern_str("trampolines");

            intern_arc_and_dyn_types(&mut interns, k_name, k_0);
            intern_specialized_enums(&mut interns, k_name, k_0);

            for (id, tramp_ty, lim_ty) in [
                (T_STORE_A, T_PTR_ARC_A, T_OPT_WRAP_DYN_A),
                (T_STORE_B, T_PTR_ARC_B, T_OPT_WRAP_DYN_B),
                (T_STORE_BAD_TRAMP, T_PTR_ARC_OTHER, T_OPT_WRAP_DYN_B),
                (T_STORE_BAD_REF, T_REF_ARC_A, T_OPT_WRAP_DYN_A),
                (T_STORE_BAD_HDR, T_PTR_ARC_BAD_HDR, T_OPT_WRAP_DYN_B),
                (T_STORE_BAD_AUTO, T_PTR_ARC_AUTO, T_OPT_WRAP_DYN_B),
                (T_STORE_SLICE_U32, T_PTR_ARC_SLICE_U32, T_OPT_PTR_DYN_A),
                (T_STORE_SLICE_I32, T_PTR_ARC_SLICE_I32, T_OPT_PTR_DYN_B),
                (T_STORE_BAD_OPT, T_PTR_ARC_B, T_OPT_PTR_DYN_OTHER),
                (T_STORE_SENT_A, T_PTR_ARC_A, T_SENT_A),
                (T_STORE_SENT_B, T_PTR_ARC_B, T_SENT_B),
                (T_STORE_SENT_BAD, T_PTR_ARC_B, T_SENT_BAD),
            ] {
                interns.intern_type(mk_struct(
                    id,
                    k_name,
                    vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_tramp),
                            ty: tramp_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_limiter),
                            ty: lim_ty,
                            offset: 8,
                        },
                    ],
                    16,
                ));
            }
            for (id, err_ty) in [
                (T_STORE_ERR_A, T_ERRBOX_A),
                (T_STORE_ERR_B, T_ERRBOX_B),
                (T_STORE_ERR_BAD, T_ERRBOX_BAD),
            ] {
                interns.intern_type(mk_struct(
                    id,
                    k_name,
                    vec![FieldDescriptor {
                        key: FieldKey::Name(k_ptr),
                        ty: err_ty,
                        offset: 0,
                    }],
                    12,
                ));
            }
            interns
        }
    }

    #[test]
    fn has_distinct_indirect_field_shape_handles_unsized_tail_structs_and_specialized_direct_enums()
    {
        use unsized_tail_and_enum_shape_fixture::*;
        let interns = build_interns();
        let t = &interns.types;
        // Matching `ArcInner<dyn Fn>` wide pointers + 8-byte `NullNiche` over struct/wide-ptr share
        // identical JS runtime representations (type-erased generic store transmute pattern).
        assert!(!has_distinct_indirect_field_shape(
            t, &interns, None, T_STORE_A, T_STORE_B
        ));
        assert!(!has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_SENT_A,
            T_STORE_SENT_B
        ));
        assert!(!has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_ERR_A,
            T_STORE_ERR_B
        ));

        // Fail closed on mismatched trait principal, auto-only dyn, ref-vs-raw wide ptr, prefix
        // header mismatch, slice tail element repr mismatch, and niche/ErrBox payload mismatches.
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_A,
            T_STORE_BAD_TRAMP
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_A,
            T_STORE_BAD_REF
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_A,
            T_STORE_BAD_HDR
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_A,
            T_STORE_BAD_AUTO
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_SLICE_U32,
            T_STORE_SLICE_I32
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_A,
            T_STORE_BAD_OPT
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_SENT_A,
            T_STORE_SENT_BAD
        ));
        assert!(has_distinct_indirect_field_shape(
            t,
            &interns,
            None,
            T_STORE_ERR_A,
            T_STORE_ERR_BAD
        ));
    }

    #[test]
    fn maybe_uninit_struct_to_offset0_usize_cast_uses_uninit_cast_and_runs_in_node() {
        const T_USIZE: TypeId = TypeId(1);
        const T_OPAQUE: TypeId = TypeId(2);
        const T_RRB: TypeId = TypeId(3);
        const T_MU_RRB: TypeId = TypeId(4);
        const T_PTR_MU_RRB: TypeId = TypeId(5);
        const T_PTR_RRB: TypeId = TypeId(6);
        const T_PTR_USIZE: TypeId = TypeId(7);

        let mut interns = Interns::new();
        let s_opaque = interns.intern_str("NodeHandle");
        let s_rrb = interns.intern_str("RRB");
        let s_mu = interns.intern_str("MaybeUninit");
        let f_length = interns.intern_str("length");
        let f_level = interns.intern_str("middle_level");
        let f_handle = interns.intern_str("handle");

        interns.intern_type(mk_test_type_desc(
            T_USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_OPAQUE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 900,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opaque,
                    fields: IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            20,
            true,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_RRB,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 901,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rrb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_length),
                            ty: T_USIZE,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_level),
                            ty: T_USIZE,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_handle),
                            ty: T_OPAQUE,
                            offset: 8,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            28,
            true,
            None,
        ));
        let mut mu_desc = mk_test_type_desc(
            T_MU_RRB,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 902,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: T_RRB,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            28,
            true,
            None,
        );
        mu_desc.js.peeled = T_RRB;
        mu_desc.js.crosses_transparent_union = true;
        mu_desc.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: T_RRB,
        });
        interns.intern_type(mu_desc);
        for (id, pointee) in [
            (T_PTR_MU_RRB, T_MU_RRB),
            (T_PTR_RRB, T_RRB),
            (T_PTR_USIZE, T_USIZE),
        ] {
            interns.intern_type(mk_test_type_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
                4,
                false,
                Some(PointerForm::Slot),
            ));
        }

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 903,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: T_USIZE,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("mu_rrb_cast"), None);
        let mut cx = super::super::JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        let mu_cast = jsast::expr_to_string(
            &cx.cast_pointer(T_MU_RRB, T_USIZE, jsast::id("p"))
                .expect("MaybeUninit<RRB> -> *const usize lowers"),
        );
        assert!(
            mu_cast.contains("__rt.uninit_cast(")
                && mu_cast.contains("28, 4, ($p) => __rt.prefix($p, \"length\", 28)"),
            "*const MaybeUninit<RRB> -> *const usize must guard uninit storage via __rt.uninit_cast:\n{mu_cast}"
        );

        let init_cast = jsast::expr_to_string(
            &cx.cast_pointer(T_RRB, T_USIZE, jsast::id("p"))
                .expect("RRB -> *const usize lowers"),
        );
        assert_eq!(
            init_cast, "__rt.prefix(p, \"length\", 28)",
            "non-union *const RRB -> *const usize must stay direct __rt.prefix:\n{init_cast}"
        );

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{shim}
const castMu = (p) => ({mu_cast});

// 1. Uninitialized MaybeUninit<RRB> (`data === undefined`) gets a numeric-offset scratch slot
//    shared across writes and reads, supporting `.add(1)` cleanly!
const inlineObj = {{ data: undefined }};
const pUninit = {{ $b: inlineObj, $o: "data" }};
const wPtr = castMu(pUninit);
assert.equal(typeof wPtr.$o, "number");
assert.equal(wPtr.$pr, undefined);
wPtr.$b[wPtr.$o] = 3;
wPtr.$b[wPtr.$o + 1] = 99;
const rPtr = castMu(pUninit);
assert.equal(rPtr.$b[rPtr.$o], 3);
assert.equal(rPtr.$b[rPtr.$o + 1], 99);

// 2. Initialized MaybeUninit<RRB> falls back to __rt.prefix and reads `length` cleanly.
const initSlot = {{ $b: [{{ length: 42, middle_level: 1, handle: {{}} }}], $o: 0 }};
const pInit = castMu(initSlot);
assert.equal(pInit.$b[pInit.$o], 42);
assert.strictEqual(__rt.unproject(pInit, "length", 4, 28), initSlot);
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node execution test for r07/r09 reverse prefix casts across arrays, byte-layout unions, bool, and f64"
    )]
    fn repr_c_reverse_prefix_casts_from_array_byte_layout_union_bool_and_f64_execute_in_node() {
        // Regression test for r07 (`*mut [u32; 2] -> *mut WithArr`) and r09
        // (`*mut Pod8 -> *mut WithUnion`, `*mut bool -> *mut WithBool`,
        // `*mut f64 -> *mut WithF64`), verifying both valid unprojection to the enclosing
        // struct and fail-closed rejection on standalone values.
        const T_U8: TypeId = TypeId(1);
        const T_U32: TypeId = TypeId(2);
        const T_U64: TypeId = TypeId(3);
        const T_BOOL: TypeId = TypeId(4);
        const T_F64: TypeId = TypeId(5);
        const T_ARR_U32_2: TypeId = TypeId(6);
        const T_ARR_U8_8: TypeId = TypeId(7);
        const T_POD8: TypeId = TypeId(8);
        const T_WITH_ARR: TypeId = TypeId(9);
        const T_WITH_UNION: TypeId = TypeId(10);
        const T_WITH_BOOL: TypeId = TypeId(11);
        const T_WITH_F64: TypeId = TypeId(12);

        let mut interns = Interns::default();
        let s_a = interns.intern_str("a");
        let s_u = interns.intern_str("u");
        let s_b = interns.intern_str("b");
        let s_f = interns.intern_str("f");
        let s_tail = interns.intern_str("tail");
        let s_val = interns.intern_str("val");
        let s_bytes = interns.intern_str("bytes");
        let s_pod8 = interns.intern_str("Pod8");
        let s_with_arr = interns.intern_str("WithArr");
        let s_with_union = interns.intern_str("WithUnion");
        let s_with_bool = interns.intern_str("WithBool");
        let s_with_f64 = interns.intern_str("WithF64");

        interns.intern_type(mk_test_type_desc(
            T_U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_U64,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
            None,
        ));
        interns.intern_type(mk_test_type_desc(T_BOOL, TypeKind::Bool, 1, false, None));
        interns.intern_type(mk_test_type_desc(
            T_F64,
            TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            8,
            false,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_ARR_U32_2,
            TypeKind::Array {
                element: T_U32,
                length: 2,
            },
            8,
            true,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_ARR_U8_8,
            TypeKind::Array {
                element: T_U8,
                length: 8,
            },
            8,
            true,
            None,
        ));
        interns.intern_type(mk_test_type_desc(
            T_POD8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::C,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_pod8,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: T_U64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_bytes),
                            ty: T_ARR_U8_8,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            8,
            true,
            None,
        ));
        let mk_repr_c_struct =
            |id: TypeId, hash: u64, name, f0_key, f0_ty: TypeId, f1_ty: TypeId, f1_off: u64, sz| {
                mk_test_type_desc(
                    id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 3,
                            local_hash: hash,
                        },
                        args: Vec::new(),
                        abi: mires_object::jir::types::NominalAbi::C,
                        boundary: mires_object::jir::types::PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_key),
                                    ty: f0_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_tail),
                                    ty: f1_ty,
                                    offset: f1_off,
                                },
                            ]),
                            meta: mires_object::jir::types::StructMeta::default(),
                        },
                    },
                    sz,
                    true,
                    None,
                )
            };
        interns.intern_type(mk_repr_c_struct(
            T_WITH_ARR,
            2,
            s_with_arr,
            s_a,
            T_ARR_U32_2,
            T_U64,
            8,
            16,
        ));
        interns.intern_type(mk_repr_c_struct(
            T_WITH_UNION,
            3,
            s_with_union,
            s_u,
            T_POD8,
            T_U64,
            8,
            16,
        ));
        interns.intern_type(mk_repr_c_struct(
            T_WITH_BOOL,
            4,
            s_with_bool,
            s_b,
            T_BOOL,
            T_U32,
            4,
            8,
        ));
        interns.intern_type(mk_repr_c_struct(
            T_WITH_F64, 5, s_with_f64, s_f, T_F64, T_U32, 8, 16,
        ));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: T_U32,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let summary = ItemSummary::synthetic_available(JsName::from("r07_r09_prefix"), None);

        for profile in [
            mires_object::opts::Profile::Dev,
            mires_object::opts::Profile::ReleaseSpeed,
        ] {
            let opts = crate::opts::Opts::for_profile(profile);
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
            let mut cx = super::super::JsCx::new(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                None,
            );
            let arr_js = jsast::expr_to_string(
                &cx.cast_pointer(T_ARR_U32_2, T_WITH_ARR, jsast::id("p"))
                    .expect("r07 arr -> WithArr lowers"),
            );
            let union_js = jsast::expr_to_string(
                &cx.cast_pointer(T_POD8, T_WITH_UNION, jsast::id("p"))
                    .expect("r09 Pod8 -> WithUnion lowers"),
            );
            let bool_js = jsast::expr_to_string(
                &cx.cast_pointer(T_BOOL, T_WITH_BOOL, jsast::id("p"))
                    .expect("r09 bool -> WithBool lowers"),
            );
            let f64_js = jsast::expr_to_string(
                &cx.cast_pointer(T_F64, T_WITH_F64, jsast::id("p"))
                    .expect("r09 f64 -> WithF64 lowers"),
            );
            assert!(
                arr_js.contains("__rt.unproject(") && !arr_js.contains("mires cannot cast"),
                "[{profile:?}] r07 [u32; 2] -> WithArr must lower to __rt.unproject: {arr_js}"
            );
            assert!(
                union_js.contains("__rt.unproject(") && !union_js.contains("pod_unbyte_view"),
                "[{profile:?}] r09 Pod8 -> WithUnion must lower to __rt.unproject: {union_js}"
            );
            assert!(
                bool_js.contains("__rt.pod_unproject_or("),
                "[{profile:?}] r09 bool -> WithBool must lower to __rt.pod_unproject_or: {bool_js}"
            );
            assert!(
                f64_js.contains("__rt.unproject("),
                "[{profile:?}] r09 f64 -> WithF64 must lower to __rt.unproject: {f64_js}"
            );
            assert!(
                cx.state.zombies.is_empty(),
                "[{profile:?}] valid reverse prefix casts must emit zero zombies"
            );

            let shim = mires_runtime::runtime_shim::SHIM;
            let script = format!(
                r#"'use strict';
const assert = require('node:assert/strict');
{shim}
const arrToOuter = (p) => ({arr_js});
const unionToOuter = (p) => ({union_js});
const boolToOuter = (p) => ({bool_js});
const f64ToOuter = (p) => ({f64_js});

// r07: tracked `&mut w.a` unprojects back to `w` and mutates `w.tail`.
const wArr = {{ a: new Uint32Array([10, 20]), tail: 300n }};
const pArr = __rt.box(__rt._track_field(wArr, "a", 0, 16));
const backArr = arrToOuter(pArr);
backArr.$b[backArr.$o].tail += 1n;
assert.equal(wArr.tail, 301n);

// r07 fail-closed: standalone [u32; 2] must not fabricate WithArr.
let threwArr = false;
try {{ const bad = arrToOuter(__rt.box(new Uint32Array([1, 2]))); void bad.$b[bad.$o].tail; }} catch (_) {{ threwArr = true; }}
assert.ok(threwArr, "standalone [u32; 2] -> WithArr must fail closed");

// r09: BYTE_LAYOUT union field slot unprojects back to `wu` and mutates `wu.tail`.
const wu = {{ u: new Uint8Array([0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]), tail: 999n }};
const pUnion = {{ $b: wu, $o: "u", $bo: 0 }};
const backUnion = unionToOuter(pUnion);
backUnion.$b[backUnion.$o].tail += 1n;
assert.equal(wu.tail, 1000n);

// r09 fail-closed: standalone Pod8 must not silently allow out-of-bounds tail write.
let threwUnion = false;
try {{ const bad = unionToOuter(__rt.box(new Uint8Array(8))); void bad.$b[bad.$o].tail; }} catch (_) {{ threwUnion = true; }}
assert.ok(threwUnion, "standalone Pod8 -> WithUnion must fail closed");

// r09: bool and f64 field-0 slots unproject back to containing structs.
const wb = {{ b: false, tail: 55 }};
const backBool = boolToOuter({{ $b: wb, $o: "b", $bo: 0 }});
backBool.$b[backBool.$o].tail += 100;
assert.equal(wb.tail, 155);

const wf = {{ f: -7.25, tail: 77 }};
const backF64 = f64ToOuter({{ $b: wf, $o: "f", $bo: 0 }});
backF64.$b[backF64.$o].tail += 200;
assert.equal(wf.tail, 277);
"#
            );
            let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
            assert!(
                out.status.success(),
                "[{profile:?}] node failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
