//! 64-bit integer pair, pair-array, fused div/rem, and scalarized `NullNicheI64` lowering.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, Root, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use mires_object::jir::types::{AdtKind, FieldKey, TypeKind};

use super::super::call::Lowered;
use super::super::{decline, JsCx, Res};

impl<'a> JsCx<'a> {
    pub(super) fn try_pair_array_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.pair_arrays().is_empty() {
            return Ok(None);
        }
        if let OpKind::Drop {
            root,
            path,
            glue: mires_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            let tracked = match root {
                Root::Cell(c) => self
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(*c))
                    .is_some(),
                Root::Value(v) if path.is_empty() => {
                    let pa = self.pair_arrays();
                    pa.arrays
                        .contains_key(&super::super::i64_pair::PairArrayRoot::Value(*v))
                        || pa.whole_val_aliases.contains_key(v)
                        || pa.whole_ptrs.contains_key(v)
                        || pa.elem_ptrs.contains_key(v)
                        || pa.virtual_inits.contains(v)
                        || pa.pair_array_transfers.contains_key(v)
                        || pa.flat_meta_slices.contains_key(v)
                        || pa.dead_wrappers.contains(v)
                }
                _ => false,
            };
            if tracked {
                return Ok(Some(Vec::new()));
            }
        }
        if let Some(res) = op.result {
            let pa = self.pair_arrays();
            if pa.virtual_inits.contains(&res)
                || pa.whole_val_aliases.contains_key(&res)
                || pa.whole_ptrs.contains_key(&res)
                || pa.pair_array_transfers.contains_key(&res)
                || pa.flat_meta_slices.contains_key(&res)
                || pa.dead_wrappers.contains(&res)
            {
                return Ok(Some(Vec::new()));
            }
            if let Some(&(lhs_idx, rhs_idx, is_unsigned)) = pa.flat_ptr_diffs.get(&res) {
                return self
                    .emit_flat_ptr_diff(res, lhs_idx, rhs_idx, is_unsigned)
                    .map(Some);
            }
            if let Some(&(bin_op, lhs_idx, rhs_idx)) = pa.flat_ptr_cmps.get(&res) {
                return self
                    .emit_flat_ptr_cmp(res, bin_op, lhs_idx, rhs_idx)
                    .map(Some);
            }
            if let Some(&src_root) = pa.flat_pack_transfers.get(&res) {
                return self
                    .emit_pack_pair_array_to_interleaved(res, src_root)
                    .map(Some);
            }
            if pa.elem_ptrs.contains_key(&res) {
                return self.try_emit_dyn_elem_ptr_init(res);
            }
            if let Some(info) = pa
                .get(super::super::i64_pair::PairArrayRoot::Value(res))
                .cloned()
            {
                return self
                    .emit_pair_array_init_from_op(
                        &super::super::i64_pair::ResolvedPairArrayInfo::Local(info),
                        op,
                        res,
                    )
                    .map(Some);
            }
            if let OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } = &op.kind
            {
                let has_dead_field = fields
                    .iter()
                    .any(|f| pa.whole_ptrs.contains_key(f) || pa.flat_meta_slices.contains_key(f));
                if has_dead_field {
                    return self
                        .emit_pair_array_dead_field_aggregate(
                            res,
                            *ty,
                            *variant,
                            *active_field,
                            fields,
                        )
                        .map(Some);
                }
            }
            if let OpKind::Deref(ptr) = &op.kind {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_read(res, elem_ptr).map(Some);
                }
            }
            if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                match self.interns.str(*name) {
                    Some("read_via_copy") if args.len() == 1 => {
                        if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(&args[0]) {
                            return self.emit_pair_array_elem_read(res, elem_ptr).map(Some);
                        }
                    }
                    Some("write_via_move") if args.len() == 2 => {
                        if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(&args[0]) {
                            let stmts = self.emit_pair_array_elem_write(elem_ptr, args[1])?;
                            return self
                                .bind_scalar_result(res, stmts, jsast::undefined(), false)
                                .map(Some);
                        }
                        let pa = self.pair_arrays();
                        if pa.dead_wrappers.contains(&args[0])
                            && (pa.flat_meta_slices.contains_key(&args[1])
                                || pa.whole_ptrs.contains_key(&args[1]))
                        {
                            return self
                                .bind_scalar_result(res, Vec::new(), jsast::undefined(), false)
                                .map(Some);
                        }
                    }
                    Some("forget")
                        if args.len() == 1
                            && self.pair_arrays().dead_wrappers.contains(&args[0]) =>
                    {
                        return self
                            .bind_scalar_result(res, Vec::new(), jsast::undefined(), false)
                            .map(Some);
                    }
                    _ => {}
                }
            }
            let meta_ptr = match &op.kind {
                OpKind::Unary {
                    op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                    v,
                    ..
                } => Some(*v),
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("ptr_metadata") =>
                {
                    args.first().copied()
                }
                _ => None,
            };
            if let Some(ptr) = meta_ptr {
                if let Some(&len) = self.pair_arrays().flat_meta_slices.get(&ptr) {
                    return self
                        .bind_scalar_result(res, Vec::new(), jsast::num(len as f64), false)
                        .map(Some);
                }
                if let Some(&root) = self.pair_arrays().whole_ptrs.get(&ptr) {
                    if let Some(info) = self.pair_arrays().get(root) {
                        let ptr_ty = self.ty_of(ptr)?;
                        let meta_expr = if matches!(
                            super::super::value::pointee_of(self.table, ptr_ty).and_then(|pt| {
                                super::super::value::kind(self.table, self.table.peeled(pt))
                            }),
                            Some(TypeKind::Slice(_))
                        ) {
                            jsast::num(info.len as f64)
                        } else {
                            jsast::undefined()
                        };
                        return self
                            .bind_scalar_result(res, Vec::new(), meta_expr, false)
                            .map(Some);
                    }
                }
            }
            return Ok(None);
        }
        self.try_pair_array_effect_op_stmts(op)
    }

    fn try_pair_array_effect_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        match &op.kind {
            OpKind::CellAlloc(cell) => {
                if let Some(info) = self
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(*cell))
                    .cloned()
                {
                    if !info.skip_alloc_init {
                        match &info.storage {
                            super::super::i64_pair::PairArrayStorage::ScalarSlots { .. } => {}
                            super::super::i64_pair::PairArrayStorage::TypedArrays {
                                lo_arr,
                                hi_arr,
                            } => {
                                let alloc = || {
                                    jsast::new(
                                        jsast::id("Int32Array"),
                                        vec![jsast::num(info.len as f64)],
                                    )
                                };
                                return Ok(Some(vec![
                                    jsast::assign_stmt(jsast::AssignTarget::ident(lo_arr), alloc()),
                                    jsast::assign_stmt(jsast::AssignTarget::ident(hi_arr), alloc()),
                                ]));
                            }
                            super::super::i64_pair::PairArrayStorage::InterleavedTypedArray {
                                arr,
                            } => {
                                return Ok(Some(vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident(arr),
                                    jsast::new(
                                        jsast::id("Int32Array"),
                                        vec![jsast::num((info.len * 2) as f64)],
                                    ),
                                )]));
                            }
                        }
                    }
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::CellStore { cell, v } => {
                if let Some(info) = self
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(*cell))
                    .cloned()
                {
                    return self
                        .emit_pair_array_whole_store(
                            &super::super::i64_pair::ResolvedPairArrayInfo::Local(info),
                            *v,
                        )
                        .map(Some);
                }
                let pa = self.pair_arrays();
                if pa.flat_meta_slices.contains_key(v) || pa.whole_ptrs.contains_key(v) {
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::SetField { v, .. } => {
                let pa = self.pair_arrays();
                if pa.flat_meta_slices.contains_key(v) || pa.whole_ptrs.contains_key(v) {
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_write(elem_ptr, *v).map(Some);
                }
                if let Some(&root) = self.pair_arrays().whole_ptrs.get(ptr) {
                    if let Some(info) = self.pair_arrays().get(root).cloned() {
                        return self
                            .emit_pair_array_whole_store(
                                &super::super::i64_pair::ResolvedPairArrayInfo::Local(info),
                                *v,
                            )
                            .map(Some);
                    }
                }
                if let Some(&flat_key) = self.pair_arrays().flat_whole_ptrs.get(ptr) {
                    if let Some(&flat_info) = self.pair_arrays().flat_refs.get(&flat_key) {
                        return self
                            .emit_pair_array_whole_store(
                                &super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(
                                    flat_info,
                                ),
                                *v,
                            )
                            .map(Some);
                    }
                }
                let pa = self.pair_arrays();
                if pa.dead_wrappers.contains(ptr)
                    && (pa.flat_meta_slices.contains_key(v) || pa.whole_ptrs.contains_key(v))
                {
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2 && self.interns.str(*name) == Some("write_via_move") =>
            {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(&args[0]) {
                    return self.emit_pair_array_elem_write(elem_ptr, args[1]).map(Some);
                }
                let pa = self.pair_arrays();
                if pa.dead_wrappers.contains(&args[0])
                    && (pa.flat_meta_slices.contains_key(&args[1])
                        || pa.whole_ptrs.contains_key(&args[1]))
                {
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && self.interns.str(*name) == Some("forget")
                    && self.pair_arrays().dead_wrappers.contains(&args[0]) =>
            {
                return Ok(Some(Vec::new()));
            }
            _ => {}
        }
        Ok(None)
    }

    fn try_emit_dyn_elem_ptr_init(&mut self, res: ValueId) -> Res<Option<Vec<Stmt>>> {
        let Some(init) = self.pair_arrays().dyn_ptr_inits.get(&res).copied() else {
            return Ok(Some(Vec::new()));
        };
        if matches!(init, super::super::i64_pair::DynElemPtrInit::NormalOp) {
            return Ok(None);
        }
        let idx_expr = match init {
            super::super::i64_pair::DynElemPtrInit::Const(k) => jsast::num(k as f64),
            super::super::i64_pair::DynElemPtrInit::FromIndexValue(iv) => self.expr_of(iv)?,
            super::super::i64_pair::DynElemPtrInit::FromCapturedPtr(pv) => {
                jsast::id(self.captured_pair_elem_var(pv)?)
            }
            super::super::i64_pair::DynElemPtrInit::Offset { base, delta } => {
                let base_expr = self.pair_array_elem_index_expr(base)?;
                let delta_expr = self.expr_of(delta)?;
                super::super::value::simplify_i32_wrap(jsast::binary(
                    jsast::BinOp::Add,
                    base_expr,
                    delta_expr,
                ))
            }
            super::super::i64_pair::DynElemPtrInit::NormalOp => unreachable!(),
        };
        if self.is_inline(res) {
            let mut stmts = Vec::new();
            let cached = if expr_reads_heap(&idx_expr) {
                let (bind, tmp) = self.temp(idx_expr);
                stmts.push(bind);
                tmp
            } else {
                idx_expr
            };
            self.cache_expr(res, cached);
            return Ok(Some(stmts));
        }
        let dst = self.captured_pair_elem_var(res)?;
        Ok(Some(vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(dst),
            idx_expr,
        )]))
    }

    fn emit_flat_ptr_diff(
        &mut self,
        res: ValueId,
        lhs_idx: super::super::i64_pair::PairArrayElemIndex,
        rhs_idx: super::super::i64_pair::PairArrayElemIndex,
        is_unsigned: bool,
    ) -> Res<Vec<Stmt>> {
        let lhs = self.pair_array_elem_index_expr(lhs_idx)?;
        let rhs = self.pair_array_elem_index_expr(rhs_idx)?;
        let diff = jsast::binary(jsast::BinOp::Sub, lhs, rhs);
        let expr = if !is_unsigned || self.uses_i32_wrap(res) {
            super::super::value::simplify_i32_wrap(diff)
        } else {
            super::super::value::simplify_u32_wrap(diff)
        };
        self.bind_scalar_result(res, Vec::new(), expr, false)
    }

    fn emit_flat_ptr_cmp(
        &mut self,
        res: ValueId,
        bin_op: BinaryOp,
        lhs_idx: super::super::i64_pair::PairArrayElemIndex,
        rhs_idx: super::super::i64_pair::PairArrayElemIndex,
    ) -> Res<Vec<Stmt>> {
        let lhs = self.pair_array_elem_index_expr(lhs_idx)?;
        let rhs = self.pair_array_elem_index_expr(rhs_idx)?;
        let js_op = match bin_op {
            BinaryOp::Eq => jsast::BinOp::StrictEq,
            BinaryOp::Ne => jsast::BinOp::StrictNe,
            BinaryOp::Lt => jsast::BinOp::Lt,
            BinaryOp::Le => jsast::BinOp::Le,
            BinaryOp::Gt => jsast::BinOp::Gt,
            BinaryOp::Ge => jsast::BinOp::Ge,
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    "unsupported flat pointer comparison operator",
                ));
            }
        };
        let expr = jsast::binary(js_op, lhs, rhs);
        self.bind_scalar_result(res, Vec::new(), expr, false)
    }

    fn emit_pack_pair_array_to_interleaved(
        &mut self,
        res: ValueId,
        src_root: super::super::i64_pair::PairArrayRoot,
    ) -> Res<Vec<Stmt>> {
        use super::super::i64_pair::{PairArrayStorage as Storage, ResolvedPairArrayInfo as Info};
        let src = self.pair_arrays().resolve(src_root).ok_or_else(|| {
            decline(
                OpClass::Place,
                "missing pair-array source for flat pack transfer",
            )
        })?;
        match src {
            Info::Local(local) => match &local.storage {
                Storage::ScalarSlots { slots } => {
                    let mut lanes = Vec::with_capacity(local.len * 2);
                    for k in 0..local.len {
                        match slots.get(&k) {
                            Some((lo_name, hi_name)) => {
                                lanes.push(jsast::id(lo_name));
                                lanes.push(jsast::id(hi_name));
                            }
                            None => {
                                lanes.push(jsast::num(0.0));
                                lanes.push(jsast::num(0.0));
                            }
                        }
                    }
                    let expr = jsast::new(jsast::id("Int32Array"), vec![jsast::array(lanes)]);
                    self.bind_scalar_result(res, Vec::new(), expr, false)
                }
                Storage::TypedArrays { lo_arr, hi_arr } => {
                    let alloc = jsast::new(
                        jsast::id("Int32Array"),
                        vec![jsast::num((local.len * 2) as f64)],
                    );
                    if !self.is_inline(res) {
                        if let Some(name) = self.name_of(res).map(str::to_owned) {
                            let mut stmts = vec![jsast::assign_stmt(
                                jsast::AssignTarget::ident(name.clone()),
                                alloc,
                            )];
                            super::super::i64_pair::emit_pack_typed_arrays_to_interleaved(
                                self,
                                &mut stmts,
                                jsast::id(name),
                                local.len,
                                lo_arr,
                                hi_arr,
                            );
                            return Ok(stmts);
                        }
                    }
                    let mut stmts = Vec::new();
                    let (bind, tmp) = self.temp(alloc);
                    stmts.push(bind);
                    super::super::i64_pair::emit_pack_typed_arrays_to_interleaved(
                        self,
                        &mut stmts,
                        tmp.clone(),
                        local.len,
                        lo_arr,
                        hi_arr,
                    );
                    self.bind_scalar_result(res, stmts, tmp, false)
                }
                Storage::InterleavedTypedArray { arr } => {
                    if self.pair_arrays().flat_pack_move_ok.contains(&res) {
                        self.bind_scalar_result(res, Vec::new(), jsast::id(arr), false)
                    } else {
                        let slice_expr = jsast::method_call(jsast::id(arr), "slice", Vec::new());
                        if self.is_inline(res) {
                            // Eagerly snapshot at `res`'s def site so a later mutation of `arr`
                            // before `res`'s inlined use site cannot corrupt the copied value.
                            let (bind, tmp) = self.temp(slice_expr);
                            self.bind_scalar_result(res, vec![bind], tmp, false)
                        } else {
                            self.bind_scalar_result(res, Vec::new(), slice_expr, false)
                        }
                    }
                }
            },
            Info::InterleavedInt32(flat) => {
                let arr = self.flat_ref_arr_expr(flat.backing)?;
                let cloned = jsast::method_call(arr, "slice", Vec::new());
                self.bind_scalar_result(res, Vec::new(), cloned, false)
            }
        }
    }

    fn emit_pair_array_dead_field_aggregate(
        &mut self,
        res: ValueId,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) -> Res<Vec<Stmt>> {
        if variant == 0 && active_field.is_none() && self.struct_has_split_i64_fields(ty) {
            let expr = self.lower_split_i64_struct_aggregate(ty, fields, true)?;
            let expr =
                super::super::value::strip_zst_struct_fields(self.table, self.interns, ty, expr);
            return self.bind_scalar_result(res, Vec::new(), expr, false);
        }
        let data_ty = fields.first().map(|field| self.ty_of(*field)).transpose()?;
        let mut values = Vec::with_capacity(fields.len());
        for (fi, &field) in fields.iter().enumerate() {
            let dead = {
                let pa = self.pair_arrays();
                pa.whole_ptrs.contains_key(&field) || pa.flat_meta_slices.contains_key(&field)
            };
            if dead {
                values.push(jsast::undefined());
            } else if variant == 0 && active_field.is_none() && self.is_smi_u32_field(ty, fi as u32)
            {
                values.push(self.word32_of(field)?.into_expr());
            } else {
                values.push(self.expr_of(field)?);
            }
        }
        let expr = self.aggregate(ty, variant, active_field, values, data_ty)?;
        let expr = super::super::value::strip_zst_struct_fields(self.table, self.interns, ty, expr);
        self.bind_scalar_result(res, Vec::new(), expr, false)
    }

    fn captured_pair_elem_var(&self, v: ValueId) -> Res<String> {
        let name = self.name_of(v).ok_or_else(|| {
            decline(
                OpClass::Place,
                "captured dynamic pair-array pointer has no name",
            )
        })?;
        // Non-skipped physical-slot/slice pointers declare `{name}$off` (not `{name}`).
        if self.plan.physical_slots.contains(&v) || self.plan.physical_slices.contains(&v) {
            Ok(format!("{name}$off"))
        } else {
            Ok(name.to_owned())
        }
    }

    fn pair_array_elem_index_expr(
        &mut self,
        index: super::super::i64_pair::PairArrayElemIndex,
    ) -> Res<Expr> {
        match index {
            super::super::i64_pair::PairArrayElemIndex::Const(k) => Ok(jsast::num(k as f64)),
            super::super::i64_pair::PairArrayElemIndex::InlineDynamic(iv) => self.expr_of(iv),
            super::super::i64_pair::PairArrayElemIndex::CapturedDynamic(pv) => {
                Ok(jsast::id(self.captured_pair_elem_var(pv)?))
            }
        }
    }

    fn flat_ref_arr_expr(&mut self, backing: super::super::i64_pair::FlatRefBacking) -> Res<Expr> {
        match backing {
            super::super::i64_pair::FlatRefBacking::Value(v) => self.expr_of(v),
            super::super::i64_pair::FlatRefBacking::Cell(c) => self.cell_expr(c),
            super::super::i64_pair::FlatRefBacking::PlacePrefix {
                view_val,
                prefix_len,
            } => {
                let Some(Op {
                    kind: OpKind::BorrowView { root, path, .. },
                    ..
                }) = self.def_of(view_val)
                else {
                    return Err(decline(
                        OpClass::Place,
                        "FlatRef PlacePrefix missing BorrowView defining op",
                    ));
                };
                let walk = self.walk_place(root, &path[..prefix_len])?;
                Ok(self.read_place(&walk.place))
            }
        }
    }

    fn emit_pair_array_elem_read(
        &mut self,
        res: ValueId,
        elem_ptr: super::super::i64_pair::PairArrayElemPtr,
    ) -> Res<Vec<Stmt>> {
        let info = self
            .pair_arrays()
            .resolve(elem_ptr.root)
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let mut stmts = Vec::new();
        let pair = match &info {
            super::super::i64_pair::ResolvedPairArrayInfo::Local(local) => match &local.storage {
                super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                    let super::super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "dynamic index into scalar-slot pair array",
                        ));
                    };
                    let (lo_name, hi_name) = slots.get(&k).ok_or_else(|| {
                        decline(OpClass::Place, "missing scalar slot in pair array")
                    })?;
                    (jsast::id(lo_name), jsast::id(hi_name))
                }
                super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    let idx = self.pair_array_elem_index_expr(elem_ptr.index)?;
                    let idx = super::super::i64_pair::materialize(self, &mut stmts, idx);
                    (
                        jsast::index(jsast::id(lo_arr), idx.clone()),
                        jsast::index(jsast::id(hi_arr), idx),
                    )
                }
                super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => self
                    .emit_interleaved_elem_read_pair(&mut stmts, jsast::id(arr), elem_ptr.index)?,
            },
            super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) => {
                let arr = self.flat_ref_arr_expr(flat.backing)?;
                self.emit_interleaved_elem_read_pair(&mut stmts, arr, elem_ptr.index)?
            }
        };
        if self.is_bigint_native(res) {
            let signed = super::super::i64_pair::i64_signedness(self.table, self.ty_of(res)?)
                .unwrap_or(false);
            let packed = super::super::i64_pair::pack_bigint(signed, pair.0, pair.1);
            return self.bind_scalar_result(res, stmts, packed, false);
        }
        self.bind_i64_pair_result(res, stmts, pair)
    }

    fn emit_interleaved_elem_read_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        arr: Expr,
        index: super::super::i64_pair::PairArrayElemIndex,
    ) -> Res<(Expr, Expr)> {
        let arr = super::super::i64_pair::materialize(self, stmts, arr);
        Ok(match index {
            super::super::i64_pair::PairArrayElemIndex::Const(k) => (
                jsast::i32_wrap(jsast::index(arr.clone(), jsast::num((2 * k) as f64))),
                jsast::i32_wrap(jsast::index(arr, jsast::num((2 * k + 1) as f64))),
            ),
            super::super::i64_pair::PairArrayElemIndex::InlineDynamic(_)
            | super::super::i64_pair::PairArrayElemIndex::CapturedDynamic(_) => {
                let idx = self.pair_array_elem_index_expr(index)?;
                let off_expr = jsast::binary(jsast::BinOp::Shl, idx, jsast::num(1.0));
                let (bind_off, off) = self.temp(off_expr);
                stmts.push(bind_off);
                let lo = jsast::i32_wrap(jsast::index(arr.clone(), off.clone()));
                let hi = jsast::i32_wrap(jsast::index(
                    arr,
                    jsast::binary(jsast::BinOp::BitOr, off, jsast::num(1.0)),
                ));
                (lo, hi)
            }
        })
    }

    fn emit_pair_array_elem_write(
        &mut self,
        elem_ptr: super::super::i64_pair::PairArrayElemPtr,
        val: ValueId,
    ) -> Res<Vec<Stmt>> {
        let info = self
            .pair_arrays()
            .resolve(elem_ptr.root)
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let mut stmts = Vec::new();
        let (lo, hi) = if self.is_bigint_native(val) {
            let expr = self.expr_of(val)?;
            let mat = super::super::i64_pair::materialize(self, &mut stmts, expr);
            super::super::i64_pair::unpack_bigint_exprs(mat)
        } else {
            self.pair_of(val)?
        };
        match &info {
            super::super::i64_pair::ResolvedPairArrayInfo::Local(local) => match &local.storage {
                super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                    let super::super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "dynamic index into scalar-slot pair array",
                        ));
                    };
                    if let Some((lo_name, hi_name)) = slots.get(&k) {
                        super::super::i64_pair::emit_assign_pair(
                            self,
                            &mut stmts,
                            lo_name,
                            hi_name,
                            (lo, hi),
                        );
                    }
                }
                super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    let idx = self.pair_array_elem_index_expr(elem_ptr.index)?;
                    super::super::i64_pair::emit_assign_typed_array_pair(
                        self,
                        &mut stmts,
                        lo_arr,
                        hi_arr,
                        idx,
                        (lo, hi),
                    );
                }
                super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                    let (const_idx, dyn_idx) = match elem_ptr.index {
                        super::super::i64_pair::PairArrayElemIndex::Const(k) => (Some(k), None),
                        other => (None, Some(self.pair_array_elem_index_expr(other)?)),
                    };
                    super::super::i64_pair::emit_assign_interleaved_pair(
                        self,
                        &mut stmts,
                        jsast::id(arr),
                        const_idx,
                        dyn_idx,
                        (lo, hi),
                    );
                }
            },
            super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) => {
                let arr = self.flat_ref_arr_expr(flat.backing)?;
                let (const_idx, dyn_idx) = match elem_ptr.index {
                    super::super::i64_pair::PairArrayElemIndex::Const(k) => (Some(k), None),
                    other => (None, Some(self.pair_array_elem_index_expr(other)?)),
                };
                super::super::i64_pair::emit_assign_interleaved_pair(
                    self,
                    &mut stmts,
                    arr,
                    const_idx,
                    dyn_idx,
                    (lo, hi),
                );
            }
        }
        Ok(stmts)
    }

    fn emit_pair_array_unpack_expr(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        src: Expr,
    ) -> Res<()> {
        match info {
            super::super::i64_pair::ResolvedPairArrayInfo::Local(local) => {
                if local.src_is_flat_i64 {
                    match &local.storage {
                        super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                            super::super::i64_pair::emit_unpack_interleaved_to_slots(
                                self, stmts, src, slots,
                            );
                        }
                        super::super::i64_pair::PairArrayStorage::TypedArrays {
                            lo_arr,
                            hi_arr,
                        } => {
                            super::super::i64_pair::emit_unpack_interleaved_to_typed_arrays(
                                self, stmts, src, local.len, lo_arr, hi_arr,
                            );
                        }
                        super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(arr),
                                jsast::method_call(src, "slice", Vec::new()),
                            ));
                        }
                    }
                } else {
                    match &local.storage {
                        super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                            super::super::i64_pair::emit_unpack_bigint_array_to_slots(
                                self, stmts, src, local.len, slots,
                            );
                        }
                        super::super::i64_pair::PairArrayStorage::TypedArrays {
                            lo_arr,
                            hi_arr,
                        } => {
                            super::super::i64_pair::emit_unpack_bigint_array_to_typed_arrays(
                                self, stmts, src, local.len, lo_arr, hi_arr,
                            );
                        }
                        super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                            super::super::i64_pair::emit_unpack_bigint_array_to_interleaved(
                                self, stmts, src, local.len, arr,
                            );
                        }
                    }
                }
            }
            super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) => {
                let dst = self.flat_ref_arr_expr(flat.backing)?;
                if !(dst == src && super::super::i64_pair::is_trivial(&dst)) {
                    stmts.push(jsast::expr_stmt(jsast::method_call(dst, "set", vec![src])));
                }
            }
        }
        Ok(())
    }

    fn emit_pair_array_elems(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        elem_pairs: Vec<(Expr, Expr)>,
    ) -> Res<()> {
        match info {
            super::super::i64_pair::ResolvedPairArrayInfo::Local(local) => match &local.storage {
                super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                    let mut assigns = Vec::with_capacity(slots.len() * 2);
                    for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
                        if let Some((lo_name, hi_name)) = slots.get(&k) {
                            assigns.push((lo_name.clone(), lo));
                            assigns.push((hi_name.clone(), hi));
                        } else {
                            if !jsast::is_droppable(&lo) {
                                stmts.push(Stmt::ExprStmt(lo));
                            }
                            if !jsast::is_droppable(&hi) {
                                stmts.push(Stmt::ExprStmt(hi));
                            }
                        }
                    }
                    super::super::i64_pair::emit_parallel_scalar_assigns(self, stmts, assigns);
                }
                super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    let self_ref = elem_pairs.iter().any(|(lo, hi)| {
                        super::super::ast_util::expr_mentions_ident(lo, lo_arr)
                            || super::super::ast_util::expr_mentions_ident(lo, hi_arr)
                            || super::super::ast_util::expr_mentions_ident(hi, lo_arr)
                            || super::super::ast_util::expr_mentions_ident(hi, hi_arr)
                    });
                    let alloc =
                        || jsast::new(jsast::id("Int32Array"), vec![jsast::num(local.len as f64)]);
                    let (dst_lo, dst_hi) = if self_ref {
                        (self.alloc_temp(), self.alloc_temp())
                    } else {
                        (lo_arr.clone(), hi_arr.clone())
                    };
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(&dst_lo),
                        alloc(),
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(&dst_hi),
                        alloc(),
                    ));
                    for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
                        if super::super::i64_pair::const_i32(&lo) != Some(0) {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::id(&dst_lo),
                                    jsast::num(k as f64),
                                ),
                                lo,
                            ));
                        }
                        if super::super::i64_pair::const_i32(&hi) != Some(0) {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::id(&dst_hi),
                                    jsast::num(k as f64),
                                ),
                                hi,
                            ));
                        }
                    }
                    if self_ref {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lo_arr),
                            jsast::id(dst_lo),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(hi_arr),
                            jsast::id(dst_hi),
                        ));
                    }
                }
                super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                    let self_ref = elem_pairs.iter().any(|(lo, hi)| {
                        super::super::ast_util::expr_mentions_ident(lo, arr)
                            || super::super::ast_util::expr_mentions_ident(hi, arr)
                    });
                    let dst_arr = if self_ref {
                        self.alloc_temp()
                    } else {
                        arr.clone()
                    };
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(&dst_arr),
                        jsast::new(
                            jsast::id("Int32Array"),
                            vec![jsast::num((local.len * 2) as f64)],
                        ),
                    ));
                    for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
                        if super::super::i64_pair::const_i32(&lo) != Some(0) {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::id(&dst_arr),
                                    jsast::num((2 * k) as f64),
                                ),
                                lo,
                            ));
                        }
                        if super::super::i64_pair::const_i32(&hi) != Some(0) {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::id(&dst_arr),
                                    jsast::num((2 * k + 1) as f64),
                                ),
                                hi,
                            ));
                        }
                    }
                    if self_ref {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(arr),
                            jsast::id(dst_arr),
                        ));
                    }
                }
            },
            super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) => {
                let dst = self.flat_ref_arr_expr(flat.backing)?;
                super::super::i64_pair::emit_pack_elems_to_interleaved(
                    self, stmts, dst, elem_pairs,
                );
            }
        }
        Ok(())
    }

    fn emit_pair_array_transfer(
        &mut self,
        dst: &super::super::i64_pair::ResolvedPairArrayInfo,
        src_root: super::super::i64_pair::PairArrayRoot,
    ) -> Res<Vec<Stmt>> {
        let src = self.pair_arrays().resolve(src_root).ok_or_else(|| {
            decline(
                OpClass::Place,
                "missing pair-array transfer source metadata",
            )
        })?;
        let mut stmts = Vec::new();
        use super::super::i64_pair::{PairArrayStorage as Storage, ResolvedPairArrayInfo as Info};
        match (&src, dst) {
            (Info::Local(s_local), Info::Local(d_local)) => {
                match (&s_local.storage, &d_local.storage) {
                    (
                        Storage::TypedArrays {
                            lo_arr: s_lo,
                            hi_arr: s_hi,
                        },
                        Storage::TypedArrays {
                            lo_arr: d_lo,
                            hi_arr: d_hi,
                        },
                    ) => {
                        if s_lo == d_lo && s_hi == d_hi {
                            return Ok(stmts);
                        }
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d_lo),
                            jsast::call(jsast::member(jsast::id(s_lo), "slice"), Vec::new()),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d_hi),
                            jsast::call(jsast::member(jsast::id(s_hi), "slice"), Vec::new()),
                        ));
                    }
                    (
                        Storage::TypedArrays {
                            lo_arr: s_lo,
                            hi_arr: s_hi,
                        },
                        Storage::ScalarSlots { slots: d_slots },
                    ) => {
                        let mut assigns = Vec::with_capacity(d_slots.len() * 2);
                        for (&k, (d_lo, d_hi)) in d_slots {
                            assigns.push((
                                d_lo.clone(),
                                jsast::index(jsast::id(s_lo), jsast::num(k as f64)),
                            ));
                            assigns.push((
                                d_hi.clone(),
                                jsast::index(jsast::id(s_hi), jsast::num(k as f64)),
                            ));
                        }
                        super::super::i64_pair::emit_parallel_scalar_assigns(
                            self, &mut stmts, assigns,
                        );
                    }
                    (
                        Storage::ScalarSlots { slots: s_slots },
                        Storage::ScalarSlots { slots: d_slots },
                    ) => {
                        let mut assigns = Vec::with_capacity(d_slots.len() * 2);
                        for (&k, (d_lo, d_hi)) in d_slots {
                            let (src_lo, src_hi) = match s_slots.get(&k) {
                                Some((s_lo, s_hi)) => (jsast::id(s_lo), jsast::id(s_hi)),
                                None => (jsast::num(0.0), jsast::num(0.0)),
                            };
                            if !matches!(&src_lo, Expr::Ident(id) if id == d_lo) {
                                assigns.push((d_lo.clone(), src_lo));
                            }
                            if !matches!(&src_hi, Expr::Ident(id) if id == d_hi) {
                                assigns.push((d_hi.clone(), src_hi));
                            }
                        }
                        super::super::i64_pair::emit_parallel_scalar_assigns(
                            self, &mut stmts, assigns,
                        );
                    }
                    (
                        Storage::ScalarSlots { slots: s_slots },
                        Storage::TypedArrays { .. } | Storage::InterleavedTypedArray { .. },
                    ) => {
                        let mut elem_pairs = Vec::with_capacity(d_local.len);
                        for k in 0..d_local.len {
                            let pair = match s_slots.get(&k) {
                                Some((s_lo, s_hi)) => (jsast::id(s_lo), jsast::id(s_hi)),
                                None => (jsast::num(0.0), jsast::num(0.0)),
                            };
                            elem_pairs.push(pair);
                        }
                        self.emit_pair_array_elems(&mut stmts, dst, elem_pairs)?;
                    }
                    (
                        Storage::TypedArrays {
                            lo_arr: s_lo,
                            hi_arr: s_hi,
                        },
                        Storage::InterleavedTypedArray { arr: d_arr },
                    ) => {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d_arr),
                            jsast::new(
                                jsast::id("Int32Array"),
                                vec![jsast::num((d_local.len * 2) as f64)],
                            ),
                        ));
                        super::super::i64_pair::emit_pack_typed_arrays_to_interleaved(
                            self,
                            &mut stmts,
                            jsast::id(d_arr),
                            d_local.len,
                            s_lo,
                            s_hi,
                        );
                    }
                    (
                        Storage::InterleavedTypedArray { arr: s_arr },
                        Storage::InterleavedTypedArray { arr: d_arr },
                    ) => {
                        if s_arr == d_arr {
                            return Ok(stmts);
                        }
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d_arr),
                            jsast::method_call(jsast::id(s_arr), "slice", Vec::new()),
                        ));
                    }
                    (
                        Storage::InterleavedTypedArray { arr: s_arr },
                        Storage::TypedArrays {
                            lo_arr: d_lo,
                            hi_arr: d_hi,
                        },
                    ) => {
                        super::super::i64_pair::emit_unpack_interleaved_to_typed_arrays(
                            self,
                            &mut stmts,
                            jsast::id(s_arr),
                            d_local.len,
                            d_lo,
                            d_hi,
                        );
                    }
                    (
                        Storage::InterleavedTypedArray { arr: s_arr },
                        Storage::ScalarSlots { slots: d_slots },
                    ) => {
                        super::super::i64_pair::emit_unpack_interleaved_to_slots(
                            self,
                            &mut stmts,
                            jsast::id(s_arr),
                            d_slots,
                        );
                    }
                }
            }
            (Info::InterleavedInt32(s_flat), Info::Local(d_local)) => {
                let src_arr = self.flat_ref_arr_expr(s_flat.backing)?;
                match &d_local.storage {
                    Storage::ScalarSlots { slots: d_slots } => {
                        super::super::i64_pair::emit_unpack_interleaved_to_slots(
                            self, &mut stmts, src_arr, d_slots,
                        );
                    }
                    Storage::TypedArrays { lo_arr, hi_arr } => {
                        super::super::i64_pair::emit_unpack_interleaved_to_typed_arrays(
                            self,
                            &mut stmts,
                            src_arr,
                            d_local.len,
                            lo_arr,
                            hi_arr,
                        );
                    }
                    Storage::InterleavedTypedArray { arr: d_arr } => {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(d_arr),
                            jsast::method_call(src_arr, "slice", Vec::new()),
                        ));
                    }
                }
            }
            (Info::Local(s_local), Info::InterleavedInt32(d_flat)) => {
                let dst_arr = self.flat_ref_arr_expr(d_flat.backing)?;
                match &s_local.storage {
                    Storage::ScalarSlots { slots: s_slots } => {
                        let mut elem_pairs = Vec::with_capacity(d_flat.len);
                        for k in 0..d_flat.len {
                            let pair = match s_slots.get(&k) {
                                Some((s_lo, s_hi)) => (jsast::id(s_lo), jsast::id(s_hi)),
                                None => (jsast::num(0.0), jsast::num(0.0)),
                            };
                            elem_pairs.push(pair);
                        }
                        super::super::i64_pair::emit_pack_elems_to_interleaved(
                            self, &mut stmts, dst_arr, elem_pairs,
                        );
                    }
                    Storage::TypedArrays {
                        lo_arr: s_lo,
                        hi_arr: s_hi,
                    } => {
                        super::super::i64_pair::emit_pack_typed_arrays_to_interleaved(
                            self, &mut stmts, dst_arr, d_flat.len, s_lo, s_hi,
                        );
                    }
                    Storage::InterleavedTypedArray { arr: s_arr } => {
                        let src_arr = jsast::id(s_arr);
                        if !(dst_arr == src_arr && super::super::i64_pair::is_trivial(&dst_arr)) {
                            stmts.push(jsast::expr_stmt(jsast::method_call(
                                dst_arr,
                                "set",
                                vec![src_arr],
                            )));
                        }
                    }
                }
            }
            (Info::InterleavedInt32(s_flat), Info::InterleavedInt32(d_flat)) => {
                let src_arr = self.flat_ref_arr_expr(s_flat.backing)?;
                let dst_arr = self.flat_ref_arr_expr(d_flat.backing)?;
                if !(dst_arr == src_arr && super::super::i64_pair::is_trivial(&dst_arr)) {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dst_arr,
                        "set",
                        vec![src_arr],
                    )));
                }
            }
        }
        Ok(stmts)
    }

    fn emit_pair_array_whole_store(
        &mut self,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        src_v: ValueId,
    ) -> Res<Vec<Stmt>> {
        if let Some(src_root) = self.pair_arrays().transfer_source(src_v) {
            return self.emit_pair_array_transfer(info, src_root);
        }
        if self.pair_arrays().virtual_inits.contains(&src_v) {
            let def = self.def_of(src_v).ok_or_else(|| {
                decline(
                    OpClass::Place,
                    "virtual pair-array initializer has no defining op",
                )
            })?;
            return self.emit_pair_array_init_from_op(info, def, src_v);
        }
        let src_expr = self.expr_of(src_v)?;
        let mut stmts = Vec::new();
        self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr)?;
        Ok(stmts)
    }

    fn emit_pair_array_init_from_op(
        &mut self,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        op: &Op,
        res: ValueId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let len = info.len();
        match &op.kind {
            OpKind::CellLoad(cell)
                if self
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(*cell))
                    .is_some() =>
            {
                self.emit_pair_array_transfer(
                    info,
                    super::super::i64_pair::PairArrayRoot::Cell(*cell),
                )
            }
            OpKind::Deref(ptr) if self.pair_arrays().whole_ptrs.contains_key(ptr) => {
                let src_root = self.pair_arrays().whole_ptrs[ptr];
                self.emit_pair_array_transfer(info, src_root)
            }
            OpKind::Deref(ptr) if self.pair_arrays().flat_whole_ptrs.contains_key(ptr) => {
                let flat_key = self.pair_arrays().flat_whole_ptrs[ptr];
                self.emit_pair_array_transfer(
                    info,
                    super::super::i64_pair::PairArrayRoot::FlatRef(flat_key),
                )
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && self.interns.str(*name) == Some("read_via_copy")
                    && self.pair_arrays().whole_ptrs.contains_key(&args[0]) =>
            {
                let src_root = self.pair_arrays().whole_ptrs[&args[0]];
                self.emit_pair_array_transfer(info, src_root)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && self.interns.str(*name) == Some("read_via_copy")
                    && self.pair_arrays().flat_whole_ptrs.contains_key(&args[0]) =>
            {
                let flat_key = self.pair_arrays().flat_whole_ptrs[&args[0]];
                self.emit_pair_array_transfer(
                    info,
                    super::super::i64_pair::PairArrayRoot::FlatRef(flat_key),
                )
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                ..
            } if self.pair_arrays().transfer_source(*v).is_some() => {
                let src_root = self
                    .pair_arrays()
                    .transfer_source(*v)
                    .expect("checked transfer_source");
                self.emit_pair_array_transfer(info, src_root)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    )
                    && self.pair_arrays().transfer_source(args[0]).is_some() =>
            {
                let src_root = self
                    .pair_arrays()
                    .transfer_source(args[0])
                    .expect("checked transfer_source");
                self.emit_pair_array_transfer(info, src_root)
            }
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if self.table.get(*ty).and_then(|d| d.js.transparent).is_some() => {
                let descriptor = self.table.get(*ty).expect("checked transparent");
                let inner = descriptor.js.transparent.expect("checked transparent");
                let is_union = matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
                );
                if is_union && active_field.is_some_and(|a| a != inner.field) {
                    let zeros = vec![(jsast::num(0.0), jsast::num(0.0)); len];
                    self.emit_pair_array_elems(&mut stmts, info, zeros)?;
                    Ok(stmts)
                } else {
                    let idx = if is_union { 0 } else { inner.field as usize };
                    match fields.get(idx) {
                        Some(&inner_v) => self.emit_pair_array_whole_store(info, inner_v),
                        None => {
                            let zeros = vec![(jsast::num(0.0), jsast::num(0.0)); len];
                            self.emit_pair_array_elems(&mut stmts, info, zeros)?;
                            Ok(stmts)
                        }
                    }
                }
            }
            OpKind::Repeat { v, count } if *count as usize == len => {
                self.emit_pair_array_repeat(&mut stmts, info, *v)?;
                Ok(stmts)
            }
            OpKind::Aggregate { fields, .. } if fields.len() == len => {
                let mut elem_pairs = Vec::with_capacity(fields.len());
                for &fv in fields {
                    elem_pairs.push(self.pair_of(fv)?);
                }
                self.emit_pair_array_elems(&mut stmts, info, elem_pairs)?;
                Ok(stmts)
            }
            OpKind::Const(tree) => {
                self.emit_pair_array_init_const(&mut stmts, info, tree, op, res)?;
                Ok(stmts)
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                if let Some(src_root) = self.pair_arrays().transfer_source(*src) {
                    return self.emit_pair_array_transfer(info, src_root);
                }
                let src_expr = self.expr_of(*src)?;
                self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr)?;
                Ok(stmts)
            }
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                if !self.is_byte_view_intrinsic(op) =>
            {
                match self.lower_call_like(op)? {
                    Lowered::Value(mut prelude, expr) | Lowered::Virtual(mut prelude, expr) => {
                        self.emit_pair_array_unpack_expr(&mut prelude, info, expr)?;
                        Ok(prelude)
                    }
                    Lowered::Done(stmts) => Ok(stmts),
                    Lowered::Pair(..) => Err(decline(
                        OpClass::Call,
                        "pair-array call unexpectedly returned a scalar i64 pair",
                    )),
                }
            }
            _ => {
                let src = self.op_expr(op, res)?;
                self.emit_pair_array_unpack_expr(&mut stmts, info, src)?;
                Ok(stmts)
            }
        }
    }

    fn emit_pair_array_repeat(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        v: ValueId,
    ) -> Res<()> {
        let (mut el_lo, mut el_hi) = self.pair_of(v)?;
        match info {
            super::super::i64_pair::ResolvedPairArrayInfo::Local(local) => match &local.storage {
                super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                    if slots.len() > 1 {
                        el_lo = super::super::i64_pair::materialize(self, stmts, el_lo);
                        el_hi = super::super::i64_pair::materialize(self, stmts, el_hi);
                    }
                    let mut assigns = Vec::with_capacity(slots.len() * 2);
                    for (lo_name, hi_name) in slots.values() {
                        assigns.push((lo_name.clone(), el_lo.clone()));
                        assigns.push((hi_name.clone(), el_hi.clone()));
                    }
                    super::super::i64_pair::emit_parallel_scalar_assigns(self, stmts, assigns);
                }
                super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    if super::super::ast_util::expr_mentions_ident(&el_lo, lo_arr)
                        || super::super::ast_util::expr_mentions_ident(&el_lo, hi_arr)
                    {
                        let (bind, tmp) = self.temp(el_lo);
                        stmts.push(bind);
                        el_lo = tmp;
                    }
                    if super::super::ast_util::expr_mentions_ident(&el_hi, lo_arr)
                        || super::super::ast_util::expr_mentions_ident(&el_hi, hi_arr)
                    {
                        let (bind, tmp) = self.temp(el_hi);
                        stmts.push(bind);
                        el_hi = tmp;
                    }
                    let alloc =
                        || jsast::new(jsast::id("Int32Array"), vec![jsast::num(local.len as f64)]);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(lo_arr),
                        alloc(),
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(hi_arr),
                        alloc(),
                    ));
                    if super::super::i64_pair::const_i32(&el_lo) != Some(0) {
                        stmts.push(jsast::expr_stmt(jsast::call(
                            jsast::member(jsast::id(lo_arr), "fill"),
                            vec![el_lo],
                        )));
                    }
                    if super::super::i64_pair::const_i32(&el_hi) != Some(0) {
                        stmts.push(jsast::expr_stmt(jsast::call(
                            jsast::member(jsast::id(hi_arr), "fill"),
                            vec![el_hi],
                        )));
                    }
                }
                super::super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                    if super::super::ast_util::expr_mentions_ident(&el_lo, arr) {
                        let (bind, tmp) = self.temp(el_lo);
                        stmts.push(bind);
                        el_lo = tmp;
                    }
                    if super::super::ast_util::expr_mentions_ident(&el_hi, arr) {
                        let (bind, tmp) = self.temp(el_hi);
                        stmts.push(bind);
                        el_hi = tmp;
                    }
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(arr),
                        jsast::new(
                            jsast::id("Int32Array"),
                            vec![jsast::num((local.len * 2) as f64)],
                        ),
                    ));
                    let both_zero = super::super::i64_pair::const_i32(&el_lo) == Some(0)
                        && super::super::i64_pair::const_i32(&el_hi) == Some(0)
                        && jsast::is_droppable(&el_lo)
                        && jsast::is_droppable(&el_hi);
                    if !both_zero {
                        super::super::i64_pair::emit_pack_repeat_to_interleaved(
                            self,
                            stmts,
                            jsast::id(arr),
                            local.len,
                            el_lo,
                            el_hi,
                        );
                    }
                }
            },
            super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) => {
                let dst_arr = self.flat_ref_arr_expr(flat.backing)?;
                super::super::i64_pair::emit_pack_repeat_to_interleaved(
                    self, stmts, dst_arr, flat.len, el_lo, el_hi,
                );
            }
        }
        Ok(())
    }

    fn emit_pair_array_init_const(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::ResolvedPairArrayInfo,
        tree: &ConstTree,
        op: &Op,
        res: ValueId,
    ) -> Res<()> {
        let len = info.len();
        let elem_ty = info.elem_ty();
        let uninit_elem = self.table.crosses_transparent_union(elem_ty);
        let folded = match tree {
            ConstTree::Aggregate(elems) | ConstTree::Slice(elems) if elems.len() == len => elems
                .iter()
                .map(|e| {
                    self.const_i64_pair(e, elem_ty).or_else(|| {
                        (uninit_elem && matches!(e, ConstTree::Unit))
                            .then(|| (jsast::num(0.0), jsast::num(0.0)))
                    })
                })
                .collect::<Option<Vec<_>>>(),
            ConstTree::Unit => Some(vec![(jsast::num(0.0), jsast::num(0.0)); len]),
            _ => None,
        };
        let Some(elem_pairs) = folded else {
            let src = self.op_expr(op, res)?;
            return self.emit_pair_array_unpack_expr(stmts, info, src);
        };
        let super::super::i64_pair::ResolvedPairArrayInfo::InterleavedInt32(flat) = info else {
            return self.emit_pair_array_elems(stmts, info, elem_pairs);
        };
        let dst_arr = self.flat_ref_arr_expr(flat.backing)?;
        let all_zero = elem_pairs.iter().all(|(lo, hi)| {
            super::super::i64_pair::const_i32(lo) == Some(0)
                && super::super::i64_pair::const_i32(hi) == Some(0)
        });
        if all_zero {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                dst_arr,
                "fill",
                vec![jsast::num(0.0)],
            )));
        } else if flat.len > 8 {
            let mut lanes = Vec::with_capacity(flat.len * 2);
            for (lo, hi) in elem_pairs {
                lanes.push(lo);
                lanes.push(hi);
            }
            let lit = jsast::new(jsast::id("Int32Array"), vec![jsast::array(lanes)]);
            stmts.push(jsast::expr_stmt(jsast::method_call(
                dst_arr,
                "set",
                vec![lit],
            )));
        } else {
            super::super::i64_pair::emit_pack_elems_to_interleaved(
                self, stmts, dst_arr, elem_pairs,
            );
        }
        Ok(())
    }

    fn emit_fused_divrem_op_stmts(
        &mut self,
        result: ValueId,
        role: super::super::i64_pair::FusedDivRemRole,
        ty: TypeId,
        l: ValueId,
        r: ValueId,
    ) -> Res<Vec<Stmt>> {
        match role {
            super::super::i64_pair::FusedDivRemRole::Second { assigned_eagerly } => {
                if assigned_eagerly {
                    return Ok(Vec::new());
                }
                let pair = self
                    .state
                    .fused_divrem_pairs
                    .remove(&result)
                    .ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            format!("missing fused divrem partner value for {}", result.0),
                        )
                    })?;
                self.bind_i64_pair_result(result, Vec::new(), pair)
            }
            super::super::i64_pair::FusedDivRemRole::First(info) => {
                let signed =
                    super::super::i64_pair::i64_signedness(self.table, ty).unwrap_or(false);
                let a = self.pair_of(l)?;
                let b = self.pair_of(r)?;
                let mut stmts = Vec::new();
                let (div_pair, rem_pair) =
                    super::super::i64_pair::div_rem_both_pair(self, &mut stmts, signed, a, b);
                let (first_pair, mut second_pair) = if info.first_is_rem {
                    (rem_pair, div_pair)
                } else {
                    (div_pair, rem_pair)
                };
                if !self.is_inline(result) {
                    if let Some(first_name) = self.name_of(result) {
                        let (first_lo, first_hi) = super::super::i64_pair::pair_names(first_name);
                        if super::super::ast_util::expr_mentions_ident(&second_pair.0, &first_lo)
                            || super::super::ast_util::expr_mentions_ident(
                                &second_pair.0,
                                &first_hi,
                            )
                        {
                            let (bind, tmp) = self.temp(second_pair.0);
                            stmts.push(bind);
                            second_pair.0 = tmp;
                        }
                        if super::super::ast_util::expr_mentions_ident(&second_pair.1, &first_lo)
                            || super::super::ast_util::expr_mentions_ident(
                                &second_pair.1,
                                &first_hi,
                            )
                        {
                            let (bind, tmp) = self.temp(second_pair.1);
                            stmts.push(bind);
                            second_pair.1 = tmp;
                        }
                    }
                }
                if info.assign_partner_eagerly {
                    let mut out = self.bind_i64_pair_result(result, stmts, first_pair)?;
                    let partner_name = self.name_of(info.partner).ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            "eagerly assigned fused divrem partner has no name",
                        )
                    })?;
                    let (p_lo, p_hi) = super::super::i64_pair::pair_names(partner_name);
                    super::super::i64_pair::emit_assign_pair(
                        self,
                        &mut out,
                        &p_lo,
                        &p_hi,
                        second_pair,
                    );
                    Ok(out)
                } else {
                    let sec_lo = snapshot_scratch(self, &mut stmts, second_pair.0);
                    let sec_hi = snapshot_scratch(self, &mut stmts, second_pair.1);
                    self.state
                        .fused_divrem_pairs
                        .insert(info.partner, (sec_lo, sec_hi));
                    self.bind_i64_pair_result(result, stmts, first_pair)
                }
            }
        }
    }

    pub(in crate::lower::js) fn null_niche_i64_info(
        &self,
        v: ValueId,
    ) -> Option<super::super::i64_pair::NullNicheI64Info> {
        self.env.i64_analysis.null_niche_i64.values.get(&v).copied()
    }

    pub(in crate::lower::js) fn is_null_niche_i64_value(&self, v: ValueId) -> bool {
        self.env.i64_analysis.null_niche_i64.values.contains_key(&v)
    }

    pub(super) fn null_niche_slot_names(&self, v: ValueId) -> Res<(String, String)> {
        self.env
            .i64_analysis
            .null_niche_i64
            .slots
            .get(&v)
            .cloned()
            .ok_or_else(|| {
                decline(
                    OpClass::Rvalue,
                    format!("scalarized 64-bit NullNiche value {} has no slot", v.0),
                )
            })
    }

    pub(in crate::lower::js) fn null_niche_pair_of(&self, v: ValueId) -> Res<(Expr, Expr)> {
        if let Some((lo, hi)) = self.state.i64_pair(v) {
            return Ok((lo.clone(), hi.clone()));
        }
        if let Some((lo, hi)) = self.env.i64_analysis.null_niche_i64.slots.get(&v) {
            return Ok((jsast::id(lo.clone()), jsast::id(hi.clone())));
        }
        Err(decline(
            OpClass::Operand,
            format!(
                "scalarized 64-bit NullNiche value {} has no pair binding",
                v.0
            ),
        ))
    }

    fn bind_null_niche_i64_result(
        &mut self,
        result: ValueId,
        info: super::super::i64_pair::NullNicheI64Info,
        mut stmts: Vec<Stmt>,
        (lo, hi): (Expr, Expr),
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            let escaping = self
                .env
                .i64_analysis
                .null_niche_i64
                .escaping
                .contains(&result);
            let (lo, hi) = if escaping {
                (
                    super::super::i64_pair::materialize(self, &mut stmts, lo),
                    super::super::i64_pair::materialize(self, &mut stmts, hi),
                )
            } else {
                (
                    snapshot_scratch(self, &mut stmts, lo),
                    snapshot_scratch(self, &mut stmts, hi),
                )
            };
            self.bind_pair(result, lo.clone(), hi.clone());
            if escaping {
                let packed = super::super::i64_pair::pack_null_niche_i64(info.signed, lo, hi);
                self.cache_expr(result, packed);
            }
            return Ok(stmts);
        }
        let Some((dst_lo, dst_hi)) = self
            .env
            .i64_analysis
            .null_niche_i64
            .slots
            .get(&result)
            .cloned()
        else {
            if !super::super::i64_pair::is_trivial(&lo) {
                stmts.push(jsast::expr_stmt(lo));
            }
            if !super::super::i64_pair::is_trivial(&hi) {
                stmts.push(jsast::expr_stmt(hi));
            }
            return Ok(stmts);
        };
        super::super::i64_pair::emit_assign_pair(self, &mut stmts, &dst_lo, &dst_hi, (lo, hi));
        Ok(stmts)
    }

    pub(super) fn try_i64_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if !self.has_i64_ops {
            return Ok(None);
        }
        if let OpKind::Drop {
            root: Root::Value(r),
            path,
            glue: mires_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            if path.is_empty()
                && (self.is_null_niche_i64_value(*r)
                    || self.env.i64_analysis.fused_be_bytes.contains_key(r))
            {
                return Ok(Some(Vec::new()));
            }
        }
        if let Some(result) = op.result {
            if let Some(role) = self.env.i64_analysis.fused_be_bytes.get(&result).copied() {
                return match role {
                    super::super::i64_pair::FusedBeBytesRole::Skip => Ok(Some(Vec::new())),
                    super::super::i64_pair::FusedBeBytesRole::FromBe64 { src_bytes, from_ty } => {
                        let result_ty = self.ty_of(result)?;
                        let mut stmts = Vec::new();
                        let pair = self
                            .transmute_to_i64_pair_be(&mut stmts, from_ty, result_ty, src_bytes)?;
                        self.bind_i64_pair_result(result, stmts, pair).map(Some)
                    }
                    super::super::i64_pair::FusedBeBytesRole::ToBe64 { src_val, to_ty, .. } => {
                        let mut stmts = Vec::new();
                        let expr = self.transmute_from_i64_pair_be(&mut stmts, to_ty, src_val)?;
                        self.bind_scalar_result(result, stmts, expr, false)
                            .map(Some)
                    }
                    super::super::i64_pair::FusedBeBytesRole::FromBe32 {
                        src_bytes,
                        from_ty,
                        signed,
                    } => {
                        let int32_only = self.uses_i32_wrap(result);
                        let smi_i31 = self.is_smi_i31_u32(result);
                        let mut stmts = Vec::new();
                        let expr = self.lower_fused_be_bytes_32(
                            &mut stmts, from_ty, src_bytes, signed, int32_only, smi_i31,
                        )?;
                        self.bind_scalar_result(result, stmts, expr, false)
                            .map(Some)
                    }
                    super::super::i64_pair::FusedBeBytesRole::ToBe32 { src_val, to_ty } => {
                        let mut stmts = Vec::new();
                        let expr = self.lower_fused_to_be_bytes_32(&mut stmts, to_ty, src_val)?;
                        self.bind_scalar_result(result, stmts, expr, false)
                            .map(Some)
                    }
                };
            }
            if let Some(info) = self.null_niche_i64_info(result) {
                let stmts = Vec::new();
                let pair = match &op.kind {
                    OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Transmute,
                        v,
                        ..
                    } => self.pair_of(*v)?,
                    OpKind::Cast {
                        kind: mires_object::jir::semantic::CastKind::Subtype,
                        v,
                        ..
                    }
                    | OpKind::Copy(v)
                    | OpKind::Move(v) => self.null_niche_pair_of(*v)?,
                    OpKind::Aggregate {
                        variant, fields, ..
                    } => {
                        if *variant == info.none_variant {
                            (jsast::num(0.0), jsast::num(0.0))
                        } else if *variant == info.some_variant {
                            let payload =
                                *fields.get(info.some_field as usize).ok_or_else(|| {
                                    decline(
                                        OpClass::Rvalue,
                                        "64-bit NullNiche Some aggregate missing payload field",
                                    )
                                })?;
                            self.pair_of(payload)?
                        } else {
                            return Err(decline(
                                OpClass::Rvalue,
                                "unexpected variant for 64-bit NullNiche aggregate",
                            ));
                        }
                    }
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Variant {
                        variant,
                        fields,
                    }) => {
                        if *variant == info.none_variant {
                            (jsast::num(0.0), jsast::num(0.0))
                        } else if *variant == info.some_variant {
                            let field = fields.get(info.some_field as usize).ok_or_else(|| {
                                decline(
                                    OpClass::Constant,
                                    "64-bit NullNiche Some constant missing payload field",
                                )
                            })?;
                            self.const_i64_pair(field, info.payload_ty).ok_or_else(|| {
                                decline(
                                    OpClass::Constant,
                                    "64-bit NullNiche Some constant payload is not a 64-bit scalar",
                                )
                            })?
                        } else {
                            return Err(decline(
                                OpClass::Constant,
                                "unexpected variant for 64-bit NullNiche constant",
                            ));
                        }
                    }
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits,
                        bytes: 8,
                    }) => super::super::i64_pair::literal_pair(*bits),
                    _ => {
                        return Err(decline(
                            OpClass::Rvalue,
                            "unsupported producer op for scalarized 64-bit NullNiche value",
                        ));
                    }
                };
                return self
                    .bind_null_niche_i64_result(result, info, stmts, pair)
                    .map(Some);
            }
        }
        if let OpKind::StoreThrough { ptr, v } = &op.kind {
            if self.ty_of(*v).ok().is_some_and(|t| self.is_i64_ty(t))
                && self.ptr_world_of_val(Some(*ptr)).is_world2_linear()
            {
                return self.emit_world2_i64_pair_store(*ptr, *v).map(Some);
            }
        }
        if let OpKind::Intrinsic { name, args, .. } = &op.kind {
            if args.len() == 2
                && self.interns.str(*name) == Some("write_via_move")
                && self.ty_of(args[1]).ok().is_some_and(|t| self.is_i64_ty(t))
                && self.ptr_world_of_val(Some(args[0])).is_world2_linear()
            {
                return self.emit_world2_i64_pair_store(args[0], args[1]).map(Some);
            }
        }
        if let (Some(result), OpKind::Intrinsic { name, args, .. }) = (op.result, &op.kind) {
            if args.len() == 1
                && matches!(
                    self.interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                )
            {
                let arg = args[0];
                let from_ty = self.ty_of(arg)?;
                let result_ty = self.ty_of(result)?;
                if self.is_i64_pair_value(result) && self.is_null_niche_i64_value(arg) {
                    let pair = self.null_niche_pair_of(arg)?;
                    return self
                        .bind_i64_pair_result(result, Vec::new(), pair)
                        .map(Some);
                }
                if self.is_i64_pair_value(result)
                    && super::super::i64_pair::null_niche_i64_info(self.table, from_ty).is_some()
                {
                    let mut stmts = Vec::new();
                    let src = self.expr_of(arg)?;
                    let pair =
                        super::super::i64_pair::unpack_null_niche_i64_stmts(self, &mut stmts, src);
                    return self.bind_i64_pair_result(result, stmts, pair).map(Some);
                }
                if self.is_i64_pair_value(arg) {
                    if let Some(info) =
                        super::super::i64_pair::null_niche_i64_info(self.table, result_ty)
                    {
                        let mut stmts = Vec::new();
                        let pair = self.pair_of(arg)?;
                        let expr = super::super::i64_pair::pack_null_niche_i64_stmts(
                            self,
                            &mut stmts,
                            info.signed,
                            pair,
                        );
                        return self
                            .bind_scalar_result(result, stmts, expr, false)
                            .map(Some);
                    }
                }
            }
        }
        if let (Some(result), OpKind::Binary { op: bin, l, r, ty }) = (op.result, &op.kind) {
            if self.is_i64_ty(*ty) {
                let mut stmts = Vec::new();
                if self.carried_pairs.contains_key(&result) {
                    let signed =
                        super::super::i64_pair::i64_signedness(self.table, *ty).unwrap_or(false);
                    let a = self.pair_of(*l)?;
                    let b = self.pair_of(*r)?;
                    let (lo, hi, ovf) = super::super::i64_pair::with_overflow_pair(
                        self, &mut stmts, *bin, signed, a, b,
                    );
                    let lo = snapshot_scratch(self, &mut stmts, lo);
                    let hi = snapshot_scratch(self, &mut stmts, hi);
                    let ovf = snapshot_scratch(self, &mut stmts, ovf);
                    self.state.bind_i64_overflow(result, lo, hi, ovf);
                    return Ok(Some(stmts));
                }
                let result_ty = self.ty_of(result)?;
                if self.is_i64_ty(result_ty) {
                    if let Some(role) = self.fused_divrem_role(result) {
                        return self
                            .emit_fused_divrem_op_stmts(result, role, *ty, *l, *r)
                            .map(Some);
                    }
                    let pair = if matches!(bin, BinaryOp::Mul | BinaryOp::MulUnchecked) {
                        let a = self.pair_of(*l)?;
                        let b = self.pair_of(*r)?;
                        super::super::i64_pair::mul_pair_values(self, &mut stmts, *l, *r, a, b)
                    } else {
                        self.i64_binary_pair_stmts(&mut stmts, *bin, *ty, *l, *r)?
                    };
                    return self.bind_i64_pair_result(result, stmts, pair).map(Some);
                }
                let expr = self.i64_binary_expr_stmts(&mut stmts, *bin, *ty, result_ty, *l, *r)?;
                return self
                    .bind_scalar_result(result, stmts, expr, false)
                    .map(Some);
            }
        }
        if let (Some(result), OpKind::Cast { kind, v, from, to }) = (op.result, &op.kind) {
            if self.is_i64_pair_value(result) {
                let mut stmts = Vec::new();
                let pair = self.i64_cast_pair_stmts(&mut stmts, *kind, *from, *to, *v)?;
                return self.bind_i64_pair_result(result, stmts, pair).map(Some);
            }
            if self.is_i64_pair_value(*v) {
                let mut stmts = Vec::new();
                let expr = self.i64_cast_expr_stmts(&mut stmts, *kind, *from, *to, *v, result)?;
                return self
                    .bind_scalar_result(result, stmts, expr, false)
                    .map(Some);
            }
        }
        Ok(None)
    }

    pub(super) fn emit_i64_value_op_stmts(
        &mut self,
        op: &Op,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let pair = match &op.kind {
            OpKind::Const(tree) => match self.const_i64_pair(tree, result_ty) {
                Some(pair) => pair,
                None if matches!(tree, ConstTree::Unit)
                    && self.table.crosses_transparent_union(result_ty) =>
                {
                    (jsast::num(0.0), jsast::num(0.0))
                }
                None => {
                    let op_expr = self.op_expr(op, result)?;
                    let expr = super::super::i64_pair::materialize(self, &mut stmts, op_expr);
                    super::super::i64_pair::unpack_bigint_exprs(expr)
                }
            },
            OpKind::Copy(v) | OpKind::Move(v) => self.pair_of(*v)?,
            OpKind::Unary { op: un, v, .. } => self.i64_unary_pair_stmts(&mut stmts, *un, *v)?,
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if self.table.get(*ty).and_then(|d| d.js.transparent).is_some() => {
                let descriptor = self.table.get(*ty).expect("checked transparent");
                let inner = descriptor.js.transparent.expect("checked transparent");
                let is_union = matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
                );
                if is_union && active_field.is_some_and(|active| active != inner.field) {
                    (jsast::num(0.0), jsast::num(0.0))
                } else {
                    let idx = if is_union { 0 } else { inner.field as usize };
                    match fields.get(idx) {
                        Some(field) => self.pair_of(*field)?,
                        None => (jsast::num(0.0), jsast::num(0.0)),
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if self.null_niche_i64_info(*base).is_some_and(|info| {
                *variant == Some(info.some_variant) && *field == info.some_field
            }) =>
            {
                self.null_niche_pair_of(*base)?
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if !self.carried_pairs.contains_key(base)
                && matches!(
                    self.special_value(*base),
                    None | Some(super::super::SpecialValueRepr::I64Pair { .. })
                )
                && self.is_i64_pair_value(*base)
                && self
                    .ty_of(*base)
                    .ok()
                    .and_then(|base_ty| self.table.field(base_ty, *variant, *field))
                    .is_some_and(|d| matches!(d.key, FieldKey::Transparent)) =>
            {
                self.pair_of(*base)?
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if self
                .ty_of(*base)
                .ok()
                .is_some_and(|base_ty| self.is_split_i64_field(base_ty, *field)) =>
            {
                let base_ty = self.ty_of(*base)?;
                let Some((key_lo, key_hi, _)) = self.split_i64_field_keys_for(base_ty, *field)
                else {
                    return Err(decline(
                        OpClass::Place,
                        "split i64 field missing property key metadata",
                    ));
                };
                let raw_base = self.expr_of(*base)?;
                let base_expr = super::super::i64_pair::materialize(self, &mut stmts, raw_base);
                (
                    jsast::member(base_expr.clone(), key_lo),
                    jsast::member(base_expr, key_hi),
                )
            }
            OpKind::Deref(ptr) if self.is_split_i64_ptr(*ptr) => {
                let walk = self.pointee_place(*ptr)?;
                if let super::super::place::JsPlace::SplitI64Field {
                    base,
                    key_lo,
                    key_hi,
                    ..
                } = walk.place
                {
                    let base_expr = super::super::i64_pair::materialize(self, &mut stmts, base);
                    (
                        jsast::member(base_expr.clone(), key_lo),
                        jsast::member(base_expr, key_hi),
                    )
                } else {
                    let op_expr = self.op_expr(op, result)?;
                    let expr = super::super::i64_pair::materialize(self, &mut stmts, op_expr);
                    super::super::i64_pair::unpack_bigint_exprs(expr)
                }
            }
            OpKind::Deref(ptr) if self.ptr_world_of_val(Some(*ptr)).is_world2_linear() => {
                self.emit_world2_i64_pair_load(&mut stmts, result_ty, *ptr)?
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && self.interns.str(*name) == Some("read_via_copy")
                    && self.ptr_world_of_val(Some(args[0])).is_world2_linear() =>
            {
                self.emit_world2_i64_pair_load(&mut stmts, result_ty, args[0])?
            }
            OpKind::Deref(ptr) if self.opts.is_optimized() => {
                if let Some(pair) = super::super::intrinsics::try_lower_unscale_scalar_read_pair(
                    self, &mut stmts, result_ty, *ptr,
                )? {
                    pair
                } else {
                    let op_expr = self.op_expr(op, result)?;
                    let expr = super::super::i64_pair::materialize(self, &mut stmts, op_expr);
                    super::super::i64_pair::unpack_bigint_exprs(expr)
                }
            }
            _ => {
                let op_expr = self.op_expr(op, result)?;
                let expr = super::super::i64_pair::materialize(self, &mut stmts, op_expr);
                super::super::i64_pair::unpack_bigint_exprs(expr)
            }
        };
        self.bind_i64_pair_result(result, stmts, pair)
    }

    /// Loads a 64-bit `(lo, hi)` signed-`Int32` pair directly from World-2 linear memory via
    /// module-level `__rt._w2_i32` (4-byte aligned fast path) or `__rt._w2_dv` (unaligned fallback)
    /// with zero BigInt allocation.
    fn emit_world2_i64_pair_load(
        &mut self,
        stmts: &mut Vec<Stmt>,
        pointee: TypeId,
        ptr: ValueId,
    ) -> Res<(Expr, Expr)> {
        let raw_ptr = self.expr_of(ptr)?;
        let p = super::super::i64_pair::materialize(self, stmts, raw_ptr);
        if self.w2_deref_needs_uaf_check(pointee, Some(ptr), &p) {
            stmts.push(jsast::expr_stmt(super::super::shim_call(
                mires_runtime::rt_helper::ShimHelper::W2CheckLive,
                vec![p.clone()],
            )));
        }
        let lo_name = self.alloc_temp();
        let hi_name = self.alloc_temp();
        stmts.push(jsast::let_(&lo_name, jsast::num(0)));
        stmts.push(jsast::let_(&hi_name, jsast::num(0)));
        let w2_i32 = || {
            jsast::member(
                jsast::id("__rt"),
                mires_runtime::rt_helper::ShimHelper::W2I32.name(),
            )
        };
        let w2_dv = || {
            jsast::member(
                jsast::id("__rt"),
                mires_runtime::rt_helper::ShimHelper::W2Dv.name(),
            )
        };
        let (bind_idx, idx_id) = self.temp(jsast::binary(
            JsBinOp::UShr,
            jsast::binary(JsBinOp::Shl, p.clone(), jsast::num(1)),
            jsast::num(3),
        ));
        let aligned_body = vec![
            bind_idx,
            jsast::assign_stmt(
                jsast::AssignTarget::ident(lo_name.clone()),
                jsast::index(w2_i32(), idx_id.clone()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident(hi_name.clone()),
                jsast::index(w2_i32(), jsast::binary(JsBinOp::Add, idx_id, jsast::num(1))),
            ),
        ];
        let (bind_off, off_id) = self.temp(jsast::binary(
            JsBinOp::BitAnd,
            p.clone(),
            jsast::num(0x7fff_ffff_u32),
        ));
        let unaligned_body = vec![
            bind_off,
            jsast::assign_stmt(
                jsast::AssignTarget::ident(lo_name.clone()),
                jsast::method_call(w2_dv(), "getInt32", vec![off_id.clone(), Expr::Bool(true)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident(hi_name.clone()),
                jsast::method_call(
                    w2_dv(),
                    "getInt32",
                    vec![
                        jsast::binary(JsBinOp::Add, off_id, jsast::num(4)),
                        Expr::Bool(true),
                    ],
                ),
            ),
        ];
        stmts.push(jsast::if_else(
            jsast::binary(
                JsBinOp::StrictEq,
                jsast::binary(JsBinOp::BitAnd, p, jsast::num(3)),
                jsast::num(0),
            ),
            aligned_body,
            unaligned_body,
        ));
        Ok((jsast::id(lo_name), jsast::id(hi_name)))
    }

    /// Stores a 64-bit `(lo, hi)` signed-`Int32` pair directly into World-2 linear memory via
    /// module-level `__rt._w2_i32` (4-byte aligned fast path) or `__rt._w2_dv` (unaligned fallback)
    /// with zero BigInt allocation.
    fn emit_world2_i64_pair_store(&mut self, ptr: ValueId, val: ValueId) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let raw_ptr = self.expr_of(ptr)?;
        let p = super::super::i64_pair::materialize(self, &mut stmts, raw_ptr);
        let val_ty = self.ty_of(val)?;
        if self.w2_deref_needs_uaf_check(val_ty, Some(ptr), &p) {
            stmts.push(jsast::expr_stmt(super::super::shim_call(
                mires_runtime::rt_helper::ShimHelper::W2CheckLive,
                vec![p.clone()],
            )));
        }
        let (raw_lo, raw_hi) = self.pair_of(val)?;
        let lo = super::super::i64_pair::materialize(self, &mut stmts, raw_lo);
        let hi = super::super::i64_pair::materialize(self, &mut stmts, raw_hi);
        let w2_i32 = || {
            jsast::member(
                jsast::id("__rt"),
                mires_runtime::rt_helper::ShimHelper::W2I32.name(),
            )
        };
        let w2_dv = || {
            jsast::member(
                jsast::id("__rt"),
                mires_runtime::rt_helper::ShimHelper::W2Dv.name(),
            )
        };
        let (bind_idx, idx_id) = self.temp(jsast::binary(
            JsBinOp::UShr,
            jsast::binary(JsBinOp::Shl, p.clone(), jsast::num(1)),
            jsast::num(3),
        ));
        let aligned_body = vec![
            bind_idx,
            jsast::assign_stmt(
                jsast::AssignTarget::index(w2_i32(), idx_id.clone()),
                lo.clone(),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(
                    w2_i32(),
                    jsast::binary(JsBinOp::Add, idx_id, jsast::num(1)),
                ),
                hi.clone(),
            ),
        ];
        let (bind_off, off_id) = self.temp(jsast::binary(
            JsBinOp::BitAnd,
            p.clone(),
            jsast::num(0x7fff_ffff_u32),
        ));
        let unaligned_body = vec![
            bind_off,
            jsast::expr_stmt(jsast::method_call(
                w2_dv(),
                "setInt32",
                vec![off_id.clone(), lo, Expr::Bool(true)],
            )),
            jsast::expr_stmt(jsast::method_call(
                w2_dv(),
                "setInt32",
                vec![
                    jsast::binary(JsBinOp::Add, off_id, jsast::num(4)),
                    hi,
                    Expr::Bool(true),
                ],
            )),
        ];
        stmts.push(jsast::if_else(
            jsast::binary(
                JsBinOp::StrictEq,
                jsast::binary(JsBinOp::BitAnd, p, jsast::num(3)),
                jsast::num(0),
            ),
            aligned_body,
            unaligned_body,
        ));
        Ok(stmts)
    }

    pub(super) fn bind_i64_pair_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        (lo, hi): (Expr, Expr),
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            let lo = materialize_inline_i64_lane(self, &mut stmts, lo);
            let hi = materialize_inline_i64_lane(self, &mut stmts, hi);
            self.bind_pair(result, lo, hi);
            return Ok(stmts);
        }
        let Some(name) = self.name_of(result) else {
            if !super::super::i64_pair::is_trivial(&lo) {
                stmts.push(jsast::expr_stmt(lo));
            }
            if !super::super::i64_pair::is_trivial(&hi) {
                stmts.push(jsast::expr_stmt(hi));
            }
            return Ok(stmts);
        };
        let (dst_lo, dst_hi) = super::super::i64_pair::pair_names(name);
        super::super::i64_pair::emit_assign_pair(self, &mut stmts, &dst_lo, &dst_hi, (lo, hi));
        Ok(stmts)
    }

    pub(in super::super) fn split_i64_operand_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        v: ValueId,
    ) -> Res<(Expr, Expr)> {
        let mut seq = Vec::new();
        let pair = self.flat_i64_operand_pair(&mut seq, v)?;
        for expr in seq {
            stmts.push(jsast::expr_stmt(expr));
        }
        Ok(pair)
    }

    pub(in super::super) fn emit_assign_split_i64_field_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        base: Expr,
        key_lo: String,
        key_hi: String,
        (lo, hi): (Expr, Expr),
    ) {
        let base_ref = super::super::i64_pair::materialize(self, stmts, base);
        let (lo_val, hi_val) = if expr_reads_heap(&hi) {
            let lo_val = if super::super::i64_pair::is_trivial(&lo) {
                lo
            } else {
                let (bind, tmp) = self.temp(lo);
                stmts.push(bind);
                tmp
            };
            let (bind_hi, tmp_hi) = self.temp(hi);
            stmts.push(bind_hi);
            (lo_val, tmp_hi)
        } else {
            (lo, hi)
        };
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(base_ref.clone(), key_lo),
            lo_val,
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(base_ref, key_hi),
            hi_val,
        ));
    }

    pub(super) fn lower_split_i64_struct_aggregate(
        &mut self,
        ty: TypeId,
        fields: &[ValueId],
        mask_dead_pair_arrays: bool,
    ) -> Res<Expr> {
        let peeled = self.table.peeled(ty);
        let Some(desc) = self.table.get(peeled) else {
            return Err(decline(
                OpClass::Rvalue,
                "split i64 struct aggregate missing type descriptor",
            ));
        };
        let TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        } = &desc.kind
        else {
            return Err(decline(
                OpClass::Rvalue,
                "split i64 aggregate on non-struct type",
            ));
        };
        let mut seq = Vec::new();
        let mut entries = Vec::with_capacity(fields.len() + 2);
        for (fi, (sfield, &fv)) in sfields.iter().zip(fields).enumerate() {
            if matches!(sfield.key, FieldKey::Transparent) {
                continue;
            }
            let key = super::super::value::key_name(self.interns, sfield.key).ok_or_else(|| {
                decline(OpClass::Rvalue, "split i64 struct field missing key name")
            })?;
            if mask_dead_pair_arrays {
                let pa = self.pair_arrays();
                if pa.whole_ptrs.contains_key(&fv) || pa.flat_meta_slices.contains_key(&fv) {
                    entries.push((key, jsast::undefined()));
                    continue;
                }
            }
            if self.is_split_i64_field(peeled, fi as u32) {
                let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                let (lo, hi) = self.flat_i64_operand_pair(&mut seq, fv)?;
                entries.push((k_lo, lo));
                entries.push((k_hi, hi));
            } else {
                let expr = if self.is_smi_u32_field(peeled, fi as u32) {
                    self.word32_of(fv)?.into_expr()
                } else {
                    self.expr_of(fv)?
                };
                entries.push((key, expr));
            }
        }
        let obj = jsast::object(entries);
        Ok(if seq.is_empty() {
            obj
        } else {
            seq.push(obj);
            jsast::seq(seq)
        })
    }
}

struct InlineLaneComplexity {
    nodes: usize,
    temps: usize,
    has_bigint: bool,
}

impl jsast::TryVisit for InlineLaneComplexity {
    type Break = ();

    fn visit_expr(&mut self, e: &Expr) -> std::ops::ControlFlow<()> {
        self.nodes += 1;
        match e {
            Expr::BigInt(_) => {
                self.has_bigint = true;
                return std::ops::ControlFlow::Break(());
            }
            Expr::Ident(name) if name == "BigInt" => {
                self.has_bigint = true;
                return std::ops::ControlFlow::Break(());
            }
            Expr::Ident(name) if name.starts_with("$t") => {
                self.temps += 1;
            }
            _ => {}
        }
        jsast::try_walk_expr(self, e)
    }
}

fn should_materialize_inline_i64_lane(expr: &Expr) -> bool {
    if super::super::i64_pair::is_trivial(expr) {
        return false;
    }
    let mut visitor = InlineLaneComplexity {
        nodes: 0,
        temps: 0,
        has_bigint: false,
    };
    let _ = jsast::TryVisit::visit_expr(&mut visitor, expr);
    !visitor.has_bigint && (visitor.nodes >= 16 || visitor.temps >= 4)
}

fn materialize_inline_i64_lane(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    if is_helper_scratch(&expr)
        || (cx.opts.is_optimized() && should_materialize_inline_i64_lane(&expr))
    {
        let (bind, ident) = cx.temp(expr);
        stmts.push(bind);
        ident
    } else {
        expr
    }
}

fn is_helper_scratch(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(name)
            if name.as_str() == super::super::i64_pair::HELPER_HI
                || name.as_str() == super::super::i64_pair::HELPER_OVF
                || name.as_str() == super::super::i64_pair::HELPER_RL
                || name.as_str() == super::super::i64_pair::HELPER_RH
    )
}

fn snapshot_scratch(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    if is_helper_scratch(&expr) {
        let (bind, ident) = cx.temp(expr);
        stmts.push(bind);
        ident
    } else {
        expr
    }
}

fn expr_reads_heap(expr: &Expr) -> bool {
    struct Visitor;
    impl jsast::TryVisit for Visitor {
        type Break = ();
        fn visit_expr(&mut self, e: &Expr) -> std::ops::ControlFlow<()> {
            if matches!(
                e,
                Expr::Index(..) | Expr::Member(..) | Expr::Call(..) | Expr::New(..)
            ) {
                return std::ops::ControlFlow::Break(());
            }
            jsast::try_walk_expr(self, e)
        }
    }
    jsast::TryVisit::visit_expr(&mut Visitor, expr).is_break()
}
