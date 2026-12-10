//! 64-bit integer pair, pair-array, fused div/rem, and scalarized `NullNicheI64` lowering.

use mires_jir_ssa::repr::{Op, OpKind, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::TypeId;
use rcgjs_object::jir::types::{AdtKind, FieldKey, TypeKind};

use super::super::call::Lowered;
use super::super::{decline, JsCx, Res};

impl<'a> JsCx<'a> {
    pub(super) fn try_pair_array_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.pair_arrays().arrays.is_empty() {
            return Ok(None);
        }
        if let OpKind::Drop {
            root,
            path,
            glue: rcgjs_object::jir::semantic::DropGlue::None,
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
            {
                return Ok(Some(Vec::new()));
            }
            if pa.elem_ptrs.contains_key(&res) {
                if let Some(init) = pa.dyn_ptr_inits.get(&res).copied() {
                    let idx_expr = match init {
                        super::super::i64_pair::DynElemPtrInit::FromIndexValue(iv) => {
                            self.expr_of(iv)?
                        }
                        super::super::i64_pair::DynElemPtrInit::FromCapturedPtr(pv) => {
                            let src_name = self.name_of(pv).ok_or_else(|| {
                                decline(
                                    OpClass::Place,
                                    "captured dynamic pair-array pointer source has no name",
                                )
                            })?;
                            jsast::id(src_name)
                        }
                    };
                    let dst = self.name_of(res).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            "captured dynamic pair-array pointer has no name",
                        )
                    })?;
                    return Ok(Some(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst),
                        idx_expr,
                    )]));
                }
                return Ok(Some(Vec::new()));
            }
            if let Some(info) = pa
                .get(super::super::i64_pair::PairArrayRoot::Value(res))
                .cloned()
            {
                return self.emit_pair_array_init_from_op(&info, op, res).map(Some);
            }
            if let OpKind::Deref(ptr) = &op.kind {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_read(res, elem_ptr).map(Some);
                }
            }
            let meta_ptr = match &op.kind {
                OpKind::Unary {
                    op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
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
                if let Some(&root) = self.pair_arrays().whole_ptrs.get(&ptr) {
                    if let Some(info) = self.pair_arrays().get(root) {
                        let ptr_ty = self.ty_of(ptr)?;
                        if matches!(
                            super::super::value::pointee_of(self.table, ptr_ty)
                                .and_then(|pt| super::super::value::kind(self.table, pt)),
                            Some(TypeKind::Slice(_))
                        ) {
                            let len_expr = jsast::num(info.len as f64);
                            return self
                                .bind_scalar_result(res, Vec::new(), len_expr, false)
                                .map(Some);
                        }
                    }
                }
            }
            return Ok(None);
        }
        match &op.kind {
            OpKind::CellAlloc(cell) => {
                if let Some(info) = self
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(*cell))
                    .cloned()
                {
                    if !info.skip_alloc_init {
                        if let super::super::i64_pair::PairArrayStorage::TypedArrays {
                            lo_arr,
                            hi_arr,
                        } = &info.storage
                        {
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
                    return self.emit_pair_array_whole_store(&info, *v).map(Some);
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_write(elem_ptr, *v).map(Some);
                }
                if let Some(&root) = self.pair_arrays().whole_ptrs.get(ptr) {
                    if let Some(info) = self.pair_arrays().get(root).cloned() {
                        return self.emit_pair_array_whole_store(&info, *v).map(Some);
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn pair_array_elem_index_expr(
        &mut self,
        index: super::super::i64_pair::PairArrayElemIndex,
    ) -> Res<Expr> {
        match index {
            super::super::i64_pair::PairArrayElemIndex::Const(k) => Ok(jsast::num(k as f64)),
            super::super::i64_pair::PairArrayElemIndex::InlineDynamic(iv) => self.expr_of(iv),
            super::super::i64_pair::PairArrayElemIndex::CapturedDynamic(pv) => {
                let name = self.name_of(pv).ok_or_else(|| {
                    decline(
                        OpClass::Place,
                        "captured dynamic pair-array pointer has no name",
                    )
                })?;
                Ok(jsast::id(name))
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
            .get(elem_ptr.root)
            .cloned()
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let mut stmts = Vec::new();
        let pair = match &info.storage {
            super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                let super::super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index else {
                    return Err(decline(
                        OpClass::Place,
                        "dynamic index into scalar-slot pair array",
                    ));
                };
                let (lo_name, hi_name) = slots
                    .get(&k)
                    .ok_or_else(|| decline(OpClass::Place, "missing scalar slot in pair array"))?;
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
        };
        self.bind_i64_pair_result(res, stmts, pair)
    }

    fn emit_pair_array_elem_write(
        &mut self,
        elem_ptr: super::super::i64_pair::PairArrayElemPtr,
        val: ValueId,
    ) -> Res<Vec<Stmt>> {
        let info = self
            .pair_arrays()
            .get(elem_ptr.root)
            .cloned()
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let (lo, hi) = self.pair_of(val)?;
        let mut stmts = Vec::new();
        match &info.storage {
            super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                let super::super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index else {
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
        }
        Ok(stmts)
    }

    fn emit_pair_array_unpack_expr(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::PairArrayInfo,
        src: Expr,
    ) {
        match &info.storage {
            super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                super::super::i64_pair::emit_unpack_bigint_array_to_slots(
                    self, stmts, src, info.len, slots,
                );
            }
            super::super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                super::super::i64_pair::emit_unpack_bigint_array_to_typed_arrays(
                    self, stmts, src, info.len, lo_arr, hi_arr,
                );
            }
        }
    }

    fn emit_pair_array_elems(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::super::i64_pair::PairArrayInfo,
        elem_pairs: Vec<(Expr, Expr)>,
    ) {
        match &info.storage {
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
                    || jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)]);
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
                            jsast::AssignTarget::index(jsast::id(&dst_lo), jsast::num(k as f64)),
                            lo,
                        ));
                    }
                    if super::super::i64_pair::const_i32(&hi) != Some(0) {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id(&dst_hi), jsast::num(k as f64)),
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
        }
    }

    fn emit_pair_array_whole_store(
        &mut self,
        info: &super::super::i64_pair::PairArrayInfo,
        src_v: ValueId,
    ) -> Res<Vec<Stmt>> {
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
        self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr);
        Ok(stmts)
    }

    fn emit_pair_array_init_from_op(
        &mut self,
        info: &super::super::i64_pair::PairArrayInfo,
        op: &Op,
        res: ValueId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        match &op.kind {
            OpKind::Repeat { v, count } if *count as usize == info.len => {
                let (mut el_lo, mut el_hi) = self.pair_of(*v)?;
                match &info.storage {
                    super::super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                        if slots.len() > 1 {
                            el_lo = super::super::i64_pair::materialize(self, &mut stmts, el_lo);
                            el_hi = super::super::i64_pair::materialize(self, &mut stmts, el_hi);
                        }
                        let mut assigns = Vec::with_capacity(slots.len() * 2);
                        for (lo_name, hi_name) in slots.values() {
                            assigns.push((lo_name.clone(), el_lo.clone()));
                            assigns.push((hi_name.clone(), el_hi.clone()));
                        }
                        super::super::i64_pair::emit_parallel_scalar_assigns(
                            self, &mut stmts, assigns,
                        );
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
                        let alloc = || {
                            jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)])
                        };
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
                }
                Ok(stmts)
            }
            OpKind::Aggregate { fields, .. } if fields.len() == info.len => {
                let mut elem_pairs = Vec::with_capacity(fields.len());
                for &fv in fields {
                    elem_pairs.push(self.pair_of(fv)?);
                }
                self.emit_pair_array_elems(&mut stmts, info, elem_pairs);
                Ok(stmts)
            }
            OpKind::Const(tree) => {
                let folded = match tree {
                    rcgjs_object::jir::semantic::ConstTree::Aggregate(elems)
                    | rcgjs_object::jir::semantic::ConstTree::Slice(elems)
                        if elems.len() == info.len =>
                    {
                        elems
                            .iter()
                            .map(|e| self.const_i64_pair(e, info.elem_ty))
                            .collect::<Option<Vec<_>>>()
                    }
                    rcgjs_object::jir::semantic::ConstTree::Unit => {
                        Some(vec![(jsast::num(0.0), jsast::num(0.0)); info.len])
                    }
                    _ => None,
                };
                if let Some(elem_pairs) = folded {
                    self.emit_pair_array_elems(&mut stmts, info, elem_pairs);
                } else {
                    let src = self.op_expr(op, res)?;
                    self.emit_pair_array_unpack_expr(&mut stmts, info, src);
                }
                Ok(stmts)
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                let src_expr = self.expr_of(*src)?;
                self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr);
                Ok(stmts)
            }
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                if !self.is_byte_view_intrinsic(op) =>
            {
                match self.lower_call_like(op)? {
                    Lowered::Value(mut prelude, expr) | Lowered::Virtual(mut prelude, expr) => {
                        self.emit_pair_array_unpack_expr(&mut prelude, info, expr);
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
                self.emit_pair_array_unpack_expr(&mut stmts, info, src);
                Ok(stmts)
            }
        }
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
            glue: rcgjs_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            if path.is_empty() && self.is_null_niche_i64_value(*r) {
                return Ok(Some(Vec::new()));
            }
        }
        if let Some(result) = op.result {
            if let Some(info) = self.null_niche_i64_info(result) {
                let stmts = Vec::new();
                let pair = match &op.kind {
                    OpKind::Cast {
                        kind: rcgjs_object::jir::semantic::CastKind::Transmute,
                        v,
                        ..
                    } => self.pair_of(*v)?,
                    OpKind::Cast {
                        kind: rcgjs_object::jir::semantic::CastKind::Subtype,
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
                    OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant {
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
                    OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar {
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
                    let pair = self.i64_binary_pair_stmts(&mut stmts, *bin, *ty, *l, *r)?;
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
                let expr = self.i64_cast_expr_stmts(&mut stmts, *kind, *from, *to, *v)?;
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

    pub(super) fn bind_i64_pair_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        (lo, hi): (Expr, Expr),
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            let lo = snapshot_scratch(self, &mut stmts, lo);
            let hi = snapshot_scratch(self, &mut stmts, hi);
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
}

fn snapshot_scratch(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    let is_scratch = matches!(
        &expr,
        Expr::Ident(name)
            if name.as_str() == super::super::i64_pair::HELPER_HI
                || name.as_str() == super::super::i64_pair::HELPER_OVF
                || name.as_str() == super::super::i64_pair::HELPER_RL
                || name.as_str() == super::super::i64_pair::HELPER_RH
    );
    if is_scratch {
        let (bind, ident) = cx.temp(expr);
        stmts.push(bind);
        ident
    } else {
        expr
    }
}
