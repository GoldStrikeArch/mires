//! Aggregate, fixed-array repeat, TypedArray construction, and byte-splat transmute folding.

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::semantic::CastKind;
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldKey, FloatWidth, IntWidth, PinnedBoundary, TypeId, TypeKind,
    TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

impl<'a> JsCx<'a> {
    /// A fresh aggregate (`rvalue.rs::codegen_aggregate`), given the already lowered fields.
    pub fn aggregate(
        &mut self,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        values: Vec<Expr>,
        data_ty: Option<TypeId>,
    ) -> Res<Expr> {
        let table = self.table;
        let interns = self.interns;
        if table.is_zst(ty) {
            return Ok(jsast::undefined());
        }
        let Some(descriptor) = table.get(ty) else {
            return Err(decline(OpClass::Rvalue, "aggregate of an unknown type"));
        };
        // A transparent wrapper *is* its one non-1-ZST field.
        if let Some(inner) = descriptor.js.transparent {
            let is_union = matches!(
                descriptor.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            );
            if is_union {
                if active_field.is_some_and(|active| active != inner.field.as_u32()) {
                    return Ok(self.uninit_value(inner.ty));
                }
                return Ok(values.into_iter().next().unwrap_or_else(jsast::undefined));
            }
            return Ok(values
                .into_iter()
                .nth(inner.field.as_usize())
                .unwrap_or_else(jsast::undefined));
        }
        if let Some(size) = self.byte_layout_union_size(ty) {
            return self.aggregate_byte_layout_union(ty, size, active_field, values);
        }
        if let Some(layout) = self.pod_flat_layout(ty) {
            return self.aggregate_pod_flat(layout, values);
        }
        if let Some(info) = self.flat_i64_array_info(ty) {
            return self.aggregate_flat_i64_array_exprs(info, values);
        }
        if let Some(entry) = self.flat_fields_plan().and_then(|p| p.get(table, ty)) {
            match entry {
                crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                    if values.len() != arr.len {
                        return Err(decline(
                            OpClass::Rvalue,
                            format!(
                                "FlatFields standalone array aggregate element count mismatch: got {}, expected {}",
                                values.len(),
                                arr.len
                            ),
                        ));
                    }
                    return Ok(jsast::object(
                        arr.keys.iter().cloned().zip(values).collect(),
                    ));
                }
                crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                    if variant != 0 || active_field.is_some() {
                        return Err(decline(
                            OpClass::Rvalue,
                            "FlatFields struct aggregate with non-zero variant or active_field",
                        ));
                    }
                    return self.aggregate_flat_fields_struct(st, values);
                }
            }
        }
        match &descriptor.kind {
            TypeKind::Array { element, length } => {
                if !table.needs_clone(*element) && values.len() == *length as usize {
                    if let Some((ctor, is_float)) = typed_array_ctor(table, *element) {
                        let crosses_union = table.crosses_transparent_union(*element);
                        // Keep `Float32Array` for all lengths `>= 1` (needed for IEEE-754 f32
                        // rounding); for `f64` (exact in JS `Number`), apply the same `>= 8`
                        // threshold as integer arrays when optimized without raw byte derefs or
                        // transparent-union (`MaybeUninit<f64>`) elements so small `[f64; 2..7]`
                        // points allocate inline as `PACKED_DOUBLE_ELEMENTS` JS arrays.
                        let always_float_ta = ctor == "Float32Array"
                            || (is_float
                                && (crosses_union
                                    || !self.opts.is_optimized()
                                    || self.plans.byte_views.raw_byte_derefs()));
                        let use_typed_array = if always_float_ta {
                            (1..=0x7fff_ffff).contains(length)
                        } else {
                            self.opts.is_optimized() && (8..=0x7fff_ffff).contains(length)
                        };
                        if use_typed_array {
                            if values
                                .iter()
                                .all(|v| is_typed_array_zero_elem(v, is_float, crosses_union))
                            {
                                return Ok(jsast::new(
                                    jsast::id(ctor),
                                    vec![jsast::num(*length as f64)],
                                ));
                            }
                            if let Some(first) = values.first() {
                                if super::super::ast_util::is_pure_atom(first)
                                    && values.iter().skip(1).all(|v| v == first)
                                {
                                    let alloc = jsast::new(
                                        jsast::id(ctor),
                                        vec![jsast::num(*length as f64)],
                                    );
                                    return Ok(jsast::method_call(
                                        alloc,
                                        "fill",
                                        vec![first.clone()],
                                    ));
                                }
                            }
                            if is_float && values.len() <= 256 {
                                return Ok(jsast::method_call(jsast::id(ctor), "of", values));
                            }
                        }
                    }
                }
                Ok(jsast::array(values))
            }
            TypeKind::Closure { .. } | TypeKind::CoroutineClosure { .. } => {
                Ok(jsast::array(values))
            }
            TypeKind::Coroutine(..) => {
                let upvars = values
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| (index.to_string(), value))
                    .collect();
                value::enum_value(table, interns, ty, 0, upvars)
                    .ok_or_else(|| decline(OpClass::Rvalue, "coroutine aggregate"))
            }
            TypeKind::Tuple(_) => Ok(if values.is_empty() {
                jsast::undefined()
            } else {
                jsast::array(values)
            }),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Enum { variants, .. } => {
                    let Some(descriptor) =
                        variants.get(mires_object::jir::types::VariantIdx(variant))
                    else {
                        return Err(decline(OpClass::Rvalue, "aggregate of a missing variant"));
                    };
                    let mut entries = Vec::new();
                    match active_field {
                        Some(field) => {
                            if let (Some(value), Some(field)) = (
                                values.into_iter().next(),
                                descriptor
                                    .fields
                                    .get(mires_object::jir::types::FieldIdx(field)),
                            ) {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                        None => {
                            for (field, value) in descriptor.fields.iter().zip(values) {
                                if matches!(field.key, FieldKey::Transparent) {
                                    continue;
                                }
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                    }
                    value::enum_value(table, interns, ty, variant, entries)
                        .ok_or_else(|| decline(OpClass::Rvalue, "enum aggregate"))
                }
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    let mut entries = Vec::new();
                    match active_field {
                        Some(field) => {
                            if let (Some(value), Some(field)) = (
                                values.into_iter().next(),
                                fields.get(mires_object::jir::types::FieldIdx(field)),
                            ) {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                        None => {
                            for (field, value) in fields.iter().zip(values) {
                                entries.push((self.aggregate_key(field.key)?, value));
                            }
                        }
                    }
                    Ok(jsast::object(entries))
                }
                AdtKind::Opaque => Err(decline(OpClass::Rvalue, "aggregate of an opaque type")),
            },
            TypeKind::RawPointer { pointee, .. } => {
                let mut values = values.into_iter();
                let (Some(data), Some(meta)) = (values.next(), values.next()) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "a raw pointer aggregate needs a data pointer and its metadata",
                    ));
                };
                if matches!(value::kind(table, *pointee), Some(TypeKind::Dynamic { .. })) {
                    Ok(shim_call(ShimHelper::DynFromRaw, vec![data, meta]))
                } else {
                    let data_val = match &data {
                        Expr::Ident(name) => self.unique_ssa_ident_value(name),
                        _ => None,
                    };
                    let meta_val = match &meta {
                        Expr::Ident(name) => self.unique_ssa_ident_value(name),
                        _ => None,
                    };
                    let result_val =
                        self.infer_raw_ptr_aggregate_result(ty, *pointee, data_val, meta_val);
                    self.build_fat_for_value(
                        Self::fat_ptr_spec(*pointee, true, data, meta)
                            .with_data_ty(data_ty)
                            .with_result_val(result_val)
                            .with_data_val(data_val),
                    )
                }
            }
            other => Err(decline(
                OpClass::Rvalue,
                format!("aggregate of a `{other:?}` type"),
            )),
        }
    }

    fn aggregate_flat_fields_struct(
        &mut self,
        layout: &crate::plan::flat_fields::FlatStructLayout,
        values: Vec<Expr>,
    ) -> Res<Expr> {
        use crate::plan::flat_fields::{FlatFieldsPlan, FlatStructField};

        if values.len() != layout.fields.len() {
            return Err(decline(
                OpClass::Rvalue,
                format!(
                    "FlatFields struct aggregate field count mismatch: got {}, expected {}",
                    values.len(),
                    layout.fields.len()
                ),
            ));
        }

        enum PreparedField {
            Zst(Option<Expr>),
            Direct(String, Expr),
            InlinePairs(Vec<(String, Expr)>),
            UnpackMembers {
                val: Expr,
                /// `(dest_full_key, src_member_key)`
                pairs: Vec<(String, String)>,
            },
            UnpackIndexed {
                val: Expr,
                keys: Vec<String>,
            },
        }

        let mut prepared = Vec::with_capacity(layout.fields.len());
        let mut last_seq_idx: Option<usize> = None;

        for (idx, (field, val)) in layout.fields.iter().zip(values).enumerate() {
            match field {
                FlatStructField::Zst => {
                    if jsast::is_droppable(&val) {
                        prepared.push(PreparedField::Zst(None));
                    } else {
                        last_seq_idx = Some(idx);
                        prepared.push(PreparedField::Zst(Some(val)));
                    }
                }
                FlatStructField::Direct { key, .. } => {
                    prepared.push(PreparedField::Direct(key.clone(), val));
                }
                FlatStructField::UnboxedString { key, .. } => {
                    prepared.push(PreparedField::Direct(
                        key.clone(),
                        Self::unwrap_native_string_expr(val),
                    ));
                }
                FlatStructField::FlatArray {
                    array_ty,
                    len,
                    keys,
                    ..
                } => {
                    let is_standalone = self
                        .flat_fields_plan()
                        .and_then(|p| p.standalone_array(self.table, *array_ty))
                        .is_some();
                    if is_standalone {
                        match try_extract_flat_object_exact_keys(val, *len, |i| {
                            FlatFieldsPlan::standalone_index_key(i)
                        }) {
                            Ok(inline_vals) => {
                                let pairs = keys.iter().cloned().zip(inline_vals).collect();
                                prepared.push(PreparedField::InlinePairs(pairs));
                            }
                            Err(val) => {
                                if !super::super::ast_util::is_pure_atom(&val) {
                                    last_seq_idx = Some(idx);
                                }
                                let pairs = keys
                                    .iter()
                                    .enumerate()
                                    .map(|(i, k)| {
                                        (k.clone(), FlatFieldsPlan::standalone_index_key(i))
                                    })
                                    .collect();
                                prepared.push(PreparedField::UnpackMembers { val, pairs });
                            }
                        }
                    } else {
                        match try_extract_inline_array_elems(val, *len) {
                            Ok(inline_vals) => {
                                let pairs = keys.iter().cloned().zip(inline_vals).collect();
                                prepared.push(PreparedField::InlinePairs(pairs));
                            }
                            Err(val) => {
                                if !super::super::ast_util::is_pure_atom(&val) {
                                    last_seq_idx = Some(idx);
                                }
                                prepared.push(PreparedField::UnpackIndexed {
                                    val,
                                    keys: keys.clone(),
                                });
                            }
                        }
                    }
                }
                FlatStructField::FlatStruct { leaves, .. } => {
                    let expected_len = leaves.len();
                    match try_extract_flat_object_exact_keys(val, expected_len, |i| {
                        leaves[i].suffix.clone()
                    }) {
                        Ok(inline_vals) => {
                            let pairs = leaves
                                .iter()
                                .map(|l| l.full_key.clone())
                                .zip(inline_vals)
                                .collect();
                            prepared.push(PreparedField::InlinePairs(pairs));
                        }
                        Err(val) => {
                            if !super::super::ast_util::is_pure_atom(&val) {
                                last_seq_idx = Some(idx);
                            }
                            let pairs = leaves
                                .iter()
                                .map(|l| (l.full_key.clone(), l.suffix.clone()))
                                .collect();
                            prepared.push(PreparedField::UnpackMembers { val, pairs });
                        }
                    }
                }
            }
        }

        let mut seq: Vec<Expr> = Vec::new();
        let mut entries: Vec<(String, Expr)> = Vec::with_capacity(layout.total_js_keys);

        let bind_into_seq = |cx: &mut Self, seq: &mut Vec<Expr>, e: Expr| -> Expr {
            let (bind, id) = cx.temp(e);
            if let Stmt::ExprStmt(s) = bind {
                seq.push(s);
            }
            id
        };

        for (idx, field) in prepared.into_iter().enumerate() {
            let before_later_seq = last_seq_idx.is_some_and(|last| idx < last);
            match field {
                PreparedField::Zst(Some(e)) => seq.push(e),
                PreparedField::Zst(None) => {}
                PreparedField::Direct(key, val) => {
                    let v = if before_later_seq && !is_const_literal_expr(&val) {
                        bind_into_seq(self, &mut seq, val)
                    } else {
                        val
                    };
                    entries.push((key, v));
                }
                PreparedField::InlinePairs(pairs) => {
                    for (k, val) in pairs {
                        let v = if before_later_seq && !is_const_literal_expr(&val) {
                            bind_into_seq(self, &mut seq, val)
                        } else {
                            val
                        };
                        entries.push((k, v));
                    }
                }
                PreparedField::UnpackMembers { val, pairs } => {
                    let base = if super::super::ast_util::is_pure_atom(&val) {
                        val
                    } else {
                        bind_into_seq(self, &mut seq, val)
                    };
                    for (dst_k, src_k) in pairs {
                        let read = jsast::member(base.clone(), src_k);
                        let v = if before_later_seq {
                            bind_into_seq(self, &mut seq, read)
                        } else {
                            read
                        };
                        entries.push((dst_k, v));
                    }
                }
                PreparedField::UnpackIndexed { val, keys } => {
                    let base = if super::super::ast_util::is_pure_atom(&val) {
                        val
                    } else {
                        bind_into_seq(self, &mut seq, val)
                    };
                    for (i, dst_k) in keys.into_iter().enumerate() {
                        let read = jsast::index(base.clone(), jsast::num(i as f64));
                        let v = if before_later_seq {
                            bind_into_seq(self, &mut seq, read)
                        } else {
                            read
                        };
                        entries.push((dst_k, v));
                    }
                }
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

    /// Unwraps a `{ s: expr }` `NativeString` expression (including one at the tail of an
    /// `Expr::Seq`) directly to its inner JS string expression without allocating a wrapper
    /// object, falling back to `expr.s` for arbitrary expressions.
    pub(in crate::lower::js) fn unwrap_native_string_expr(expr: Expr) -> Expr {
        match expr {
            Expr::Object(mut entries)
                if entries.len() == 1
                    && entries[0].0.as_plain().is_some_and(|p| p.as_str() == "s") =>
            {
                entries.pop().expect("checked len == 1").1
            }
            Expr::Seq(mut items)
                if items.last().is_some_and(|last| {
                    matches!(
                        last,
                        Expr::Object(entries)
                            if entries.len() == 1
                                && entries[0]
                                    .0
                                    .as_plain()
                                    .is_some_and(|p| p.as_str() == "s")
                    )
                }) =>
            {
                let Some(Expr::Object(mut entries)) = items.pop() else {
                    unreachable!("checked above");
                };
                let inner = entries.pop().expect("checked len == 1").1;
                items.push(inner);
                if items.len() == 1 {
                    items.pop().expect("checked len == 1")
                } else {
                    Expr::Seq(items)
                }
            }
            other => jsast::member(other, "s"),
        }
    }

    fn aggregate_pod_flat(
        &mut self,
        layout: &crate::plan::pod_flat::PodFlatLayout,
        values: Vec<Expr>,
    ) -> Res<Expr> {
        use crate::plan::pod_flat::PodFlatFieldKind;

        if values.len() != layout.fields.len() {
            return Err(decline(
                OpClass::Rvalue,
                format!(
                    "PodFlat aggregate field count mismatch: got {}, expected {}",
                    values.len(),
                    layout.fields.len()
                ),
            ));
        }
        let ctor = layout.elem.ta_ctor();
        let all_byte_leaves = layout
            .fields
            .iter()
            .all(|f| matches!(f, PodFlatFieldKind::Zst | PodFlatFieldKind::ByteLeaf { .. }));
        if all_byte_leaves && layout.len <= 16 {
            let mut in_offset_order = true;
            let mut prev_off: Option<u64> = None;
            for f in &layout.fields {
                if let PodFlatFieldKind::ByteLeaf { offset } = f {
                    if prev_off.is_some_and(|p| *offset <= p) {
                        in_offset_order = false;
                        break;
                    }
                    prev_off = Some(*offset);
                }
            }
            let any_effect = values
                .iter()
                .any(super::super::ast_util::expr_has_side_effect);
            let must_materialize = !in_offset_order && any_effect;
            let mut seq: Vec<Expr> = Vec::new();
            let mut slots: Vec<Option<Expr>> = vec![None; layout.len as usize];
            for (kind, val) in layout.fields.iter().zip(values) {
                match kind {
                    PodFlatFieldKind::Zst => {
                        if !jsast::is_droppable(&val) {
                            seq.push(val);
                        }
                    }
                    PodFlatFieldKind::ByteLeaf { offset } => {
                        let slot_val =
                            if must_materialize && !super::super::ast_util::is_pure_atom(&val) {
                                let (bind, id) = self.temp(val);
                                if let Stmt::ExprStmt(e) = bind {
                                    seq.push(e);
                                }
                                id
                            } else {
                                val
                            };
                        slots[*offset as usize] = Some(slot_val);
                    }
                    PodFlatFieldKind::SubBytes { .. } => unreachable!("checked all_byte_leaves"),
                }
            }
            let elems: Vec<Expr> = slots
                .into_iter()
                .map(|s| s.unwrap_or_else(|| jsast::num(0)))
                .collect();
            let constructed = if elems
                .iter()
                .all(|e| is_typed_array_zero_elem(e, false, false))
            {
                jsast::new(jsast::id(ctor), vec![jsast::num(layout.len as f64)])
            } else {
                jsast::new(jsast::id(ctor), vec![jsast::array(elems)])
            };
            return Ok(if seq.is_empty() {
                constructed
            } else {
                seq.push(constructed);
                jsast::seq(seq)
            });
        }
        let alloc = jsast::new(jsast::id(ctor), vec![jsast::num(layout.len as f64)]);
        let (bind_t, t_id) = self.temp(alloc);
        let mut seq = Vec::with_capacity(layout.fields.len() + 2);
        if let Stmt::ExprStmt(e) = bind_t {
            seq.push(e);
        }
        for (kind, val) in layout.fields.iter().zip(values) {
            match kind {
                PodFlatFieldKind::Zst => {
                    if !jsast::is_droppable(&val) {
                        seq.push(val);
                    }
                }
                PodFlatFieldKind::ByteLeaf { offset } => {
                    if !is_typed_array_zero_elem(&val, false, false) {
                        seq.push(jsast::assign(
                            jsast::AssignTarget::index(t_id.clone(), jsast::num(*offset as f64)),
                            val,
                        ));
                    }
                }
                PodFlatFieldKind::SubBytes { offset, len, .. } => {
                    if is_fresh_zero_byte_ta(&val, *len) {
                        continue;
                    }
                    let val = if dynamic_witness::enabled() {
                        let v_id = if matches!(&val, Expr::Ident(_)) {
                            val
                        } else {
                            let tmp = self.alloc_temp();
                            seq.push(jsast::assign(jsast::AssignTarget::ident(tmp.clone()), val));
                            jsast::id(tmp)
                        };
                        let cond = jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Ne, v_id.clone(), Expr::Null),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(v_id.clone(), "length"),
                                jsast::num(*len as f64),
                            ),
                        );
                        seq.push(dynamic_witness::js_shadow_abort_expr(
                            WitnessPass::PodFlat,
                            "PodFlat Aggregate SubBytes length violated",
                            cond,
                        ));
                        v_id
                    } else {
                        val
                    };
                    let mut args = vec![val];
                    if *offset > 0 {
                        args.push(jsast::num(*offset as f64));
                    }
                    seq.push(jsast::method_call(t_id.clone(), "set", args));
                }
            }
        }
        seq.push(t_id);
        Ok(jsast::seq(seq))
    }

    fn aggregate_key(&self, key: FieldKey) -> Res<String> {
        match self.field_key(key, OpClass::Rvalue)? {
            super::super::ResolvedFieldKey::Name(name) => Ok(name.to_owned()),
            super::super::ResolvedFieldKey::Index(index) => Ok(index.to_string()),
            super::super::ResolvedFieldKey::Transparent => Err(decline(
                OpClass::Rvalue,
                "a struct field with no key (zero-sized aggregate reached the object row)",
            )),
        }
    }

    /// `[v; N]` (`rvalue.rs`, `Repeat` arm). `element` is the element expression read without a
    /// clone; `is_constant` says whether it builds a fresh value at every evaluation.
    pub fn repeat(
        &mut self,
        element_ty: TypeId,
        element: Expr,
        count: u64,
        is_constant: bool,
    ) -> Expr {
        if let Some(arr_layout) = self
            .flat_fields_plan()
            .and_then(|p| p.standalone_array_for_elem_len(self.table, element_ty, count as usize))
        {
            let keys = arr_layout.keys.clone();
            if !self.table.needs_clone(element_ty) {
                if is_cheap_repeat_atom(&element) {
                    return jsast::object(keys.into_iter().map(|k| (k, element.clone())).collect());
                }
                let (bind, tmp) = self.temp(element);
                let obj = jsast::object(keys.into_iter().map(|k| (k, tmp.clone())).collect());
                return Lowered::Value(vec![bind], obj)
                    .into_expr()
                    .expect("temp binding is an assignment");
            }
            let (setup, mut elements) = OperandEvaluation::repeat(true, is_constant)
                .capture(vec![element], |value| self.temp(value));
            let element = elements.pop().expect("one repeat operand");
            let repeated = jsast::object(
                keys.into_iter()
                    .map(|k| {
                        let val = if is_constant {
                            element.clone()
                        } else {
                            self.clone_value(element_ty, element.clone())
                        };
                        (k, val)
                    })
                    .collect(),
            );
            return Lowered::Value(setup, repeated)
                .into_expr()
                .expect("operand captures are assignments");
        }
        if self.opts.is_optimized()
            && (matches!(count, 2 | 4 | 8) || (count == 16 && self.has_i128_limbs()))
            && matches!(
                value::kind(self.table, self.table.peeled(element_ty)),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            && jsast::is_droppable(&element)
            && self.all_byte_repeats_folded_by_transmute(element_ty, count)
        {
            return jsast::undefined();
        }
        if !self.table.needs_clone(element_ty) {
            if let Some((ctor, true)) = typed_array_ctor(self.table, element_ty) {
                let crosses_union = self.table.crosses_transparent_union(element_ty);
                let always_float_ta = ctor == "Float32Array"
                    || crosses_union
                    || !self.opts.is_optimized()
                    || self.plans.byte_views.raw_byte_derefs();
                if always_float_ta {
                    if count == 0 {
                        return if jsast::is_droppable(&element) {
                            jsast::array(Vec::new())
                        } else {
                            jsast::seq(vec![element, jsast::array(Vec::new())])
                        };
                    }
                    if count <= 0x7fff_ffff {
                        let alloc = jsast::new(jsast::id(ctor), vec![jsast::num(count as f64)]);
                        return if is_typed_array_zero_elem(&element, true, crosses_union) {
                            alloc
                        } else {
                            jsast::method_call(alloc, "fill", vec![element])
                        };
                    }
                }
            }
            if self.opts.is_optimized() {
                if (8..=0x7fff_ffff).contains(&count) {
                    if let Some((ctor, is_float)) = typed_array_ctor(self.table, element_ty) {
                        let alloc = jsast::new(jsast::id(ctor), vec![jsast::num(count as f64)]);
                        let crosses_union = self.table.crosses_transparent_union(element_ty);
                        return if is_typed_array_zero_elem(&element, is_float, crosses_union) {
                            alloc
                        } else {
                            jsast::method_call(alloc, "fill", vec![element])
                        };
                    }
                }
                if count == 0 {
                    return if jsast::is_droppable(&element) {
                        jsast::array(Vec::new())
                    } else {
                        jsast::seq(vec![element, jsast::array(Vec::new())])
                    };
                }
                if count == 1 {
                    return jsast::array(vec![element]);
                }
                if count <= 16 {
                    if is_cheap_repeat_atom(&element) {
                        return jsast::array(vec![element; count as usize]);
                    }
                    let (bind, tmp) = self.temp(element);
                    return Lowered::Value(vec![bind], jsast::array(vec![tmp; count as usize]))
                        .into_expr()
                        .expect("temp binding is an assignment");
                }
                if count <= 256 {
                    return shim_call(
                        ShimHelper::ArrRepeat,
                        vec![jsast::num(count as f64), element],
                    );
                }
            }
            return jsast::method_call(
                jsast::new(jsast::id("Array"), vec![jsast::num(count as f64)]),
                "fill",
                vec![element],
            );
        }
        let (setup, mut elements) = OperandEvaluation::repeat(true, is_constant)
            .capture(vec![element], |value| self.temp(value));
        let element = elements.pop().expect("one repeat operand");
        let repeated = if self.opts.is_optimized() {
            if count == 0 {
                jsast::array(Vec::new())
            } else {
                let cloned = if is_constant {
                    element
                } else {
                    self.clone_value(element_ty, element)
                };
                if count <= 4 {
                    jsast::array(vec![cloned; count as usize])
                } else {
                    shim_call(
                        ShimHelper::ArrRepeatFn,
                        vec![jsast::num(count as f64), jsast::arrow(vec![], cloned)],
                    )
                }
            }
        } else {
            let cloned = if is_constant {
                element
            } else {
                self.clone_value(element_ty, element)
            };
            jsast::call(
                jsast::member(jsast::id("Array"), "from"),
                vec![
                    jsast::object_of(vec![("length", jsast::num(count as f64))]),
                    jsast::arrow(vec![], cloned),
                ],
            )
        };
        Lowered::Value(setup, repeated)
            .into_expr()
            .expect("operand captures are assignments")
    }

    fn aggregate_flat_i64_array_exprs(
        &mut self,
        info: crate::plan::flat_i64_array::FlatI64ArrayInfo,
        values: Vec<Expr>,
    ) -> Res<Expr> {
        if values.len() != info.len {
            return Err(decline(
                OpClass::Rvalue,
                format!(
                    "FlatI64Array aggregate element count mismatch: got {}, expected {}",
                    values.len(),
                    info.len
                ),
            ));
        }
        let mut seq = Vec::new();
        let mut lanes = Vec::with_capacity(info.len * 2);
        let mut all_zero = true;
        for expr in values {
            if matches!(&expr, Expr::BigInt(s) if s == "0") {
                lanes.push(jsast::num(0.0));
                lanes.push(jsast::num(0.0));
                continue;
            }
            all_zero = false;
            let atom = if super::super::i64_pair::is_trivial(&expr) {
                expr
            } else {
                let (bind, tmp) = self.temp(expr);
                if let Stmt::ExprStmt(e) = bind {
                    seq.push(e);
                }
                tmp
            };
            let (lo, hi) = super::super::i64_pair::BigIntExpr::from_bigint(atom)
                .unpack_to_pair()
                .into_pair();
            lanes.push(lo);
            lanes.push(hi);
        }
        let constructed = if all_zero {
            super::super::constant::flat_i64_array_zero_expr(info)
        } else {
            jsast::new(jsast::id("Int32Array"), vec![jsast::array(lanes)])
        };
        Ok(if seq.is_empty() {
            constructed
        } else {
            seq.push(constructed);
            jsast::seq(seq)
        })
    }

    pub(in super::super) fn flat_i64_operand_pair(
        &mut self,
        seq: &mut Vec<Expr>,
        v: ValueId,
    ) -> Res<super::super::i64_pair::I64PairExpr> {
        if let Some(pair) = self.state.i64_pair(v) {
            return Ok(pair.clone());
        }
        if self.is_i64_pair_value(v) {
            return self.pair_of(v);
        }
        if let Some(mires_jir_ssa::repr::Op {
            kind: OpKind::Const(tree),
            ..
        }) = self.def_of(v)
        {
            if let Some(pair) = self.const_i64_pair_expr(tree, self.ty_of(v)?) {
                return Ok(pair);
            }
        }
        let expr = self.expr_of(v)?;
        let atom = if super::super::i64_pair::is_trivial(&expr) {
            expr
        } else {
            let (bind, tmp) = self.temp(expr);
            if let Stmt::ExprStmt(e) = bind {
                seq.push(e);
            }
            tmp
        };
        Ok(super::super::i64_pair::BigIntExpr::from_bigint(atom).unpack_to_pair())
    }

    /// Lowers `[e0, e1, ...]` of a committed `FlatI64Array` into an interleaved
    /// `new Int32Array([lo0, hi0, ...])` (or `new Int32Array(2 * N)` when all-zero).
    pub(in super::super) fn lower_flat_i64_array_aggregate(
        &mut self,
        info: crate::plan::flat_i64_array::FlatI64ArrayInfo,
        fields: &[ValueId],
    ) -> Res<Expr> {
        if fields.len() != info.len {
            return Err(decline(
                OpClass::Rvalue,
                format!(
                    "FlatI64Array aggregate element count mismatch: got {}, expected {}",
                    fields.len(),
                    info.len
                ),
            ));
        }
        let mut seq: Vec<Expr> = Vec::new();
        let mut pairs: Vec<super::super::i64_pair::I64PairExpr> = Vec::with_capacity(info.len);
        for &fv in fields {
            pairs.push(self.flat_i64_operand_pair(&mut seq, fv)?);
        }
        let all_zero = pairs.iter().all(|pair| {
            pair.is_zero()
                && jsast::is_droppable(pair.lo.as_expr())
                && jsast::is_droppable(pair.hi.as_expr())
        });
        let constructed = if all_zero {
            jsast::new(
                jsast::id("Int32Array"),
                vec![jsast::num((info.len * 2) as f64)],
            )
        } else {
            let mut lanes = Vec::with_capacity(info.len * 2);
            for pair in pairs {
                let (lo, hi) = pair.into_pair();
                lanes.push(lo);
                lanes.push(hi);
            }
            jsast::new(jsast::id("Int32Array"), vec![jsast::array(lanes)])
        };
        Ok(if seq.is_empty() {
            constructed
        } else {
            seq.push(constructed);
            jsast::seq(seq)
        })
    }

    /// Lowers `[e; N]` of a committed `FlatI64Array` into `new Int32Array(2 * N)` (zero),
    /// `new Int32Array(2 * N).fill(c)` (equal constant lanes), `new Int32Array([lo, hi, ...])`
    /// (`N <= 16`), or a compact loop initializer (`N > 16`).
    pub(in super::super) fn lower_flat_i64_array_repeat(
        &mut self,
        info: crate::plan::flat_i64_array::FlatI64ArrayInfo,
        v: ValueId,
    ) -> Res<Expr> {
        let mut seq: Vec<Expr> = Vec::new();
        let pair = self.flat_i64_operand_pair(&mut seq, v)?;
        let lanes = info.len * 2;
        if pair.is_zero()
            && jsast::is_droppable(pair.lo.as_expr())
            && jsast::is_droppable(pair.hi.as_expr())
        {
            let alloc = jsast::new(jsast::id("Int32Array"), vec![jsast::num(lanes as f64)]);
            return Ok(if seq.is_empty() {
                alloc
            } else {
                seq.push(alloc);
                jsast::seq(seq)
            });
        }
        if let (Some(cl), Some(ch)) = (pair.lo.const_val(), pair.hi.const_val()) {
            if cl == ch
                && jsast::is_droppable(pair.lo.as_expr())
                && jsast::is_droppable(pair.hi.as_expr())
            {
                let filled = jsast::method_call(
                    jsast::new(jsast::id("Int32Array"), vec![jsast::num(lanes as f64)]),
                    "fill",
                    vec![jsast::num(f64::from(cl))],
                );
                return Ok(if seq.is_empty() {
                    filled
                } else {
                    seq.push(filled);
                    jsast::seq(seq)
                });
            }
        }
        let (mut lo, mut hi) = pair.into_pair();
        let constructed = if info.len <= 16 {
            if info.len > 1 && !super::super::ast_util::is_pure_atom(&lo) {
                let (bind, tmp) = self.temp(lo);
                if let Stmt::ExprStmt(e) = bind {
                    seq.push(e);
                }
                lo = tmp;
            }
            if info.len > 1 && !super::super::ast_util::is_pure_atom(&hi) {
                let (bind, tmp) = self.temp(hi);
                if let Stmt::ExprStmt(e) = bind {
                    seq.push(e);
                }
                hi = tmp;
            }
            let mut elems = Vec::with_capacity(lanes);
            for _ in 0..info.len {
                elems.push(lo.clone());
                elems.push(hi.clone());
            }
            jsast::new(jsast::id("Int32Array"), vec![jsast::array(elems)])
        } else {
            let body = vec![
                Stmt::Let(
                    "$a".to_owned(),
                    Some(jsast::new(
                        jsast::id("Int32Array"),
                        vec![jsast::num(lanes as f64)],
                    )),
                ),
                Stmt::Let("$i".to_owned(), Some(jsast::num(0.0))),
                jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, jsast::id("$i"), jsast::num(lanes as f64)),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id("$a"), jsast::id("$i")),
                            jsast::id("$lo"),
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::id("$a"),
                                jsast::binary(
                                    jsast::BinOp::BitOr,
                                    jsast::id("$i"),
                                    jsast::num(1.0),
                                ),
                            ),
                            jsast::id("$hi"),
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$i"),
                            jsast::i32_wrap(jsast::binary(
                                jsast::BinOp::Add,
                                jsast::id("$i"),
                                jsast::num(2.0),
                            )),
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("$a"))),
            ];
            jsast::call(
                jsast::arrow_block(vec!["$lo".to_owned(), "$hi".to_owned()], body),
                vec![lo, hi],
            )
        };
        Ok(if seq.is_empty() {
            constructed
        } else {
            seq.push(constructed);
            jsast::seq(seq)
        })
    }

    /// Folds `[x; 8]` / `[x, x, ..., x]` -> `u64`/`i64` transmutes (e.g. `u64::from_ne_bytes([x; 8])`
    /// in `hashbrown`) into `Math.imul(x & 255, 0x01010101)` for both `(lo, hi)` `Int32` lanes
    /// (or exact `Int32` constants for constant bytes), eliminating `new Uint8Array(8).fill(x)`.
    pub(in super::super) fn try_fold_byte_splat_to_i64_pair(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Option<super::super::i64_pair::I64PairExpr>> {
        use super::super::i64_pair::{I64PairExpr, Int32Expr};
        if !self.is_i64_ty(to_ty) || !is_byte_array_of_len(self.table, from_ty, 8) {
            return Ok(None);
        }
        let Some(splat_src) = self.extract_byte_splat_source(operand, 8) else {
            return Ok(None);
        };
        match splat_src {
            ByteSplatSource::Const(byte) => {
                let lane = u32::from(byte).wrapping_mul(0x0101_0101) as i32;
                let lit = Int32Expr::lit(lane);
                Ok(Some(I64PairExpr::new(lit.clone(), lit)))
            }
            ByteSplatSource::Value(v) => {
                let x = self.expr_of(v)?;
                let byte = jsast::binary(jsast::BinOp::BitAnd, x, jsast::num(255));
                let lane = Int32Expr::imul(byte, jsast::num(f64::from(0x0101_0101u32)))
                    .materialize(self, stmts);
                Ok(Some(I64PairExpr::new(lane.clone(), lane)))
            }
        }
    }

    /// Folds `[x; 16]` / `[x, x, ..., x]` -> `u128`/`i128` transmutes into
    /// `Math.imul(x & 255, 0x01010101)` across all four signed-`Int32` limbs.
    pub(in super::super) fn try_fold_byte_splat_to_i128_limbs(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<Option<super::super::i128_limbs::I128LimbsExpr>> {
        use super::super::i128_limbs::I128LimbsExpr;
        use super::super::i64_pair::Int32Expr;
        if !self.is_i128_ty(to_ty) || !is_byte_array_of_len(self.table, from_ty, 16) {
            return Ok(None);
        }
        let Some(splat_src) = self.extract_byte_splat_source(operand, 16) else {
            return Ok(None);
        };
        match splat_src {
            ByteSplatSource::Const(byte) => {
                let lane = u32::from(byte).wrapping_mul(0x0101_0101) as i32;
                let lit = Int32Expr::lit(lane);
                Ok(Some(I128LimbsExpr::new([
                    lit.clone(),
                    lit.clone(),
                    lit.clone(),
                    lit,
                ])))
            }
            ByteSplatSource::Value(v) => {
                let x = self.expr_of(v)?;
                let byte = jsast::binary(jsast::BinOp::BitAnd, x, jsast::num(255));
                let lane = Int32Expr::imul(byte, jsast::num(f64::from(0x0101_0101u32)))
                    .materialize(self, stmts);
                Ok(Some(I128LimbsExpr::new([
                    lane.clone(),
                    lane.clone(),
                    lane.clone(),
                    lane,
                ])))
            }
        }
    }

    /// Folds `[x; 2]` -> `u16`/`i16` and `[x; 4]` -> `u32`/`i32` transmutes from an SSA `ValueId`.
    pub(in super::super) fn try_fold_byte_splat_to_int(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
        int32_only: bool,
    ) -> Res<Option<Expr>> {
        let Some((signed, bits)) = self.table.int_info(to_ty) else {
            return Ok(None);
        };
        if !matches!(bits, 16 | 32) {
            return Ok(None);
        }
        let width = u64::from(bits / 8);
        if !is_byte_array_of_len(self.table, from_ty, width) {
            return Ok(None);
        }
        let Some(splat_src) = self.extract_byte_splat_source(operand, width) else {
            return Ok(None);
        };
        let expr = match splat_src {
            ByteSplatSource::Const(byte) => {
                fold_const_byte_splat_int(byte, bits, signed, int32_only)
            }
            ByteSplatSource::Value(v) => {
                let x = self.expr_of(v)?;
                fold_dyn_byte_splat_int(x, bits, signed, int32_only)
            }
        };
        Ok(Some(expr))
    }

    /// Folds a syntactic byte-splat expression (`new Uint8Array(N).fill(x)`, `new Uint8Array(N)`,
    /// `new Array(N).fill(x)`, or `[x, x, ...]`) transmuted to `u16`/`i16`/`u32`/`i32`.
    pub(super) fn try_fold_byte_splat_expr(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
        int32_only: bool,
    ) -> Option<Expr> {
        let (signed, bits) = self.table.int_info(to_ty)?;
        if !matches!(bits, 16 | 32) {
            return None;
        }
        let width = u64::from(bits / 8);
        if !is_byte_array_of_len(self.table, from_ty, width) {
            return None;
        }
        if let Some(elem) = extract_syntactic_byte_splat(value, width) {
            if let Expr::Num(n) = elem {
                if n.is_finite() && n.fract() == 0.0 && (-128.0..=255.0).contains(&n) {
                    return Some(fold_const_byte_splat_int(
                        n as i64 as u8,
                        bits,
                        signed,
                        int32_only,
                    ));
                }
            }
            return Some(fold_dyn_byte_splat_int(elem, bits, signed, int32_only));
        }
        if let Expr::Ident(var_name) = value {
            let mut matching = self
                .plan
                .names
                .iter()
                .filter_map(|(&v, name)| (name == var_name).then_some(v));
            let val_id = matching.next()?;
            if matching.next().is_some() {
                return None;
            }
            match self.extract_byte_splat_source(val_id, width)? {
                ByteSplatSource::Const(byte) => {
                    return Some(fold_const_byte_splat_int(byte, bits, signed, int32_only));
                }
                ByteSplatSource::Value(v) if !self.is_inline(v) => {
                    let elem_name = self.plan.names.get(&v)?;
                    return Some(fold_dyn_byte_splat_int(
                        jsast::id(elem_name.clone()),
                        bits,
                        signed,
                        int32_only,
                    ));
                }
                ByteSplatSource::Value(_) => {}
            }
        }
        None
    }

    /// True iff `v` has a lowered JS name in `self.plan.names` that is not shared with any other
    /// `ValueId` (so no phi/coalesced write can overwrite that JS binding between definition and use).
    fn has_unique_plan_name(&self, v: ValueId) -> bool {
        let Some(name) = self.plan.names.get(&v) else {
            return false;
        };
        self.plan
            .names
            .iter()
            .filter(|(_, n)| *n == name)
            .take(2)
            .count()
            == 1
    }

    /// Proves that none of the byte-array values in `chain` (nor any transitive `Move` alias, which
    /// shares the same JS array object without cloning) is ever mutated, borrowed, passed to a call
    /// or terminator edge, or otherwise escaped in `self.func`.
    fn byte_splat_chain_is_unmutated(&self, chain: &[ValueId]) -> bool {
        let mut checked = std::collections::BTreeSet::new();
        let mut frontier: std::collections::BTreeSet<ValueId> = chain.iter().copied().collect();
        while !frontier.is_empty() {
            let batch = std::mem::take(&mut frontier);
            for &v in &batch {
                checked.insert(v);
            }
            for block in &self.func.blocks {
                let mut bad_term = false;
                block.term.for_each_use(|u| {
                    if batch.contains(&u) {
                        bad_term = true;
                    }
                });
                if bad_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut uses_batch = false;
                    op.kind.for_each_use(|u| {
                        if batch.contains(&u) {
                            uses_batch = true;
                        }
                    });
                    if !uses_batch {
                        continue;
                    }
                    match &op.kind {
                        // `Copy` of `[u8; N]` clones the array, so mutations to the copy cannot
                        // affect the source value. (If the copy is on `chain`, it is already in
                        // `checked`/`batch`.)
                        OpKind::Copy(_) => {}
                        // `Move` forwards the same JS array object without cloning, so any
                        // downstream mutation/escape through the moved result mutates the source.
                        OpKind::Move(_) => {
                            if let Some(res) = op.result {
                                if !checked.contains(&res) {
                                    frontier.insert(res);
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            to,
                            ..
                        } if self.table.int_info(*to).is_some() => {}
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) && args.len() == 1
                                && op.result.is_some_and(|r| {
                                    self.table.int_info(self.func.values[r].ty).is_some()
                                }) => {}
                        OpKind::Field { .. } => {}
                        OpKind::Drop {
                            glue: mires_object::jir::semantic::DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// Resolves `operand` through `Copy`/`Move` to a `Repeat { v, count: width }` or homogeneous
    /// `Aggregate` of `width` byte elements, provided the byte array is never mutated/aliased
    /// before the transmute and reading `v` at the transmute site cannot reorder side effects.
    fn extract_byte_splat_source(&self, operand: ValueId, width: u64) -> Option<ByteSplatSource> {
        let mut cur = operand;
        let mut seen = std::collections::BTreeSet::new();
        let mut chain = Vec::new();
        while seen.insert(cur) {
            chain.push(cur);
            let op = self.def_of(cur)?;
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Repeat { v, count } if *count == width => {
                    if !self.byte_splat_chain_is_unmutated(&chain) {
                        return None;
                    }
                    if let Some(c) = self.resolve_const_byte(*v) {
                        return Some(ByteSplatSource::Const(c));
                    }
                    if self.is_inline(cur) || (!self.is_inline(*v) && self.has_unique_plan_name(*v))
                    {
                        return Some(ByteSplatSource::Value(*v));
                    }
                    return None;
                }
                OpKind::Aggregate { fields, .. } if fields.len() == width as usize => {
                    let first = *fields.first()?;
                    if !self.byte_splat_chain_is_unmutated(&chain) {
                        return None;
                    }
                    if let Some(c) = self.resolve_const_byte(first) {
                        if fields[1..]
                            .iter()
                            .all(|f| self.resolve_const_byte(*f) == Some(c))
                        {
                            return Some(ByteSplatSource::Const(c));
                        }
                    }
                    if fields[1..].iter().all(|f| *f == first)
                        && (self.is_inline(cur)
                            || (!self.is_inline(first) && self.has_unique_plan_name(first)))
                    {
                        return Some(ByteSplatSource::Value(first));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn resolve_const_byte(&self, mut v: ValueId) -> Option<u8> {
        let mut seen = std::collections::BTreeSet::new();
        while seen.insert(v) {
            let op = self.def_of(v)?;
            match op.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                    return Some(bits as u8);
                }
                _ => return None,
            }
        }
        None
    }

    /// True iff `self.func` contains at least one `OpKind::Repeat` of `[element_ty; count]` and
    /// EVERY such repeat in `self.func` is consumed solely by a byte-splat integer `Transmute`
    /// (so non-inlined repeat bindings can emit droppable `undefined` and be removed by AST DCE).
    fn all_byte_repeats_folded_by_transmute(&self, element_ty: TypeId, count: u64) -> bool {
        let table = self.table;
        let peeled_el = table.peeled(element_ty);
        let target_bits = (count * 8) as u32;
        let mut seeds = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let OpKind::Repeat { v, count: c } = op.kind {
                    if let Some(res) = op.result {
                        if c == count && table.peeled(self.func.values[v].ty) == peeled_el {
                            let safe_elem = self.resolve_const_byte(v).is_some()
                                || self.is_inline(res)
                                || (!self.is_inline(v) && self.has_unique_plan_name(v));
                            if !safe_elem {
                                return false;
                            }
                            seeds.push(res);
                        }
                    }
                }
            }
        }
        if seeds.is_empty() {
            return false;
        }
        let mut uses: Vec<Vec<Option<&mires_jir_ssa::repr::Op>>> =
            (0..self.func.values.len()).map(|_| Vec::new()).collect();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    uses[u.0 as usize].push(Some(op));
                });
            }
            block.term.for_each_use(|u| {
                uses[u.0 as usize].push(None);
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        while let Some(v) = queue.pop() {
            if !seen.insert(v) {
                continue;
            }
            for site in &uses[v.0 as usize] {
                let Some(op) = site else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: cast_src,
                        to,
                        ..
                    } if matches!(table.int_info(*to), Some((_, b)) if b == target_bits)
                        && match target_bits {
                            64 => self.is_i64_ty(*to),
                            128 => op.result.is_some_and(|r| self.is_i128_limbs_value(r)),
                            _ => !self.is_inline(*cast_src) && self.has_unique_plan_name(*cast_src),
                        } => {}
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            self.interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && op.result.is_some_and(|r| {
                            let rt = self.func.values[r].ty;
                            matches!(table.int_info(rt), Some((_, b)) if b == target_bits)
                                && match target_bits {
                                    64 => self.is_i64_ty(rt),
                                    128 => self.is_i128_limbs_value(r),
                                    _ => true,
                                }
                        }) => {}
                    OpKind::Drop {
                        glue: mires_object::jir::semantic::DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                }
            }
        }
        true
    }
}

enum ByteSplatSource {
    Const(u8),
    Value(ValueId),
}

fn is_fresh_zero_byte_ta(expr: &Expr, expected_len: u64) -> bool {
    let Expr::New(ctor, args) = expr else {
        return false;
    };
    matches!(ctor.as_ref(), Expr::Ident(id) if id == "Uint8Array" || id == "Int8Array")
        && matches!(
            args.as_slice(),
            [jsast::ArgOrElem::Value(arg)] if *arg == jsast::num(expected_len as f64)
        )
}

fn is_byte_array_of_len(table: &TypeTable, ty: TypeId, expected_len: u64) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Array { element, length })
            if *length == expected_len
                && matches!(
                    value::kind(table, table.peeled(*element)),
                    Some(TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    })
                )
    )
}

fn fold_const_byte_splat_int(byte: u8, bits: u32, signed: bool, int32_only: bool) -> Expr {
    match bits {
        16 => {
            let v = u16::from(byte).wrapping_mul(0x0101);
            if signed {
                jsast::num(f64::from(v as i16))
            } else {
                jsast::num(f64::from(v))
            }
        }
        32 => {
            let v = u32::from(byte).wrapping_mul(0x0101_0101);
            if signed || int32_only {
                jsast::num(f64::from(v as i32))
            } else {
                jsast::num(f64::from(v))
            }
        }
        _ => unreachable!("fold_const_byte_splat_int only supports 16 or 32 bits"),
    }
}

fn fold_dyn_byte_splat_int(x: Expr, bits: u32, signed: bool, int32_only: bool) -> Expr {
    let byte = jsast::binary(jsast::BinOp::BitAnd, x, jsast::num(255));
    match bits {
        16 => {
            let prod = jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![byte, jsast::num(f64::from(0x0101u32))],
            );
            if signed {
                jsast::binary(
                    jsast::BinOp::Shr,
                    jsast::binary(jsast::BinOp::Shl, prod, jsast::num(16)),
                    jsast::num(16),
                )
            } else {
                prod
            }
        }
        32 => {
            let prod = jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![byte, jsast::num(f64::from(0x0101_0101u32))],
            );
            if signed || int32_only {
                prod
            } else {
                jsast::u32_wrap(prod)
            }
        }
        _ => unreachable!("fold_dyn_byte_splat_int only supports 16 or 32 bits"),
    }
}

fn extract_syntactic_byte_splat(expr: &Expr, width: u64) -> Option<Expr> {
    let expected_n = jsast::num(width as f64);
    match expr {
        // `new Uint8Array(N)` / `new Int8Array(N)` -> all zeros.
        Expr::New(ctor, args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(arg)] if *arg == expected_n)
                && matches!(ctor.as_ref(), Expr::Ident(id) if id == "Uint8Array" || id == "Int8Array") =>
        {
            Some(jsast::num(0))
        }
        // `new Uint8Array(N).fill(x)` / `new Int8Array(N).fill(x)` / `new Array(N).fill(x)`.
        Expr::Call(callee, args) => {
            let [jsast::ArgOrElem::Value(fill_arg)] = args.as_slice() else {
                return None;
            };
            let Expr::Member(recv, method) = callee.as_ref() else {
                return None;
            };
            if method != "fill" {
                return None;
            }
            let Expr::New(ctor, new_args) = recv.as_ref() else {
                return None;
            };
            if matches!(new_args.as_slice(), [jsast::ArgOrElem::Value(arg)] if *arg == expected_n)
                && matches!(ctor.as_ref(), Expr::Ident(id) if matches!(id.as_str(), "Uint8Array" | "Int8Array" | "Array"))
            {
                Some(fill_arg.clone())
            } else {
                None
            }
        }
        // `[x, x, ...]` with identical pure atoms.
        Expr::Array(elems) if elems.len() == width as usize => {
            let first = elems.first()?.as_value()?;
            if matches!(first, Expr::Ident(_) | Expr::Num(_))
                && elems[1..].iter().all(|e| e.as_value() == Some(first))
            {
                Some(first.clone())
            } else {
                None
            }
        }
        // `($t = x, [$t, $t, ...])` from non-atomic packed repeat.
        Expr::Seq(items) if items.len() == 2 => {
            let Expr::Assign(jsast::AssignTarget::Ident(tmp), rhs) = &items[0] else {
                return None;
            };
            let Expr::Array(elems) = &items[1] else {
                return None;
            };
            if elems.len() == width as usize
                && elems
                    .iter()
                    .all(|e| matches!(e, jsast::ArgOrElem::Value(Expr::Ident(id)) if id == tmp))
            {
                Some((**rhs).clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Destructures an inline JS object literal `{ k0: e0, k1: e1, ... }` when its keys match
/// `expected_key(0..expected_len)` in exact declaration order, returning `Err(expr)` otherwise.
fn try_extract_flat_object_exact_keys(
    expr: Expr,
    expected_len: usize,
    expected_key: impl Fn(usize) -> String,
) -> Result<Vec<Expr>, Expr> {
    let matches = match &expr {
        Expr::Object(entries) if entries.len() == expected_len => entries
            .iter()
            .enumerate()
            .all(|(i, (k, _))| k.as_plain().is_some_and(|p| p.as_str() == expected_key(i))),
        _ => false,
    };
    if !matches {
        return Err(expr);
    }
    let Expr::Object(entries) = expr else {
        unreachable!("checked above")
    };
    Ok(entries.into_iter().map(|(_, v)| v).collect())
}

/// Destructures an inline JS array or numeric TypedArray construction (`[e0, ...]`,
/// `<TA>.of(e0, ...)`, `new <TA>(N)`, or `new <TA>(N).fill(atom)`) into `expected_len` element
/// expressions without allocating a temporary array, returning `Err(expr)` otherwise.
fn try_extract_inline_array_elems(expr: Expr, expected_len: usize) -> Result<Vec<Expr>, Expr> {
    match &expr {
        Expr::Array(items)
            if items.len() == expected_len && !items.iter().any(jsast::ArgOrElem::is_spread) =>
        {
            let Expr::Array(items) = expr else {
                unreachable!()
            };
            return Ok(items
                .into_iter()
                .map(|item| item.into_value().expect("checked non-spread"))
                .collect());
        }
        Expr::New(callee, args)
            if matches!(
                callee.as_ref(),
                Expr::Ident(ctor)
                    if super::super::ast_util::TypedArrayKind::from_ctor_name(ctor).is_some()
            ) && matches!(
                args.as_slice(),
                [jsast::ArgOrElem::Value(Expr::Num(n))]
                    if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && (*n as usize) == expected_len
            ) =>
        {
            return Ok(vec![jsast::num(0.0); expected_len]);
        }
        Expr::Call(callee, args) => {
            if let Expr::Member(recv, method) = callee.as_ref() {
                if method == "of"
                    && args.len() == expected_len
                    && !args.iter().any(jsast::ArgOrElem::is_spread)
                    && matches!(
                        recv.as_ref(),
                        Expr::Ident(ctor)
                            if super::super::ast_util::TypedArrayKind::from_ctor_name(ctor)
                                .is_some()
                    )
                {
                    let Expr::Call(_, args) = expr else {
                        unreachable!()
                    };
                    return Ok(args
                        .into_iter()
                        .map(|arg| arg.into_value().expect("checked non-spread"))
                        .collect());
                }
                if method == "fill" {
                    if let [jsast::ArgOrElem::Value(fill_val)] = args.as_slice() {
                        if is_cheap_repeat_atom(fill_val) {
                            if let Expr::New(ctor, new_args) = recv.as_ref() {
                                if matches!(
                                    ctor.as_ref(),
                                    Expr::Ident(c)
                                        if super::super::ast_util::TypedArrayKind::from_ctor_name(c)
                                            .is_some()
                                ) && matches!(
                                    new_args.as_slice(),
                                    [jsast::ArgOrElem::Value(Expr::Num(n))]
                                        if n.is_finite()
                                            && *n >= 0.0
                                            && n.fract() == 0.0
                                            && (*n as usize) == expected_len
                                ) {
                                    return Ok(vec![fill_val.clone(); expected_len]);
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Err(expr)
}

fn is_const_literal_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Str(_)
    )
}

/// Whether `expr` is a pure, cheap atomic expression safe to repeat directly in a packed
/// JavaScript array literal `[v, v, ...]` without introducing a temp or code bloat.
fn is_cheap_repeat_atom(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Undefined
            | Expr::Ident(_)
    ) || matches!(expr, Expr::Str(s) if s.len() <= 16)
}

/// Returns `(ctor_name, is_float)` when `element_ty` (unwrapping transparent wrappers and
/// transparent unions such as `MaybeUninit<T>` of identical byte size) has a TypedArray-eligible
/// scalar JS representation.
pub(in super::super) fn typed_array_ctor(
    table: &TypeTable,
    element_ty: TypeId,
) -> Option<(&'static str, bool)> {
    // Reject opaque host handles (e.g. `JsValue`, `JsObject`, `JsString`) and transparent wrappers
    // around them: their layout peels to a `u32` handle index in Rust metadata, but at runtime
    // they hold arbitrary JS values that cannot be stored in a numeric TypedArray.
    let mut cur = element_ty;
    for _ in 0..16 {
        let desc = table.get(cur)?;
        if desc.boundary() != PinnedBoundary::None || desc.boundary_kind() != BoundaryKind::None {
            return None;
        }
        let Some(inner) = desc.js.transparent else {
            break;
        };
        if inner.ty == cur {
            break;
        }
        cur = inner.ty;
    }
    let peeled = table.peeled(element_ty);
    if value::size_of(table, element_ty)? != value::size_of(table, peeled)? {
        return None;
    }
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        }) => Some(("Uint8Array", false)),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W8,
        }) => Some(("Int8Array", false)),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        }) => Some(("Uint16Array", false)),
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        }) => Some(("Int16Array", false)),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        }) => Some(("Uint32Array", false)),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }) if matches!(
            table.enum_repr(peeled),
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
            ))
        ) =>
        {
            Some(("Uint32Array", false))
        }
        Some(TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        }) => Some(("Int32Array", false)),
        Some(TypeKind::Float(FloatWidth::F32)) => Some(("Float32Array", true)),
        Some(TypeKind::Float(FloatWidth::F64)) => Some(("Float64Array", true)),
        _ => None,
    }
}

/// Whether `element` initializes every lane of a newly constructed JS TypedArray to all-zero bits
/// (so `new <TypedArray>(N)` needs no `.fill(...)`).
///
/// For `Float32Array`/`Float64Array`, `-0.0` is NOT treated as zero because its sign bit differs
/// from `+0.0`. For transparent unions (`MaybeUninit<T>`), `undefined` / pure `void ...` represents
/// uninitialized storage, for which TypedArray's spec-guaranteed zero fill is sound.
pub(in super::super) fn is_typed_array_zero_elem(
    element: &Expr,
    is_float: bool,
    crosses_union: bool,
) -> bool {
    if matches!(element, Expr::Num(n) if *n == 0.0 && (!is_float || n.is_sign_positive())) {
        return true;
    }
    if !is_float
        && matches!(
            element,
            Expr::Unary(jsast::UnOp::Neg, inner)
                if matches!(inner.as_ref(), Expr::Num(n) if *n == 0.0)
        )
    {
        return true;
    }
    if crosses_union {
        if matches!(element, Expr::Undefined) {
            return true;
        }
        if matches!(
            element,
            Expr::Unary(jsast::UnOp::Void, inner)
                if super::super::ast_util::is_side_effect_free_expr(inner)
        ) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod small_f64_tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::plan::Plan;
    use crate::opts::{OptimizerConfig, Opts, Profile};
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeTable};

    #[test]
    fn small_f64_arrays_use_plain_js_array_while_f32_large_and_raw_bv_keep_typed_array() {
        let mut table = TypeTable::new();
        let interns = Interns::new();
        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let t_f64 = TypeId(1);
        let t_f32 = TypeId(2);
        let t_f64_2 = TypeId(3);
        let t_f64_8 = TypeId(4);
        let t_f32_2 = TypeId(5);
        table.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(t_f64),
        });
        table.insert(TypeDescriptor {
            id: t_f32,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_f32),
        });
        for (tid, el, len, sz, al) in [
            (t_f64_2, t_f64, 2, 16, nz8),
            (t_f64_8, t_f64, 8, 64, nz8),
            (t_f32_2, t_f32, 2, 8, nz4),
        ] {
            table.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Array {
                    element: el,
                    length: len,
                },
                layout: LayoutFacts::sized(sz, al),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(tid)
                },
            });
        }
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: t_f64,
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
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

        // Small `[f64; 2]` aggregate and repeat -> plain PACKED_DOUBLE JS array literals.
        let agg_f64_2 = cx
            .aggregate(t_f64_2, 0, None, vec![jsast::id("x"), jsast::id("y")], None)
            .unwrap();
        assert_eq!(jsast::expr_to_string(&agg_f64_2), "[x, y]");
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_f64, Expr::Num(0.0), 2, true)),
            "[0, 0]"
        );
        // `[f64; 8]` stays `Float64Array`.
        let agg_f64_8 = cx
            .aggregate(
                t_f64_8,
                0,
                None,
                (0..8).map(|i| jsast::num(f64::from(i))).collect(),
                None,
            )
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&agg_f64_8),
            "Float64Array.of(0, 1, 2, 3, 4, 5, 6, 7)"
        );
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_f64, Expr::Num(0.0), 8, true)),
            "new Float64Array(8)"
        );
        // `[f32; 2]` MUST keep `Float32Array` for IEEE-754 f32 rounding!
        let agg_f32_2 = cx
            .aggregate(t_f32_2, 0, None, vec![jsast::id("x"), jsast::id("y")], None)
            .unwrap();
        assert_eq!(jsast::expr_to_string(&agg_f32_2), "Float32Array.of(x, y)");
        assert_eq!(
            jsast::expr_to_string(&cx.repeat(t_f32, Expr::Num(0.0), 2, true)),
            "new Float32Array(2)"
        );

        // Under `ByteViewPlan::RawByteDerefs`, `[f64; 2]` fails closed to `Float64Array`.
        let mut raw_plans = crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS;
        raw_plans.byte_views = ByteViewPlan::RawByteDerefs;
        let mut cx_raw = JsCx::for_test(
            &func,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &raw_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let agg_raw = cx_raw
            .aggregate(t_f64_2, 0, None, vec![jsast::id("x"), jsast::id("y")], None)
            .unwrap();
        assert_eq!(jsast::expr_to_string(&agg_raw), "Float64Array.of(x, y)");
    }
}
