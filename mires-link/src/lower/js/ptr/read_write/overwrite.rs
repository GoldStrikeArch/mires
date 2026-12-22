//! Indirect overwrite / `_put` fast paths and scalar / `PodFlat` array copy helpers.

use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldDescriptor, RepresentationCandidate, SpecializedEnumRepr,
    TypeDescriptor, TypeId, TypeKind, VariantDescriptor, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::{shim_call, value, JsCx, Res};
use super::super::{IndirectDest, RawPtrExpr, SlotKey};
use super::le_bytes::pod_flat_window_ta_guard;
use super::read::add_const_offset;

impl<'a> JsCx<'a> {
    #[inline]
    fn flat_array_needs_box_tracking(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.flat_array_shape(pointee).is_some_and(|(elem, _)| {
            heap.ty_needs_box_tracking(self.table, pointee)
                || heap.ty_needs_box_tracking(self.table, elem)
        })
    }

    /// Whether storing an element of type `pointee` into a slot container (`buf[off]`) can use
    /// a direct `buf[off] = value` assignment (or pass `plain = true` to `write_array` /
    /// `copy` / `copy_nonoverlapping`) instead of `__rt._put` / `__rt._put_tracked`.
    pub(in super::super::super) fn can_direct_plain_store(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.opts.is_optimized()
            && !heap.needs_box_tracking(self.table, pointee)
            && !heap.needs_in_place_overwrite(self.table, pointee)
            && !self.flat_array_needs_box_tracking(pointee)
            && !self.interns.contains_str("__proto__")
    }

    /// Overwrites an indirect object value in place without rebinding any parent property/slot.
    pub(in super::super::super) fn overwrite_indirect(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by mires".to_owned(),
            ))]);
        }
        if self.opts.is_optimized()
            || self.flat_i64_array_info(pointee).is_some()
            || self.soa_array_layout(pointee).is_some()
        {
            match self.try_inline_overwrite(pointee, target, value) {
                Ok(stmts) => Ok(stmts),
                Err((target, value)) => Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::Overwrite,
                    vec![target, value],
                ))]),
            }
        } else {
            Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::Overwrite,
                vec![target, value],
            ))])
        }
    }

    /// The statements that store `value` into `dest`, an indirect aggregate storage destination
    /// (`ptr.rs::write_indirect`).
    pub fn write_indirect(
        &mut self,
        pointee: TypeId,
        dest: IndirectDest,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by mires".to_owned(),
            ))]);
        }
        let heap = self.heap();
        let direct_plain_store = self.can_direct_plain_store(pointee);
        let track_boxes = heap.needs_box_tracking(self.table, pointee)
            || self.flat_array_needs_box_tracking(pointee);
        let put_helper = if heap.is_unregistered_typed_heap() && !heap.non_rc_raw_alloc_reachable()
        {
            ShimHelper::PutTracked
        } else {
            ShimHelper::Put
        };
        let call = match dest {
            IndirectDest::Slot {
                base,
                key: SlotKey::Index(key),
            } => {
                let is_proto_key = matches!(&key, Expr::Str(k) if k == jsast::PROTO_KEY);
                if direct_plain_store && !is_proto_key {
                    return Ok(vec![jsast::assign_stmt(
                        jsast::AssignTarget::Index(Box::new(base), Box::new(key)),
                        value,
                    )]);
                }
                if self.opts.is_optimized()
                    && !self.ptr_byte_view_of_expr(&base).raw_byte_derefs()
                    && !self.interns.contains_str(jsast::PROTO_KEY)
                    && !is_proto_key
                {
                    match self.try_inline_slot_struct_put(
                        pointee,
                        base,
                        key,
                        value,
                        track_boxes,
                        put_helper,
                    ) {
                        Ok(stmts) => return Ok(stmts),
                        Err(orig) => {
                            let (base, key, value) = *orig;
                            let mut args = vec![base, key, value];
                            if put_helper == ShimHelper::Put && !track_boxes {
                                args.push(Expr::Bool(false));
                            }
                            return Ok(vec![jsast::expr_stmt(shim_call(put_helper, args))]);
                        }
                    }
                }
                let mut args = vec![base, key, value];
                if self.opts.is_optimized()
                    && !self.interns.contains_str("__proto__")
                    && put_helper == ShimHelper::Put
                    && !track_boxes
                {
                    args.push(Expr::Bool(false));
                }
                shim_call(put_helper, args)
            }
            IndirectDest::Slot {
                base,
                key: SlotKey::Field(name),
            } => shim_call(put_helper, vec![base, jsast::string(name), value]),
            IndirectDest::InPlace(target) => {
                return self.overwrite_indirect(pointee, target, value);
            }
        };
        Ok(vec![jsast::expr_stmt(call)])
    }

    /// Lowers `__rt._put(base, key, { f0: v0, ... })` for fixed-shape plain structs when
    /// `raw_byte_derefs` and `"__proto__"` are statically absent: overwrites an existing live
    /// object in place via direct field assignments (avoiding `__rt.overwrite`'s `for..in` loops
    /// and outer literal allocation), and on empty slots writes directly when `!track_boxes` or
    /// delegates to `_put` / `_put_tracked` when `_boxes` registration is required.
    fn try_inline_slot_struct_put(
        &mut self,
        pointee: TypeId,
        base: Expr,
        key: Expr,
        value: Expr,
        track_boxes: bool,
        put_helper: ShimHelper,
    ) -> Result<Vec<Stmt>, Box<(Expr, Expr, Expr)>> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        if table.crosses_transparent_union(pointee) || self.pod_flat_layout(peeled).is_some() {
            return Err(Box::new((base, key, value)));
        }
        let Some(desc) = table.get(peeled) else {
            return Err(Box::new((base, key, value)));
        };
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return Err(Box::new((base, key, value)));
        };
        if desc.candidate().is_special_repr() {
            return Err(Box::new((base, key, value)));
        }
        if fields.is_empty() || fields.len() > 12 {
            return Err(Box::new((base, key, value)));
        }
        let Some(keys) = self.collect_struct_prop_keys(peeled, fields.as_slice()) else {
            return Err(Box::new((base, key, value)));
        };
        let Expr::Object(ref entries) = value else {
            return Err(Box::new((base, key, value)));
        };
        if !object_matches_exact_keys(entries, &keys) {
            return Err(Box::new((base, key, value)));
        }
        let Expr::Object(entries) = value else {
            unreachable!()
        };
        let mut stmts = Vec::new();
        let b = self.bind_temp_if_needed(base, &mut stmts);
        let k = self.bind_temp_if_needed(key, &mut stmts);
        let mut evaluated = Vec::with_capacity(entries.len());
        for (fk, fv) in entries {
            let held = self.bind_atom(&mut stmts, fv).into_expr();
            evaluated.push((fk, held));
        }
        let (bind_old, old) = self.temp(jsast::index(b.clone(), k.clone()));
        stmts.push(bind_old);
        let is_obj = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, old.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, old.clone()),
                jsast::string("object"),
            ),
        );
        let mut then_stmts = Vec::with_capacity(evaluated.len());
        let mut obj_entries = Vec::with_capacity(evaluated.len());
        for (fk, fv) in evaluated {
            let jsast::PropKey::Plain(prop) = fk else {
                unreachable!("object_matches_exact_keys excludes PropKey::Proto");
            };
            then_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member_prop(old.clone(), prop.clone()),
                fv.clone(),
            ));
            obj_entries.push((jsast::PropKey::Plain(prop), fv));
        }
        let fresh_obj = jsast::object_keyed(obj_entries);
        let else_stmts = if !track_boxes {
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(b, k),
                fresh_obj,
            )]
        } else {
            vec![jsast::expr_stmt(shim_call(
                put_helper,
                vec![b, k, fresh_obj],
            ))]
        };
        stmts.push(jsast::if_else(is_obj, then_stmts, else_stmts));
        Ok(stmts)
    }

    fn collect_struct_prop_keys(
        &self,
        peeled: TypeId,
        fields: &[FieldDescriptor],
    ) -> Option<Vec<jsast::PropName>> {
        let mut keys: Vec<jsast::PropName> = Vec::with_capacity(fields.len());
        for (fi, field) in fields.iter().enumerate() {
            let k = value::key_name(self.interns, field.key)?;
            if self.is_split_i64_field(peeled, fi as u32) {
                let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&k);
                keys.push(jsast::PropName::try_new(k_lo)?);
                keys.push(jsast::PropName::try_new(k_hi)?);
            } else {
                keys.push(jsast::PropName::try_new(k)?);
            }
        }
        (keys.len() <= 12).then_some(keys)
    }

    /// Lowers `*target = value` on a bare indirect reference (`&mut T`) to direct field/element
    /// assignments without calling `__rt.overwrite` (avoiding `for..in`, `delete`, V8 dictionary
    /// mode transitions, and temporary object literal allocations).
    pub(in super::super) fn try_inline_overwrite(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        let Some(desc) = table.get(peeled) else {
            return Err((target, value));
        };
        if self.flat_i64_array_info(peeled).is_some() {
            return Ok(vec![jsast::expr_stmt(jsast::method_call(
                target,
                "set",
                vec![value],
            ))]);
        }
        if let Some((layout, length)) = self.soa_array_layout(peeled) {
            return Ok(self.soa_overwrite_cols_stmts(layout, length, target, value));
        }
        if let Some((element, length)) = self.flat_array_shape(peeled) {
            let max_len = if self.pod_flat_layout(peeled).is_some() {
                65_536
            } else {
                64
            };
            if (1..=max_len).contains(&length) && !self.table.needs_clone(element) {
                return self.try_inline_overwrite_scalar_array(
                    element,
                    length as usize,
                    target,
                    value,
                );
            }
            return Err((target, value));
        }
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => self.try_inline_overwrite_struct(peeled, desc, fields.as_slice(), target, value),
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
                self.try_inline_overwrite_enum(peeled, desc, variants.as_slice(), target, value)
            }
            TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 8 => {
                let mut stmts = Vec::new();
                let len = elems.len();
                if let Expr::Array(ref items) = value {
                    if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        let items = items
                            .into_iter()
                            .map(|item| item.into_value().expect("checked non-spread"))
                            .collect();
                        self.inline_overwrite_array_literal(target, items, &mut stmts);
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for i in 0..len {
                    let idx = jsast::num(i as f64);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    ));
                }
                Ok(stmts)
            }
            _ => Err((target, value)),
        }
    }

    fn try_inline_overwrite_struct(
        &mut self,
        peeled: TypeId,
        desc: &TypeDescriptor,
        fields: &[FieldDescriptor],
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let mut stmts = Vec::new();
        let flat_keys: Option<Vec<jsast::PropName>> = if self.heap().native_string_enabled()
            && desc.candidate() == RepresentationCandidate::String
        {
            Some(vec![
                jsast::PropName::from_static("s"),
                jsast::PropName::from_static("cap"),
            ])
        } else if self.heap().is_native_vec_ty(self.table, peeled)
            && crate::analysis::heap::is_direct_global_vec_ty(self.table, peeled)
        {
            Some(vec![
                jsast::PropName::from_static("buf"),
                jsast::PropName::from_static("len"),
            ])
        } else {
            None
        };
        if let Some(keys) = flat_keys {
            self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
            return Ok(stmts);
        }
        let candidate_safe = !matches!(
            desc.boundary_kind(),
            mires_object::jir::types::BoundaryKind::StdHashMap
                | mires_object::jir::types::BoundaryKind::StdHashSet
                if self.nested_clone.map || !self.all_baseline_carriers()
        ) && match desc.candidate() {
            RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => true,
            RepresentationCandidate::Vec
            | RepresentationCandidate::String
            | RepresentationCandidate::Box => self.all_baseline_carriers(),
            RepresentationCandidate::BTreeMap => {
                !self.nested_clone.map && self.all_baseline_carriers()
            }
            RepresentationCandidate::Rc
            | RepresentationCandidate::Arc
            | RepresentationCandidate::RefCell
            | RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLock
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard => {
                !self.nested_clone.rc_cell && self.all_baseline_carriers()
            }
        };
        if !candidate_safe || fields.is_empty() || fields.len() > 12 {
            return Err((target, value));
        }
        let Some(keys) = self.collect_struct_prop_keys(peeled, fields) else {
            return Err((target, value));
        };
        self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
        Ok(stmts)
    }

    fn try_inline_overwrite_enum(
        &mut self,
        peeled: TypeId,
        desc: &TypeDescriptor,
        variants: &[VariantDescriptor],
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let mut stmts = Vec::new();
        let (keys, is_uniform_int_tag) =
            if let Some(payload_keys) = value::uniform_int_tag_keys(table, self.interns, peeled) {
                let mut keys = Vec::with_capacity(1 + payload_keys.len());
                keys.push(jsast::PropName::from_static(value::TAG));
                for pk in payload_keys {
                    let Some(prop) = jsast::PropName::try_new(pk) else {
                        return Err((target, value));
                    };
                    keys.push(prop);
                }
                (keys, true)
            } else {
                if matches!(
                    table.enum_repr(peeled),
                    Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
                        fieldless: false
                    }))
                ) && desc.tag_key().is_none()
                    && variants.len() >= 2
                {
                    return Err((target, value));
                }
                let mut keys: Vec<jsast::PropName> = vec![jsast::PropName::from_static(value::TAG)];
                for variant in variants {
                    for field in &variant.fields {
                        let Some(prop) = value::key_name(self.interns, field.key)
                            .and_then(jsast::PropName::try_new)
                        else {
                            return Err((target, value));
                        };
                        if !keys.contains(&prop) {
                            keys.push(prop);
                        }
                    }
                }
                if keys.len() <= 1 || keys.len() > 1 + value::UNIFORM_INT_TAG_MAX_KEYS {
                    return Err((target, value));
                }
                (keys, false)
            };
        if let Expr::Object(ref entries) = value {
            let mut unique = std::collections::HashSet::with_capacity(entries.len());
            let all_known = entries.iter().all(|(k, v)| {
                (k.as_plain().is_some_and(|p| keys.contains(p))
                    || (is_uniform_int_tag && matches!(v, Expr::Undefined)))
                    && unique.insert(k.as_str())
            });
            if all_known {
                let Expr::Object(entries) = value else {
                    unreachable!()
                };
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let any_effect = entries
                    .iter()
                    .any(|(_, v)| super::super::super::ast_util::expr_has_side_effect(v));
                let mut by_key = std::collections::HashMap::with_capacity(entries.len());
                for (k, v) in entries {
                    let Some(prop) = k.as_plain() else {
                        continue;
                    };
                    if !keys.contains(prop) {
                        continue;
                    }
                    let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                    by_key.insert(prop.clone(), val);
                }
                for k in keys {
                    let rhs = by_key.remove(&k).unwrap_or_else(|| {
                        if is_uniform_int_tag {
                            value::uniform_int_tag_pad_expr(table, self.interns, peeled, k.as_str())
                        } else {
                            jsast::undefined()
                        }
                    });
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member_prop(t.clone(), k),
                        rhs,
                    ));
                }
                return Ok(stmts);
            }
        }
        let t = self.bind_temp_if_needed(target, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        for k in keys {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member_prop(t.clone(), k.clone()),
                jsast::member(v.clone(), k.into_string()),
            ));
        }
        Ok(stmts)
    }

    fn emit_overwrite_struct_keys(
        &mut self,
        target: Expr,
        value: Expr,
        keys: Vec<jsast::PropName>,
        stmts: &mut Vec<Stmt>,
    ) {
        if let Expr::Object(ref entries) = value {
            if object_matches_exact_keys(entries, &keys) {
                let Expr::Object(entries) = value else {
                    unreachable!()
                };
                let t = self.bind_temp_if_needed(target, stmts);
                let any_effect = entries
                    .iter()
                    .any(|(_, v)| super::super::super::ast_util::expr_has_side_effect(v));
                let mut evaluated = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let jsast::PropKey::Plain(prop) = k else {
                        unreachable!("object_matches_exact_keys excludes PropKey::Proto");
                    };
                    let val = self.bind_overwrite_field(v, any_effect, stmts);
                    evaluated.push((prop, val));
                }
                for (k, v) in evaluated {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member_prop(t.clone(), k),
                        v,
                    ));
                }
                return;
            }
        }
        let t = self.bind_temp_if_needed(target, stmts);
        let v = self.bind_temp_if_needed(value, stmts);
        for k in keys {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member_prop(t.clone(), k.clone()),
                jsast::member(v.clone(), k.into_string()),
            ));
        }
    }

    fn try_inline_overwrite_scalar_array(
        &mut self,
        element: TypeId,
        len: usize,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let mut stmts = Vec::new();
        if len <= 16 {
            if let Expr::Array(ref items) = value {
                if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                    let Expr::Array(items) = value else {
                        unreachable!()
                    };
                    let items = items
                        .into_iter()
                        .map(|item| item.into_value().expect("checked non-spread"))
                        .collect();
                    self.inline_overwrite_array_literal(target, items, &mut stmts);
                    return Ok(stmts);
                }
            }
        }
        let Some((ta_ctor, _)) = super::super::super::rvalue::typed_array_ctor(self.table, element)
        else {
            return Err((target, value));
        };
        // Strip redundant `.slice()` from `*dst = *src` on `&mut [T; N]` / `&[T; N]`:
        // `TypedArray.prototype.set` is memmove-safe and non-overlapping in safe Rust.
        let target_bv = self.ptr_byte_view_of_expr(&target);
        let (stripped_slice, value) = if !target_bv.raw_byte_derefs() {
            match value {
                Expr::Call(callee, args) if args.is_empty() => match *callee {
                    Expr::Member(inner, ref method)
                        if method == "slice" && matches!(inner.as_ref(), Expr::Ident(_)) =>
                    {
                        (true, *inner)
                    }
                    other => (false, Expr::Call(Box::new(other), args)),
                },
                other => (false, other),
            }
        } else {
            (false, value)
        };
        if !stripped_slice && !target_bv.elide_scale_scalar() {
            return Err((target, value));
        }
        // Overwriting with a freshly allocated zero-initialized numeric `TypedArray` (`new TA(N)`):
        // fill `target` in place (`t.fill(0, 0, N)` / zero loop) instead of allocating a temporary
        // `new TA(N)` on every overwrite just to copy zeros and discard it.
        let is_zero_new_ta = matches!(
            &value,
            Expr::New(callee, args)
                if matches!(callee.as_ref(), Expr::Ident(ctor) if ctor == ta_ctor)
                    && matches!(
                        ta_ctor,
                        "Uint8Array"
                            | "Int8Array"
                            | "Uint16Array"
                            | "Int16Array"
                            | "Uint32Array"
                            | "Int32Array"
                            | "Float32Array"
                            | "Float64Array"
                    )
                    && matches!(
                        args.as_slice(),
                        [jsast::ArgOrElem::Value(Expr::Num(n))]
                            if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && (*n as usize) == len
                    )
        );
        if is_zero_new_ta {
            let t = self.bind_temp_if_needed(target, &mut stmts);
            let is_ta = jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![t.clone()],
            );
            let fast = vec![jsast::expr_stmt(jsast::method_call(
                t.clone(),
                "fill",
                vec![jsast::num(0), jsast::num(0), jsast::num(len as f64)],
            ))];
            let slow = if len <= 4 {
                (0..len)
                    .map(|i| {
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(t.clone(), jsast::num(i as f64)),
                            jsast::num(0),
                        )
                    })
                    .collect()
            } else {
                let (init_i, idx_name) = self.temp_var(jsast::num(0));
                let idx = jsast::id(idx_name.clone());
                vec![
                    init_i,
                    jsast::while_(
                        jsast::binary(BinOp::Lt, idx.clone(), jsast::num(len as f64)),
                        vec![
                            jsast::assign_stmt(jsast::AssignTarget::index(t, idx), jsast::num(0)),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(idx_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ]
            };
            stmts.push(jsast::if_else(is_ta, fast, slow));
            return Ok(stmts);
        }
        let t = self.bind_temp_if_needed(target, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let is_ta = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![t.clone()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            t.clone(),
            "set",
            vec![v.clone()],
        ))];
        let slow = if len <= 4 {
            (0..len)
                .map(|i| {
                    let idx = jsast::num(i as f64);
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    )
                })
                .collect()
        } else {
            let (init_i, idx_name) = self.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            vec![
                init_i,
                jsast::while_(
                    jsast::binary(BinOp::Lt, idx.clone(), jsast::num(len as f64)),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(t, idx.clone()),
                            jsast::index(v, idx),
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
        stmts.push(jsast::if_else(is_ta, fast, slow));
        Ok(stmts)
    }

    /// Evaluates `target` then all `items` left-to-right into atoms and writes `t[0..len]`
    /// directly without allocating a temporary JS array literal.
    fn inline_overwrite_array_literal(
        &mut self,
        target: Expr,
        items: Vec<Expr>,
        stmts: &mut Vec<Stmt>,
    ) {
        let t = self.bind_temp_if_needed(target, stmts);
        let any_effect = items
            .iter()
            .any(super::super::super::ast_util::expr_has_side_effect);
        let mut evaluated = Vec::with_capacity(items.len());
        for item in items {
            let val = self.bind_overwrite_field(item, any_effect, stmts);
            evaluated.push(val);
        }
        for (i, val) in evaluated.into_iter().enumerate() {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(t.clone(), jsast::num(i as f64)),
                val,
            ));
        }
    }

    /// Binds an overwrite field/element value into a temporary unless all sibling fields are
    /// side-effect-free and `expr` only performs pure local scalar ops (cannot alias `target`).
    fn bind_overwrite_field(
        &mut self,
        expr: Expr,
        any_effect: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if !any_effect && is_pure_local_scalar_expr(&expr) {
            expr
        } else {
            self.bind_atom(stmts, expr).into_expr()
        }
    }

    pub(in super::super::super) fn emit_pod_flat_deref_write(
        &mut self,
        pointer: Expr,
        value: Expr,
        length: u64,
        pf_elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let p = self.bind_temp_if_needed(pointer, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let buf = ptr::slot_buf(p.clone());
        let off = ptr::slot_off(p.clone());
        let end = add_const_offset(&off, length);
        let guard = pod_flat_window_ta_guard(&p, &buf, &off, &end, pf_elem.ta_ctor(), Some(&v));
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            buf,
            "set",
            vec![v.clone(), off],
        ))];
        let slow = vec![jsast::expr_stmt(
            RawPtrExpr::from_expr(p)
                .into_window_unchecked()
                .write_array(v, false, false),
        )];
        stmts.push(jsast::if_else(guard, fast, slow));
        stmts
    }
}

/// True iff `entries` has the exact set of unique keys listed in `keys`.
fn object_matches_exact_keys(entries: &[(jsast::PropKey, Expr)], keys: &[jsast::PropName]) -> bool {
    if entries.len() != keys.len() {
        return false;
    }
    let mut unique = std::collections::HashSet::with_capacity(entries.len());
    entries
        .iter()
        .all(|(k, _)| k.as_plain().is_some_and(|p| keys.contains(p)) && unique.insert(k.as_str()))
}

/// Whether `expr` only reads local/scalar bindings and performs pure scalar ops (no property
/// loads, array indexing, calls, or mutations), so writing fields on `target` cannot change it.
fn is_pure_local_scalar_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Not | jsast::UnOp::BitNot | jsast::UnOp::Neg, inner) => {
            is_pure_local_scalar_expr(inner)
        }
        Expr::Binary(
            BinOp::BitOr
            | BinOp::UShr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            lhs,
            rhs,
        ) => is_pure_local_scalar_expr(lhs) && is_pure_local_scalar_expr(rhs),
        _ => false,
    }
}
