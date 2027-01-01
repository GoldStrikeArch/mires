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
            || self.byte_layout_union_size(pointee).is_some()
            || self.flat_i64_array_info(pointee).is_some()
            || self.soa_array_layout(pointee).is_some()
            || self
                .flat_fields_plan()
                .is_some_and(|p| p.get(table, pointee).is_some())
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
        let keys = if let Some(entry) = self.flat_fields_plan().and_then(|p| p.get(table, pointee))
        {
            let Some(keys) = flat_fields_entry_prop_keys(entry) else {
                return Err(Box::new((base, key, value)));
            };
            keys
        } else {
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
            if desc.candidate().is_special_repr()
                || matches!(
                    desc.boundary_kind(),
                    mires_object::jir::types::BoundaryKind::StdHashMap
                        | mires_object::jir::types::BoundaryKind::StdHashSet
                        | mires_object::jir::types::BoundaryKind::HostHashMap
                )
            {
                return Err(Box::new((base, key, value)));
            }
            if fields.is_empty() || fields.len() > 12 {
                return Err(Box::new((base, key, value)));
            }
            if fields.iter().any(|f| {
                table.is_indirect(f.ty) && self.heap().ty_needs_field_box_tracking(table, f.ty)
            }) {
                return Err(Box::new((base, key, value)));
            }
            let Some(keys) = self.collect_struct_prop_keys(peeled, fields.as_slice()) else {
                return Err(Box::new((base, key, value)));
            };
            keys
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
        if self.byte_layout_union_size(peeled).is_some() {
            return Ok(self.overwrite_byte_layout_union_stmts(target, value));
        }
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
        if let Some(entry) = self.flat_fields_plan().and_then(|p| p.get(table, pointee)) {
            let Some(keys) = flat_fields_entry_prop_keys(entry) else {
                return Err((target, value));
            };
            let mut stmts = Vec::new();
            self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
            return Ok(stmts);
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
                if elems.iter().any(|&elem| {
                    self.table.is_indirect(elem)
                        && self.heap().ty_needs_field_box_tracking(self.table, elem)
                }) {
                    return Err((target, value));
                }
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
            if self.heap().string_capacity_observed() {
                Some(vec![
                    jsast::PropName::from_static("s"),
                    jsast::PropName::from_static("cap"),
                ])
            } else {
                Some(vec![jsast::PropName::from_static("s")])
            }
        } else {
            match self.direct_vec_tier(peeled) {
                crate::plan::vec_repr::VecTier::Native { bare: false, .. } => Some(vec![
                    jsast::PropName::from_static("buf"),
                    jsast::PropName::from_static("len"),
                ]),
                crate::plan::vec_repr::VecTier::Native { bare: true, .. }
                | crate::plan::vec_repr::VecTier::Soa { .. } => return Err((target, value)),
                crate::plan::vec_repr::VecTier::Baseline => None,
            }
        };
        if let Some(keys) = flat_keys {
            self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
            return Ok(stmts);
        }
        let candidate_safe = !self
            .plans
            .repr
            .native_map_iters
            .is_some_and(|iters| iters.contains(&peeled))
            && !matches!(
                desc.boundary_kind(),
                mires_object::jir::types::BoundaryKind::StdHashMap
                    | mires_object::jir::types::BoundaryKind::StdHashSet
                    | mires_object::jir::types::BoundaryKind::HostHashMap
                    if self.nested_clone.map || !self.all_baseline_carriers()
            )
            && match desc.candidate() {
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
        if fields.iter().any(|f| {
            self.table.is_indirect(f.ty)
                && self.heap().ty_needs_field_box_tracking(self.table, f.ty)
        }) {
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
        if variants.iter().any(|v| {
            v.fields.iter().any(|f| {
                table.is_indirect(f.ty) && self.heap().ty_needs_field_box_tracking(table, f.ty)
            })
        }) {
            return Err((target, value));
        }
        let mut stmts = Vec::new();
        let (keys, is_uniform_int_tag) = match value::int_tag_shape(table, self.interns, peeled) {
            Some(value::IntTagShape::Uniform(payload_keys)) => {
                let mut keys = Vec::with_capacity(1 + payload_keys.len());
                keys.push(jsast::PropName::from_static(value::TAG));
                for pk in payload_keys {
                    let Some(prop) = jsast::PropName::try_new(pk) else {
                        return Err((target, value));
                    };
                    keys.push(prop);
                }
                (keys, true)
            }
            Some(value::IntTagShape::CompactPerVariant {
                variants: compact_variants,
                ..
            }) if compact_variants.len() <= value::COMPACT_ENUM_MAX_INLINE_OVERWRITE_VARIANTS => {
                return self.try_inline_overwrite_compact_enum(&compact_variants, target, value);
            }
            _ => {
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
            }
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

    /// Lowers `*target = value` on an [`value::IntTagShape::CompactPerVariant`] enum without
    /// calling `__rt.overwrite`:
    /// - Same-variant writes update only that variant's own keys, preserving the compact per-variant
    ///   hidden class with zero extra keys.
    /// - Cross-variant writes clear only GC-holding stale keys of the *previous* variant to typed
    ///   placeholders (`null` / `""` / `undefined`), keeping V8 fast properties (no `delete`
    ///   dictionary-mode transition) and NEVER touching or deleting non-Rust metadata properties
    ///   such as intrusive `$rc`.
    fn try_inline_overwrite_compact_enum(
        &mut self,
        compact_variants: &[value::CompactVariantLayout],
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let mut variant_props: Vec<Vec<(jsast::PropName, TypeId)>> =
            Vec::with_capacity(compact_variants.len());
        for layout in compact_variants {
            let mut props = Vec::with_capacity(layout.keys.len());
            for (k, fty) in &layout.keys {
                let Some(prop) = jsast::PropName::try_new(k.clone()) else {
                    return Err((target, value));
                };
                props.push((prop, *fty));
            }
            variant_props.push(props);
        }

        let mut stmts = Vec::new();
        if let Expr::Object(ref entries) = value {
            let known_variant = entries.first().and_then(|(k, v)| {
                if k != value::TAG {
                    return None;
                }
                let Expr::Num(n) = *v else { return None };
                if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
                    return None;
                }
                let idx = n as usize;
                (idx < variant_props.len()).then_some(idx)
            });
            if let Some(new_v) = known_variant {
                let new_props = &variant_props[new_v];
                let mut unique = std::collections::HashSet::with_capacity(entries.len());
                let all_known = entries[1..].iter().all(|(k, v)| {
                    (k.as_plain()
                        .is_some_and(|p| new_props.iter().any(|(np, _)| np == p))
                        || matches!(v, Expr::Undefined))
                        && unique.insert(k.as_str())
                });
                if all_known {
                    let Expr::Object(entries) = value else {
                        unreachable!()
                    };
                    let t = self.bind_temp_if_needed(target, &mut stmts);
                    let any_effect = entries[1..]
                        .iter()
                        .any(|(_, v)| super::super::super::ast_util::expr_has_side_effect(v));
                    let mut by_key = std::collections::HashMap::with_capacity(entries.len());
                    for (k, v) in entries.into_iter().skip(1) {
                        let Some(prop) = k.as_plain() else {
                            continue;
                        };
                        if !new_props.iter().any(|(np, _)| np == prop) {
                            continue;
                        }
                        let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                        by_key.insert(prop.clone(), val);
                    }
                    let mut clear_arms: Vec<(usize, Vec<Stmt>)> = Vec::new();
                    for (old_v, old_props) in variant_props.iter().enumerate() {
                        if old_v == new_v {
                            continue;
                        }
                        let mut clear_body = Vec::new();
                        for (prop, fty) in old_props {
                            if new_props.iter().any(|(np, _)| np == prop) {
                                continue;
                            }
                            if value::placeholder_may_hold_gc_ref(table, *fty) {
                                clear_body.push(jsast::assign_stmt(
                                    jsast::AssignTarget::member_prop(t.clone(), prop.clone()),
                                    value::typed_placeholder_expr(table, *fty),
                                ));
                            }
                        }
                        if !clear_body.is_empty() {
                            clear_arms.push((old_v, clear_body));
                        }
                    }
                    let new_tag_expr = jsast::num(new_v as f64);
                    let set_tag = jsast::assign_stmt(
                        jsast::AssignTarget::member_prop(
                            t.clone(),
                            jsast::PropName::from_static(value::TAG),
                        ),
                        new_tag_expr.clone(),
                    );
                    if clear_arms.is_empty() {
                        stmts.push(set_tag);
                    } else {
                        let mut changed_body = Vec::with_capacity(2);
                        if clear_arms.len() == 1 {
                            let (old_v, body) = clear_arms.pop().expect("len == 1");
                            changed_body.push(jsast::if_(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::member(t.clone(), value::TAG),
                                    jsast::num(old_v as f64),
                                ),
                                body,
                            ));
                        } else {
                            let cases = clear_arms
                                .into_iter()
                                .map(|(old_v, mut body)| {
                                    body.push(Stmt::Break(None));
                                    jsast::case(jsast::num(old_v as f64), body)
                                })
                                .collect();
                            changed_body
                                .push(jsast::switch(jsast::member(t.clone(), value::TAG), cases));
                        }
                        changed_body.push(set_tag);
                        stmts.push(jsast::if_(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(t.clone(), value::TAG),
                                new_tag_expr,
                            ),
                            changed_body,
                        ));
                    }
                    for (prop, fty) in new_props {
                        let rhs = by_key
                            .remove(prop)
                            .unwrap_or_else(|| value::typed_placeholder_expr(table, *fty));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::member_prop(t.clone(), prop.clone()),
                            rhs,
                        ));
                    }
                    return Ok(stmts);
                }
            }
        }

        let t = self.bind_temp_if_needed(target, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let mut body = Vec::new();
        let (decl_ot, ot_name) = self.temp_var(jsast::member(t.clone(), value::TAG));
        let (decl_nt, nt_name) = self.temp_var(jsast::member(v.clone(), value::TAG));
        let ot = jsast::id(ot_name);
        let nt = jsast::id(nt_name);
        body.push(decl_ot);
        body.push(decl_nt);

        let mut clear_cases = Vec::new();
        for (old_v, old_props) in variant_props.iter().enumerate() {
            let mut clear_body = Vec::new();
            for (prop, fty) in old_props {
                if value::placeholder_may_hold_gc_ref(table, *fty) {
                    clear_body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member_prop(t.clone(), prop.clone()),
                        value::typed_placeholder_expr(table, *fty),
                    ));
                }
            }
            if !clear_body.is_empty() {
                clear_body.push(Stmt::Break(None));
                clear_cases.push(jsast::case(jsast::num(old_v as f64), clear_body));
            }
        }
        let set_tag = jsast::assign_stmt(
            jsast::AssignTarget::member_prop(t.clone(), jsast::PropName::from_static(value::TAG)),
            nt.clone(),
        );
        let mut tag_change_body = Vec::with_capacity(2);
        if !clear_cases.is_empty() {
            tag_change_body.push(jsast::switch(ot.clone(), clear_cases));
        }
        tag_change_body.push(set_tag);
        body.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, ot, nt.clone()),
            tag_change_body,
        ));

        let mut copy_cases = Vec::new();
        for (new_v, new_props) in variant_props.iter().enumerate() {
            if new_props.is_empty() {
                continue;
            }
            let mut copy_body = Vec::with_capacity(new_props.len() + 1);
            for (prop, _) in new_props {
                copy_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member_prop(t.clone(), prop.clone()),
                    jsast::member(v.clone(), prop.as_str()),
                ));
            }
            copy_body.push(Stmt::Break(None));
            copy_cases.push(jsast::case(jsast::num(new_v as f64), copy_body));
        }
        if !copy_cases.is_empty() {
            body.push(jsast::switch(nt, copy_cases));
        }
        stmts.push(jsast::if_(jsast::binary(BinOp::StrictNe, t, v), body));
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

/// Collects the ordered JS property keys for a committed [`crate::plan::flat_fields::FlatFieldsEntry`]
/// (standalone `[T; 2..=4]` or flattened struct).
fn flat_fields_entry_prop_keys(
    entry: &crate::plan::flat_fields::FlatFieldsEntry,
) -> Option<Vec<jsast::PropName>> {
    let raw_keys: Vec<String> = match entry {
        crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => arr.keys.clone(),
        crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
            st.all_leaf_keys().into_iter().map(|(k, _)| k).collect()
        }
    };
    if raw_keys.is_empty() || raw_keys.len() > crate::plan::flat_fields::MAX_FLAT_STRUCT_KEYS {
        return None;
    }
    raw_keys.into_iter().map(jsast::PropName::try_new).collect()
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

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind, StructCandidate, StructMeta,
        TypeDescriptor, TypeId, TypeKind,
    };

    const O: OriginId = OriginId(0);

    #[test]
    fn native_string_overwrite_omits_cap_when_capacity_unobserved() {
        let lower_store = |cap_observed: bool| -> String {
            let mut interns = Interns::new();
            let s_string = interns.intern_str("String");
            let s_vec = interns.intern_str("vec");

            let t_unit = TypeId(1);
            let t_u32 = TypeId(2);
            let t_string = TypeId(3);
            let t_mut_string = TypeId(4);

            interns.intern_type(TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            });
            let mut u32_js = JsFacts::plain(t_u32);
            u32_js.shape = JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            });
            interns.intern_type(TypeDescriptor {
                id: t_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: u32_js,
            });
            let mut str_js = JsFacts::plain(t_string);
            str_js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id: t_string,
                name: Some(s_string),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 801,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_string,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_vec),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            boundary_kind: StructBoundaryKind::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
                js: str_js,
            });
            let mut mut_js = JsFacts::plain(t_mut_string);
            mut_js.shape = JsShape::Pointer(PointerForm::Thin);
            interns.intern_type(TypeDescriptor {
                id: t_mut_string,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_string,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: mut_js,
            });

            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 802,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![t_mut_string, t_string],
                result: t_unit,
            };
            let mut b = FuncBuilder::new(item_id, sig.clone());
            let dst = b.param(t_mut_string, O);
            let val = b.param(t_string, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr: dst, v: val },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let func = b.finish();

            let js_name = JsName::new("overwrite_str".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id));
            let dummy_body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_native_string(true)
                .with_string_capacity_observed(cap_observed);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        let no_cap = lower_store(false);
        assert!(
            no_cap.contains(".s =") && !no_cap.contains(".cap"),
            "overwrite with !string_capacity_observed must only assign .s:\n{no_cap}"
        );
        let with_cap = lower_store(true);
        assert!(
            with_cap.contains(".s =") && with_cap.contains(".cap ="),
            "overwrite with string_capacity_observed must assign .s and .cap:\n{with_cap}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end compact per-variant enum overwrite + $rc preservation + Node execution test"
    )]
    fn compact_per_variant_enum_overwrite_preserves_rc_clears_gc_refs_and_executes_in_node() {
        use mires_object::jir::types::{
            EnumMeta, EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::new();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_obj = TypeId(3);
        let t_enum = TypeId(4);
        let t_mut_enum = TypeId(5);

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        let mut u32_js = JsFacts::plain(t_u32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        let mut obj_js = JsFacts::plain(t_obj);
        obj_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: t_obj,
            name: None,
            kind: TypeKind::Array {
                element: t_u32,
                length: 2,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: obj_js,
        });

        let mk_field =
            |interns: &mut Interns, name: &str, ty: TypeId, offset: u64| FieldDescriptor {
                key: FieldKey::Name(interns.intern_str(name)),
                ty,
                offset,
            };
        let v0 = VariantDescriptor {
            name: interns.intern_str("Empty"),
            fields: IndexVec::new(),
            logical_discr: 0,
        };
        let v1 = VariantDescriptor {
            name: interns.intern_str("Value"),
            fields: IndexVec::from(vec![
                mk_field(&mut interns, "key_hash", t_u32, 4),
                mk_field(&mut interns, "entry", t_obj, 8),
            ]),
            logical_discr: 1,
        };
        let v2 = VariantDescriptor {
            name: interns.intern_str("Collision"),
            fields: IndexVec::from(vec![
                mk_field(&mut interns, "key_hash", t_u32, 4),
                mk_field(&mut interns, "entries", t_obj, 8),
            ]),
            logical_discr: 2,
        };
        let v3 = VariantDescriptor {
            name: interns.intern_str("Bitmap"),
            fields: IndexVec::from(vec![
                mk_field(&mut interns, "bitmap", t_u32, 4),
                mk_field(&mut interns, "nodes", t_obj, 8),
            ]),
            logical_discr: 3,
        };
        let v4 = VariantDescriptor {
            name: interns.intern_str("Array"),
            fields: IndexVec::from(vec![
                mk_field(&mut interns, "count", t_u32, 4),
                mk_field(&mut interns, "nodes", t_obj, 8),
            ]),
            logical_discr: 4,
        };
        let mut enum_js = JsFacts::plain(t_enum);
        enum_js.is_indirect = true;
        enum_js.needs_clone = true;
        enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: t_enum,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 850,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![v0, v1, v2, v3, v4]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: enum_js,
        });
        interns
            .types
            .set_specialized_enum_repr(t_enum, SpecializedEnumRepr::IntTag { fieldless: false });

        let mut mut_js = JsFacts::plain(t_mut_enum);
        mut_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: t_mut_enum,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_enum,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mut_js,
        });

        let lower_fn_with_heap = |name: &str,
                                  hash: u64,
                                  func: mires_jir_ssa::repr::Func,
                                  heap: &crate::analysis::heap::HeapPlan|
         -> String {
            let item_id = func.item;
            let sig = func.sig.clone();
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id));
            let dummy_body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let origins = OriginTable::empty(StrId(0));
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let items = crate::lower::js::host::ItemIndex::default();
            let vtables = crate::lower::js::unsize::VtableIndex::default();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy_body),
                origins: Some(&origins),
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies")
                .into_abi_rewritten_unchanged();
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            let _ = hash;
            jsast::stmt_to_string(&lowered.decl)
        };
        let untracked_heap = crate::analysis::heap::HeapPlan::default().with_no_boxes();
        let lower_fn = |name: &str, hash: u64, func: mires_jir_ssa::repr::Func| -> String {
            lower_fn_with_heap(name, hash, func, &untracked_heap)
        };

        // 1. Dynamic overwrite: `fn set_dyn(dst: &mut MapNode, val: MapNode)`
        let dyn_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 851,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            dyn_item,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![t_mut_enum, t_enum],
                result: t_unit,
            },
        );
        let dst = b.param(t_mut_enum, O);
        let val = b.param(t_enum, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: dst, v: val },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let dyn_func = b.finish();
        let dyn_js = lower_fn("set_dyn", 851, dyn_func.clone());
        let tracked_dyn_js = lower_fn_with_heap(
            "set_dyn_tracked",
            851,
            dyn_func,
            &crate::analysis::heap::HeapPlan::default(),
        );
        assert!(
            tracked_dyn_js.contains("__rt.overwrite"),
            "box-tracked compact enum overwrite must fail closed to __rt.overwrite:\n{tracked_dyn_js}"
        );

        // 2. Literal Value overwrite: `fn set_val(dst: &mut MapNode, h: u32, e: [u32; 2])`
        let lit_val_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 852,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            lit_val_item,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![t_mut_enum, t_u32, t_obj],
                result: t_unit,
            },
        );
        let dst = b.param(t_mut_enum, O);
        let h = b.param(t_u32, O);
        let e = b.param(t_obj, O);
        let agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_enum,
                variant: 1,
                active_field: None,
                fields: vec![h, e],
            },
            t_enum,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: dst, v: agg },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let lit_val_js = lower_fn("set_val", 852, b.finish());

        // 3. Literal Empty overwrite: `fn set_empty(dst: &mut MapNode)`
        let lit_empty_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 853,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            lit_empty_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_mut_enum],
                result: t_unit,
            },
        );
        let dst = b.param(t_mut_enum, O);
        let agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_enum,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_enum,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: dst, v: agg },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let lit_empty_js = lower_fn("set_empty", 853, b.finish());

        for (label, js) in [
            ("dyn", &dyn_js),
            ("lit_val", &lit_val_js),
            ("lit_empty", &lit_empty_js),
        ] {
            assert!(
                !js.contains("__rt.overwrite"),
                "{label} compact enum overwrite must inline without __rt.overwrite:\n{js}"
            );
            assert!(
                !js.contains("delete "),
                "{label} compact enum overwrite must avoid V8 dictionary-mode delete:\n{js}"
            );
            assert!(
                !js.contains("$rc"),
                "{label} compact enum overwrite must never touch $rc:\n{js}"
            );
        }

        let script = format!(
            r#"
            const assert = require('assert');
            {dyn_js}
            {lit_val_js}
            {lit_empty_js}

            // 1. Same-variant literal overwrite keeps compact keys + $rc intact.
            const a = {{ TAG: 1, key_hash: 10, entry: [1, 2], $rc: 3 }};
            set_val(a, 20, [3, 4]);
            assert.strictEqual(a.TAG, 1);
            assert.strictEqual(a.key_hash, 20);
            assert.deepStrictEqual(a.entry, [3, 4]);
            assert.strictEqual(a.$rc, 3);
            assert.deepStrictEqual(Object.keys(a), ['TAG', 'key_hash', 'entry', '$rc']);

            // 2. Variant-changing literal overwrite clears stale GC ref (`entries`) & preserves `$rc`.
            const stale = [9, 9];
            const b = {{ TAG: 2, key_hash: 7, entries: stale, $rc: 5 }};
            set_val(b, 42, [5, 6]);
            assert.strictEqual(b.TAG, 1);
            assert.strictEqual(b.key_hash, 42);
            assert.deepStrictEqual(b.entry, [5, 6]);
            assert.strictEqual(b.entries, null);
            assert.strictEqual(b.$rc, 5);

            // 3. Variant-changing literal overwrite to fieldless Empty clears stale GC ref & preserves `$rc`.
            const c = {{ TAG: 3, bitmap: 15, nodes: [100], $rc: 9 }};
            set_empty(c);
            assert.strictEqual(c.TAG, 0);
            assert.strictEqual(c.nodes, null);
            assert.strictEqual(c.$rc, 9);

            // 4. Dynamic overwrite: cross-variant, same-variant, to-Empty, and self-overwrite.
            const d = {{ TAG: 4, count: 8, nodes: [77], $rc: 2 }};
            set_dyn(d, {{ TAG: 1, key_hash: 55, entry: [8, 9] }});
            assert.strictEqual(d.TAG, 1);
            assert.strictEqual(d.key_hash, 55);
            assert.deepStrictEqual(d.entry, [8, 9]);
            assert.strictEqual(d.nodes, null);
            assert.strictEqual(d.$rc, 2);

            // Self-overwrite must be a no-op (must NOT null out active fields or touch $rc).
            const entryRef = d.entry;
            set_dyn(d, d);
            assert.strictEqual(d.TAG, 1);
            assert.strictEqual(d.entry, entryRef);
            assert.strictEqual(d.$rc, 2);

            // Dynamic overwrite to Empty clears `entry` and keeps `$rc`.
            set_dyn(d, {{ TAG: 0 }});
            assert.strictEqual(d.TAG, 0);
            assert.strictEqual(d.entry, null);
            assert.strictEqual(d.$rc, 2);

            console.log('OK');
            "#
        );
        let out = std::process::Command::new("node")
            .args(["-e", &script])
            .output()
            .expect("run node");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
