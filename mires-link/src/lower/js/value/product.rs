//! ABI-flat physical product projection and reconstruction helpers.

use mires_jsast::jsast::{self, BinOp, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, FieldIdx, FieldKey, TypeId, TypeKind, TypeTable, VariantIdx,
};

use crate::plan::abi_flat::{
    LaneComponent, NichePayloadShape, ProductNode, RecursiveShape, TaggedShape,
};

use super::classify::{can_omit_zst_struct_fields, field_expr, field_key_name};
use super::enum_repr::{
    enum_variants, pad_uniform_int_tag_expr, tag_expr, uniform_int_tag_keys,
    uniform_int_tag_pad_expr, variant_tag, TAG,
};

/// The object keys read by a tagged physical product, tag first.
pub fn tagged_product_keys(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
) -> Option<Vec<String>> {
    let mut keys = Vec::with_capacity(shape.fields() as usize);
    keys.push(TAG.to_owned());
    for lane in &shape.lanes {
        let field = table.field(
            shape.ty,
            Some(VariantIdx(lane.variant)),
            FieldIdx(lane.field),
        )?;
        let key = field_key_name(interns, field.key)?;
        keys.extend(std::iter::repeat_n(key, lane.node.fields() as usize));
    }
    Some(keys)
}

/// Builds `tag === tag_v0 || tag === tag_v1 || ...` for a non-empty `present_variants` list.
pub fn tagged_variants_present_cond(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    tag: &Expr,
    present_variants: &[u32],
) -> Option<Expr> {
    let mut present = present_variants.iter().map(|variant| {
        Some(jsast::binary(
            BinOp::StrictEq,
            tag.clone(),
            variant_tag(table, interns, ty, *variant)?,
        ))
    });
    let mut condition = present.next()??;
    for next in present {
        condition = jsast::binary(BinOp::Or, condition, next?);
    }
    Some(condition)
}

/// A canonical tagged enum value projected to `tag, payload...` expressions.
pub fn tagged_product_lanes(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    value: Expr,
) -> Option<Vec<Expr>> {
    let repr = table.enum_repr(table.peeled(shape.ty))?;
    let total_variants = enum_variants(table, shape.ty).len();
    let tag = tag_expr(repr, value.clone());
    let mut slots: Vec<Option<Expr>> = vec![None; shape.payload_lanes as usize];

    for (lane_idx, lane) in shape.lanes.iter().enumerate() {
        let field = table.field(
            shape.ty,
            Some(VariantIdx(lane.variant)),
            FieldIdx(lane.field),
        )?;
        let mut projected = Vec::with_capacity(lane.node.fields() as usize);
        project_product_node(
            table,
            interns,
            &lane.node,
            field_expr(interns, value.clone(), field.key),
            &mut projected,
        )?;
        let start = lane.slot_offset as usize;
        let end = start + projected.len();
        if end > slots.len() {
            return None;
        }
        let shares_slot = shape.lanes.iter().enumerate().any(|(other_idx, other)| {
            if other_idx == lane_idx {
                return false;
            }
            let ostart = other.slot_offset as usize;
            let oend = ostart + other.node.fields() as usize;
            start < oend && ostart < end
        });
        let partial = lane.present_variants.len() < total_variants;
        let cond = if partial {
            Some(tagged_variants_present_cond(
                table,
                interns,
                shape.ty,
                &tag,
                &lane.present_variants,
            )?)
        } else {
            None
        };
        for (k, expr) in projected.into_iter().enumerate() {
            let slot = &mut slots[start + k];
            *slot = match slot.take() {
                None => {
                    if let Some(ref cond) = cond {
                        let simple_value_leaf = matches!(
                            &lane.node,
                            ProductNode::Leaf { components, .. }
                                if components.as_slice() == [LaneComponent::Value]
                        );
                        if shares_slot || !simple_value_leaf {
                            Some(jsast::cond(cond.clone(), expr, jsast::undefined()))
                        } else {
                            Some(expr)
                        }
                    } else {
                        Some(expr)
                    }
                }
                Some(prev) => {
                    let cond = cond.clone()?;
                    Some(jsast::cond(cond, expr, prev))
                }
            };
        }
    }

    let mut lanes = Vec::with_capacity(1 + slots.len());
    lanes.push(tag);
    for slot in slots {
        lanes.push(slot.unwrap_or_else(jsast::undefined));
    }
    Some(lanes)
}

/// A physical `tag, payload...` tuple rebuilt as the ordinary canonical enum object.
///
/// The expression is normally consumed immediately by field/discriminant reads, whose object
/// member folds erase it. A true whole-value use keeps the canonical materialization.
pub fn tagged_product_value(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    tag: Expr,
    payloads: Vec<Expr>,
) -> Option<Expr> {
    if payloads.len() != shape.payload_lanes as usize {
        return None;
    }
    let mut entries = Vec::with_capacity(shape.lanes.len() + 1);
    entries.push((TAG.to_owned(), tag));
    for lane in &shape.lanes {
        let field = table.field(
            shape.ty,
            Some(VariantIdx(lane.variant)),
            FieldIdx(lane.field),
        )?;
        let key = field_key_name(interns, field.key)?;
        let start = lane.slot_offset as usize;
        let end = start + lane.node.fields() as usize;
        let slice = payloads.get(start..end)?;
        let mut iter = slice.iter().cloned();
        let value = rebuild_product_node(table, interns, &lane.node, &mut iter)?;
        if iter.next().is_some() {
            return None;
        }
        entries.push((key, value));
    }
    Some(jsast::object(entries))
}

/// Rebuilds a canonical JS enum object from physical `(tag, payloads...)` at an escaping call
/// site (e.g. an escaping caller of `NicheProduct(Tagged)`), guarding any shared-slot inactive
/// fields to `undefined` and normalizing uniform `IntTag` shapes when `optimized`.
pub fn tagged_product_canonical_value(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    tag: Expr,
    payloads: Vec<Expr>,
    optimized: bool,
) -> Option<Expr> {
    if payloads.len() != shape.payload_lanes as usize {
        return None;
    }
    let total_variants = enum_variants(table, shape.ty).len();
    let peeled = table.peeled(shape.ty);
    let is_uniform_int_tag = optimized && uniform_int_tag_keys(table, interns, peeled).is_some();
    let has_reuse = shape.has_slot_reuse();
    let mut entries = Vec::with_capacity(shape.lanes.len() + 1);
    entries.push((TAG.to_owned(), tag.clone()));
    for lane in &shape.lanes {
        let field = table.field(
            shape.ty,
            Some(VariantIdx(lane.variant)),
            FieldIdx(lane.field),
        )?;
        let key = field_key_name(interns, field.key).and_then(jsast::PropName::try_new)?;
        let start = lane.slot_offset as usize;
        let end = start + lane.node.fields() as usize;
        let slice = payloads.get(start..end)?;
        let mut iter = slice.iter().cloned();
        let mut value = rebuild_product_node(table, interns, &lane.node, &mut iter)?;
        if iter.next().is_some() {
            return None;
        }
        if has_reuse && lane.present_variants.len() < total_variants {
            let cond = tagged_variants_present_cond(
                table,
                interns,
                shape.ty,
                &tag,
                &lane.present_variants,
            )?;
            let inactive = if is_uniform_int_tag {
                uniform_int_tag_pad_expr(table, interns, peeled, key.as_str())
            } else {
                jsast::undefined()
            };
            value = jsast::cond(cond, value, inactive);
        }
        entries.push((key.into_string(), value));
    }
    let obj = jsast::object(entries);
    Some(if optimized {
        pad_uniform_int_tag_expr(table, interns, peeled, obj)
    } else {
        obj
    })
}

/// Rebuilds the canonical JS enum object `{ TAG: tag_v, ...variant_fields }` for a statically
/// known `variant` of `shape` from its physical `payloads` (`0..shape.payload_lanes`), normalized
/// through [`pad_uniform_int_tag_expr`] when `optimized` so both [`super::IntTagShape::Uniform`]
/// and [`super::IntTagShape::CompactPerVariant`] enums receive their exact object shape.
pub fn tagged_variant_canonical_value(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    variant: u32,
    payloads: &[Expr],
    optimized: bool,
) -> Option<Expr> {
    if payloads.len() != shape.payload_lanes as usize {
        return None;
    }
    let peeled = table.peeled(shape.ty);
    let variants = enum_variants(table, shape.ty);
    let vdesc = variants.get(variant as usize)?;
    let tag = variant_tag(table, interns, shape.ty, variant)?;
    let mut entries = Vec::with_capacity(vdesc.fields.len() + 1);
    entries.push((TAG.to_owned(), tag));
    for (fi, fdesc) in vdesc.fields.iter().enumerate() {
        if matches!(fdesc.key, FieldKey::Transparent) {
            continue;
        }
        if table.is_zst(fdesc.ty) {
            continue;
        }
        let key = field_key_name(interns, fdesc.key)?;
        let lane = shape.lane_for_field(table, variant, fi as u32)?;
        let start = lane.slot_offset as usize;
        let end = start + lane.node.fields() as usize;
        let slice = payloads.get(start..end)?;
        let mut iter = slice.iter().cloned();
        let value = rebuild_product_node(table, interns, &lane.node, &mut iter)?;
        if iter.next().is_some() {
            return None;
        }
        entries.push((key, value));
    }
    let obj = jsast::object(entries);
    Some(if optimized {
        pad_uniform_int_tag_expr(table, interns, peeled, obj)
    } else {
        obj
    })
}

/// Reads semantic field `(variant, field)` of a virtual `TaggedShape` directly from its captured
/// physical payload slot expressions (`0..shape.payload_lanes`).
pub fn tagged_field_from_slots(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    variant: u32,
    field: u32,
    payload_slots: &[Expr],
) -> Option<Expr> {
    if payload_slots.len() != shape.payload_lanes as usize {
        return None;
    }
    let lane = shape.lane_for_field(table, variant, field)?;
    let start = lane.slot_offset as usize;
    let end = start + lane.node.fields() as usize;
    let slice = payload_slots.get(start..end)?;
    let mut iter = slice.iter().cloned();
    let value = rebuild_product_node(table, interns, &lane.node, &mut iter)?;
    iter.next().is_none().then_some(value)
}

/// Projects a variant construction `(variant, field_exprs)` of `shape` into `(tag_expr, writes)`
/// where `writes` lists `(slot_offset, expr)` for only the active variant's non-ZST payload slots.
pub fn tagged_construct_slot_writes(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
    variant: u32,
    field_exprs: &[Expr],
) -> Option<(Expr, Vec<(u32, Expr)>)> {
    let variants = enum_variants(table, shape.ty);
    let vdesc = variants.get(variant as usize)?;
    if field_exprs.len() < vdesc.fields.len() {
        return None;
    }
    let tag = variant_tag(table, interns, shape.ty, variant)?;
    let mut writes: Vec<(u32, Expr)> = Vec::new();
    for (fi, fdesc) in vdesc.fields.iter().enumerate() {
        if table.is_zst(fdesc.ty) || matches!(fdesc.key, FieldKey::Transparent) {
            continue;
        }
        let lane = shape.lane_for_field(table, variant, fi as u32)?;
        let mut projected = Vec::with_capacity(lane.node.fields() as usize);
        project_product_node(
            table,
            interns,
            &lane.node,
            field_exprs[fi].clone(),
            &mut projected,
        )?;
        for (k, expr) in projected.into_iter().enumerate() {
            writes.push((lane.slot_offset + k as u32, expr));
        }
    }
    Some((tag, writes))
}

/// The top-level keys read by a [`NichePayloadShape`].
pub fn niche_payload_keys(
    table: &TypeTable,
    interns: &Interns,
    payload: &NichePayloadShape,
) -> Option<Vec<String>> {
    match payload {
        NichePayloadShape::Product(root) => {
            let shape = RecursiveShape {
                ty: TypeId(0),
                root: root.clone(),
                fields: Vec::new(),
            };
            recursive_product_keys(table, interns, &shape)
        }
        NichePayloadShape::Tagged(tagged) => tagged_product_keys(table, interns, tagged),
    }
}

/// Projects a canonical `Some` payload value of a [`NichePayloadShape`] into its physical lanes.
pub fn niche_payload_lanes(
    table: &TypeTable,
    interns: &Interns,
    payload: &NichePayloadShape,
    value: Expr,
) -> Option<Vec<Expr>> {
    match payload {
        NichePayloadShape::Product(root) => {
            let mut lanes = Vec::with_capacity(root.fields() as usize);
            project_product_node(table, interns, root, value, &mut lanes)?;
            Some(lanes)
        }
        NichePayloadShape::Tagged(tagged) => tagged_product_lanes(table, interns, tagged, value),
    }
}

/// Rebuilds a virtual JS expression for a [`NichePayloadShape`] from its physical lanes.
pub fn niche_payload_value(
    table: &TypeTable,
    interns: &Interns,
    payload: &NichePayloadShape,
    mut lanes: Vec<Expr>,
) -> Option<Expr> {
    if lanes.len() != payload.fields() as usize {
        return None;
    }
    match payload {
        NichePayloadShape::Product(root) => {
            let mut iter = lanes.into_iter();
            let value = rebuild_product_node(table, interns, root, &mut iter)?;
            iter.next().is_none().then_some(value)
        }
        NichePayloadShape::Tagged(tagged) => {
            let tag = lanes.remove(0);
            tagged_product_value(table, interns, tagged, tag, lanes)
        }
    }
}

/// Rebuilds a canonical JS value for a [`NichePayloadShape`] at an escaping call site.
pub fn niche_payload_canonical_value(
    table: &TypeTable,
    interns: &Interns,
    payload: &NichePayloadShape,
    mut lanes: Vec<Expr>,
    optimized: bool,
) -> Option<Expr> {
    if lanes.len() != payload.fields() as usize {
        return None;
    }
    match payload {
        NichePayloadShape::Product(root) => {
            let mut iter = lanes.into_iter();
            let value = rebuild_product_node(table, interns, root, &mut iter)?;
            iter.next().is_none().then_some(value)
        }
        NichePayloadShape::Tagged(tagged) => {
            let tag = lanes.remove(0);
            tagged_product_canonical_value(table, interns, tagged, tag, lanes, optimized)
        }
    }
}

fn is_gc_free_js_primitive(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    matches!(
        desc.kind,
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(..)
    ) || table.is_primitive_enum(peeled)
        || matches!(
            table.enum_repr(peeled),
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            ))
        )
}

/// Per-lane flags indicating whether each physical lane of `node` may hold a JS heap object
/// (buffer, array, object, string) that should be cleared (`$rK = undefined`) from spill globals.
pub fn product_node_lane_may_hold_object(table: &TypeTable, node: &ProductNode) -> Vec<bool> {
    fn walk(table: &TypeTable, node: &ProductNode, out: &mut Vec<bool>) {
        match node {
            ProductNode::Zst { .. } => {}
            ProductNode::Leaf { ty, components } => {
                for comp in components {
                    out.push(match comp {
                        LaneComponent::Offset | LaneComponent::Length => false,
                        LaneComponent::Buffer => true,
                        LaneComponent::Value => !is_gc_free_js_primitive(table, *ty),
                    });
                }
            }
            ProductNode::Product { fields, .. } => {
                for child in fields {
                    walk(table, child, out);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(node.fields() as usize);
    walk(table, node, &mut out);
    out
}

/// Per-lane flags (tag lane 0 first, then payload slots) indicating whether each physical lane of
/// `shape` may hold a JS heap object.
pub fn tagged_lane_may_hold_object(shape: &TaggedShape) -> Vec<bool> {
    let mut out = vec![false; shape.fields() as usize];
    for lane in &shape.lanes {
        let start = 1 + lane.slot_offset as usize;
        for (k, &may_hold) in lane.may_hold_object.iter().enumerate() {
            if let Some(slot) = out.get_mut(start + k) {
                *slot |= may_hold;
            }
        }
    }
    out
}

/// Per-lane flags indicating whether each physical lane of `payload` may hold a JS heap object.
pub fn niche_payload_lane_may_hold_object(
    table: &TypeTable,
    payload: &NichePayloadShape,
) -> Vec<bool> {
    match payload {
        NichePayloadShape::Product(node) => product_node_lane_may_hold_object(table, node),
        NichePayloadShape::Tagged(tagged) => tagged_lane_may_hold_object(tagged),
    }
}

/// The top-level keys a recursive product reads, one per physical lane.
pub fn recursive_product_keys(
    table: &TypeTable,
    interns: &Interns,
    shape: &RecursiveShape,
) -> Option<Vec<String>> {
    match &shape.root {
        ProductNode::Leaf { components, .. } => {
            let mut keys = Vec::with_capacity(components.len());
            for component in components {
                keys.push(match component {
                    LaneComponent::Buffer => mires_jsast::ptr::BUF.to_owned(),
                    LaneComponent::Offset => mires_jsast::ptr::OFF.to_owned(),
                    LaneComponent::Length => mires_jsast::ptr::LEN.to_owned(),
                    LaneComponent::Value => return None,
                });
            }
            Some(keys)
        }
        ProductNode::Product { ty, fields } => {
            let mut keys = Vec::with_capacity(shape.fields() as usize);
            for (field, node) in fields.iter().enumerate() {
                let key = product_field_key(table, *ty, field as u32)?;
                let key = field_key_name(interns, key)?;
                keys.extend(std::iter::repeat_n(key, node.fields() as usize));
            }
            Some(keys)
        }
        ProductNode::Zst { .. } => None,
    }
}

/// A canonical recursive product projected to its physical leaf lanes.
pub fn recursive_product_lanes(
    table: &TypeTable,
    interns: &Interns,
    shape: &RecursiveShape,
    value: Expr,
) -> Option<Vec<Expr>> {
    let mut lanes = Vec::with_capacity(shape.fields() as usize);
    project_product_node(table, interns, &shape.root, value, &mut lanes)?;
    Some(lanes)
}

/// Physical recursive-product lanes rebuilt as their virtual canonical value.
pub fn recursive_product_value(
    table: &TypeTable,
    interns: &Interns,
    shape: &RecursiveShape,
    lanes: Vec<Expr>,
) -> Option<Expr> {
    if lanes.len() != shape.fields() as usize {
        return None;
    }
    let mut lanes = lanes.into_iter();
    let value = rebuild_product_node(table, interns, &shape.root, &mut lanes)?;
    lanes.next().is_none().then_some(value)
}

fn project_product_node(
    table: &TypeTable,
    interns: &Interns,
    node: &ProductNode,
    value: Expr,
    out: &mut Vec<Expr>,
) -> Option<()> {
    match node {
        ProductNode::Zst { .. } => {}
        ProductNode::Leaf { components, .. } => {
            for component in components {
                out.push(match component {
                    LaneComponent::Value => value.clone(),
                    LaneComponent::Buffer => mires_jsast::ptr::slot_buf(value.clone()),
                    LaneComponent::Offset => mires_jsast::ptr::slot_off(value.clone()),
                    LaneComponent::Length => mires_jsast::ptr::slot_len(value.clone()),
                });
            }
        }
        ProductNode::Product { ty, fields } => {
            for (field, child) in fields.iter().enumerate() {
                let key = product_field_key(table, *ty, field as u32)?;
                project_product_node(
                    table,
                    interns,
                    child,
                    field_expr(interns, value.clone(), key),
                    out,
                )?;
            }
        }
    }
    Some(())
}

fn rebuild_product_node(
    table: &TypeTable,
    interns: &Interns,
    node: &ProductNode,
    lanes: &mut impl Iterator<Item = Expr>,
) -> Option<Expr> {
    match node {
        ProductNode::Zst { .. } => Some(jsast::undefined()),
        ProductNode::Leaf { components, .. } => {
            match components.as_slice() {
                [LaneComponent::Value] => lanes.next(),
                [LaneComponent::Buffer, LaneComponent::Offset] => {
                    Some(mires_jsast::ptr::slot(lanes.next()?, lanes.next()?))
                }
                [LaneComponent::Buffer, LaneComponent::Offset, LaneComponent::Length] => Some(
                    mires_jsast::ptr::fat_slice(lanes.next()?, lanes.next()?, lanes.next()?),
                ),
                [LaneComponent::Buffer, LaneComponent::Length] => Some(
                    mires_jsast::ptr::fat_slice(lanes.next()?, jsast::num(0), lanes.next()?),
                ),
                _ => None,
            }
        }
        ProductNode::Product { ty, fields } => {
            let values = fields
                .iter()
                .map(|field| rebuild_product_node(table, interns, field, lanes))
                .collect::<Option<Vec<_>>>()?;
            match table.get(*ty).map(|descriptor| &descriptor.kind) {
                Some(TypeKind::Tuple(_) | TypeKind::Array { .. } | TypeKind::Closure { .. }) => {
                    Some(jsast::array(values))
                }
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }) => {
                    let omit_zst = can_omit_zst_struct_fields(table, interns, *ty);
                    let mut entries = Vec::with_capacity(values.len());
                    for (field, (node, value)) in fields.iter().zip(values).enumerate() {
                        if omit_zst && matches!(node, ProductNode::Zst { .. }) {
                            continue;
                        }
                        let key = product_field_key(table, *ty, field as u32)?;
                        let name =
                            field_key_name(interns, key).and_then(jsast::PropName::try_new)?;
                        entries.push((name.into_string(), value));
                    }
                    Some(jsast::object(entries))
                }
                _ => None,
            }
        }
    }
}

fn product_field_key(table: &TypeTable, ty: TypeId, field: u32) -> Option<FieldKey> {
    match table.get(ty).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Array { length, .. }) if u64::from(field) < *length => {
            Some(FieldKey::Index(field))
        }
        _ => table
            .field(ty, None, FieldIdx(field))
            .map(|field| field.key),
    }
}
