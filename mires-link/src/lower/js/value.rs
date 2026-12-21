//! Derive JavaScript values from the active type table. Specialization can
//! change a type's representation without changing its Rust identity.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, EnumTagLayout, FieldDescriptor, FieldKey, IntRepr, IntWidth,
    NominalAbi, PinnedBoundary, RepresentationCandidate, TypeDescriptor, TypeId, TypeKind,
    TypeTable, VariantDescriptor,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::type_escape::InternsKey;
use crate::item::{JsName, LinkItem};
use crate::plan::abi_flat::{
    LaneComponent, NichePayloadShape, ProductNode, RecursiveShape, TaggedShape,
};

/// The key an enum object carries its variant name under (`value.rs:211`).
pub const TAG: &str = "TAG";

/// The number of enum variants past which a copy stops being rebuilt inline variant by variant
/// in speed mode and instead calls a deduplicated per-type clone helper function (`value.rs:592`).
const MAX_CLONED_VARIANTS: usize = 8;

/// Minimum number of deep-cloning enum variants to outline a per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_ENUM_VARIANTS: usize = 3;

/// Minimum number of deep-cloning struct fields to outline a per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_STRUCT_DEEP_FIELDS: usize = 4;

/// Minimum number of live struct fields (with at least one deep-cloning field) to outline a
/// per-type clone helper in `Size` mode.
const MIN_SIZE_CLONED_STRUCT_LIVE_FIELDS: usize = 6;

/// Prefix of synthesized per-type deep-clone helpers for large enums and (in `ReleaseSize`)
/// medium deep-cloning enums and large deep-cloning structs.
pub const LARGE_ENUM_CLONE_PREFIX: &str = "$__mires_clone_";

/// Lowered JavaScript expressions for the three `core::cmp::Ordering` variants.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderingExprs {
    pub less: Expr,
    pub equal: Expr,
    pub greater: Expr,
}

impl OrderingExprs {
    /// Resolves `Ordering::{Less, Equal, Greater}` expressions for `ordering_ty`.
    pub fn from_type(table: &TypeTable, interns: &Interns, ordering_ty: TypeId) -> Option<Self> {
        let variants = enum_variants(table, ordering_ty);
        let variant = |wanted: &str| -> Option<Expr> {
            let index = variants
                .iter()
                .position(|variant| variant_name(interns, variant) == wanted)?;
            enum_value(table, interns, ordering_ty, index as u32, Vec::new())
        };
        Some(Self {
            less: variant("Less")?,
            equal: variant("Equal")?,
            greater: variant("Greater")?,
        })
    }

    /// Numeric `-1 | 0 | 1` three-way ordering outcomes.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "numeric three-way ordering constructor retained for lowering tests and extensions"
        )
    )]
    pub fn signs() -> Self {
        Self {
            less: jsast::num(-1.0),
            equal: jsast::num(0.0),
            greater: jsast::num(1.0),
        }
    }
}

/// Outlining policy for structural deep clones in [`clone_expr_with_policy`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ClonePolicy {
    /// `ReleaseSpeed` / default: only outline enums with more than [`MAX_CLONED_VARIANTS`]
    /// variants so hot inline clones pay zero extra call overhead.
    #[default]
    Speed,
    /// `ReleaseSize`: also outline medium deep-cloning enums (`>= 3` deep-cloning variants) and
    /// large/nested deep-cloning structs so repeated copy sites share one per-type helper.
    Size,
}

/// Strips redundant `>>> 0` and `| 0` wrappers from an integer `Number` expression that is about
/// to be consumed by a JavaScript 32-bit bitwise operator (`&`, `|`, `^`, `~`, `<<`, `>>`, `>>>`,
/// `Math.imul`). Under ECMAScript `ToInt32` / `ToUint32`, `ToInt32(x >>> 0) === ToInt32(x)` and
/// `ToInt32(x | 0) === ToInt32(x)` for every JavaScript number `x`.
pub fn strip_32bit_wrap(expr: Expr) -> Expr {
    let mut cur = expr;
    loop {
        cur = match cur {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, lhs, rhs)
                if super::ast_util::is_zero_num(&rhs) =>
            {
                *lhs
            }
            other => return other,
        };
    }
}

fn const_nonneg_i31(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 2147483647.0 => {
            Some(*n as u32)
        }
        _ => None,
    }
}

/// Simplifies `value >>> 0` when `value` is already provably an unsigned 32-bit integer `[0, 2^32 - 1]`.
pub fn simplify_u32_wrap(value: Expr) -> Expr {
    match &value {
        // `a >>> b` always returns an unsigned 32-bit integer in ECMAScript.
        Expr::Binary(BinOp::UShr, _, _) => value,
        // `a & c` with `0 <= c <= 0x7fffffff` has bit 31 cleared, so signed == unsigned.
        Expr::Binary(BinOp::BitAnd, l, r)
            if const_nonneg_i31(l).is_some() || const_nonneg_i31(r).is_some() =>
        {
            value
        }
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 4294967295.0 => {
            if *n == 0.0 {
                jsast::num(0.0)
            } else {
                value
            }
        }
        _ => jsast::u32_wrap(strip_32bit_wrap(value)),
    }
}

/// Simplifies `value | 0` when `value` is already provably a signed 32-bit integer `[-2^31, 2^31 - 1]`.
pub fn simplify_i32_wrap(value: Expr) -> Expr {
    match &value {
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            _,
            _,
        )
        | Expr::Unary(UnOp::BitNot, _) => value,
        // `a >>> k` with `(k & 31) >= 1` is always an integer in `[0, 0x7fff_ffff]`, so signed
        // `Int32` and unsigned `Uint32` are identical without a redundant `| 0`.
        Expr::Binary(BinOp::UShr, _, r) if const_nonneg_i31(r).is_some_and(|k| (k & 31) >= 1) => {
            value
        }
        Expr::Call(callee, _)
            if matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                        && matches!(prop.as_str(), "imul" | "clz32")
            ) =>
        {
            value
        }
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= -2147483648.0 && *n <= 2147483647.0 =>
        {
            if *n == 0.0 {
                jsast::num(0.0)
            } else {
                value
            }
        }
        _ => jsast::i32_wrap(strip_32bit_wrap(value)),
    }
}

/// Truncates `value` to an integer of the given width and signedness (`value.rs:902-916`).
pub fn mask(repr: IntRepr, signed: bool, bits: u32, value: Expr) -> Expr {
    match repr {
        IntRepr::BigInt => jsast::bigint_mask(signed, bits, value),
        IntRepr::Number => match (signed, bits) {
            (_, 33..) => value,
            (true, 32) => simplify_i32_wrap(value),
            (true, _) => jsast::sign_extend(bits, strip_32bit_wrap(value)),
            (false, 32) => simplify_u32_wrap(value),
            (false, _) => jsast::zero_extend(bits, strip_32bit_wrap(value)),
        },
    }
}

/// Truncates a value of type `ty` if `ty` is an integer, and leaves it alone otherwise.
pub fn mask_ty(table: &TypeTable, ty: TypeId, value: Expr) -> Expr {
    match table.int_info(ty) {
        Some((signed, bits)) => mask(table.int_repr(ty), signed, bits, value),
        None => value,
    }
}

/// Reinterprets the low `bits` bits of a raw bit pattern as an integer of that signedness
/// (`value.rs:923-929`).
pub fn resign(signed: bool, bits: u32, raw: u128) -> i128 {
    let masked = if bits == 0 {
        0
    } else if bits < 128 {
        raw & ((1u128 << bits) - 1)
    } else {
        raw
    };
    if signed && bits < 128 && bits > 0 && (masked >> (bits - 1)) & 1 == 1 {
        (masked as i128).wrapping_sub(1i128 << bits)
    } else {
        masked as i128
    }
}

/// A `BigInt` literal for a raw bit pattern of the given width and signedness.
pub fn wide_int_literal(signed: bool, bits: u32, raw: u128) -> Expr {
    if signed {
        jsast::bigint(resign(true, bits, raw))
    } else {
        jsast::bigint(raw)
    }
}

/// A literal for a raw integer bit pattern of type `ty` (`value.rs:948-955`); `None` when `ty`
/// is not an integer.
pub fn int_literal(table: &TypeTable, ty: TypeId, raw: u128) -> Option<Expr> {
    let (signed, bits) = table.int_info(ty)?;
    Some(match table.int_repr(ty) {
        IntRepr::BigInt => wide_int_literal(signed, bits, raw),
        IntRepr::Number => jsast::num(resign(signed, bits, raw) as f64),
    })
}

/// A literal for an already signed integer at width `bits`, in the representation `repr`.
pub fn signed_literal(repr: IntRepr, value: i128) -> Expr {
    match repr {
        IntRepr::BigInt => jsast::bigint(value),
        IntRepr::Number => jsast::num(value as f64),
    }
}

/// The name of one variant.
pub fn variant_name<'a>(interns: &'a Interns, variant: &VariantDescriptor) -> &'a str {
    interns.str(variant.name).unwrap_or("")
}

/// The JavaScript string standing for one variant of a tagged enum.
pub fn tag_literal(interns: &Interns, variant: &VariantDescriptor) -> Expr {
    jsast::string(variant_name(interns, variant))
}

/// The variants of the enum `ty` peels to (`TypeTable::variants` after peeling).
pub fn enum_variants(table: &TypeTable, ty: TypeId) -> &[VariantDescriptor] {
    table.variants(table.peeled(ty))
}

/// The discriminant of one variant, as the literal the value model spells it with
/// (`value.rs:340-352`). The representation follows the enum's own repr for a `Number` enum and
/// `discr_ty` (when provided) / `discr_repr` otherwise.
pub fn discriminant_literal_for(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
    discr_ty: Option<TypeId>,
    discr_repr: IntRepr,
) -> Expr {
    let peeled = table.peeled(ty);
    let Some(logical_discr) = table.logical_discriminant(peeled, variant) else {
        return jsast::num(0);
    };
    match table.enum_repr(peeled) {
        Some(EnumRepr::Number { width, signed }) => match width.int_repr() {
            IntRepr::BigInt => {
                wide_int_literal(signed, width.bits(), width.truncate(logical_discr as u128))
            }
            IntRepr::Number => {
                jsast::num(resign(signed, width.bits(), logical_discr as u128) as f64)
            }
        },
        _ => {
            if discr_repr == IntRepr::BigInt {
                if let Some((signed, bits)) = discr_ty.and_then(|dty| table.int_info(dty)) {
                    let mask = if bits >= 128 {
                        u128::MAX
                    } else {
                        (1u128 << bits) - 1
                    };
                    return wide_int_literal(signed, bits, (logical_discr as u128) & mask);
                }
            }
            signed_literal(discr_repr, logical_discr)
        }
    }
}

pub fn discriminant_literal(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
    discr_repr: IntRepr,
) -> Expr {
    discriminant_literal_for(table, ty, variant, None, discr_repr)
}

/// The private module-scope sentinel expression (`$sn`) for [`EnumRepr::SentinelNiche`].
pub fn sentinel_none_expr(table: &TypeTable) -> Option<Expr> {
    table.sentinel_none().map(jsast::id)
}

/// The private module-scope constructor expression (`$er`) for [`EnumRepr::ErrBox`].
pub fn err_box_ctor_expr(table: &TypeTable) -> Option<Expr> {
    table.err_box_ctor().map(jsast::id)
}

/// The JavaScript expression standing for the `none_variant` of a niche enum (`null` for
/// [`EnumRepr::NullNiche`], `$sn` for [`EnumRepr::SentinelNiche`]).
pub fn niche_none_expr(table: &TypeTable, repr: EnumRepr) -> Option<Expr> {
    match repr {
        EnumRepr::NullNiche { .. } => Some(jsast::null()),
        EnumRepr::SentinelNiche { .. } => sentinel_none_expr(table),
        _ => None,
    }
}

/// The tag of one variant: the value that distinguishes it from the enum's others
/// (`value.rs:386-405`). `None` when `ty` is not an enum.
pub fn variant_tag(table: &TypeTable, interns: &Interns, ty: TypeId, variant: u32) -> Option<Expr> {
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    Some(match repr {
        EnumRepr::State | EnumRepr::IntTag { .. } => jsast::num(variant as f64),
        EnumRepr::Number { .. } => discriminant_literal(table, peeled, variant, IntRepr::Number),
        EnumRepr::Tag { .. } => tag_literal(interns, table.variants(peeled).get(variant as usize)?),
        EnumRepr::NullNiche { none_variant, .. } | EnumRepr::SentinelNiche { none_variant, .. } => {
            if variant == none_variant {
                niche_none_expr(table, repr)?
            } else {
                return None;
            }
        }
        EnumRepr::ErrBox { .. } => return None,
    })
}

/// How an enum value's tag is reached: the value itself where it *is* the tag, its `TAG`
/// otherwise (`value.rs:406-411`).
pub fn tag_expr(repr: EnumRepr, value: Expr) -> Expr {
    match repr {
        EnumRepr::Number { .. }
        | EnumRepr::Tag { fieldless: true }
        | EnumRepr::IntTag { fieldless: true }
        | EnumRepr::NullNiche { .. }
        | EnumRepr::SentinelNiche { .. }
        | EnumRepr::ErrBox { .. } => value,
        EnumRepr::Tag { fieldless: false }
        | EnumRepr::IntTag { fieldless: false }
        | EnumRepr::State => jsast::member(value, TAG),
    }
}

/// The object keys read by a tagged physical product, tag first.
pub fn tagged_product_keys(
    table: &TypeTable,
    interns: &Interns,
    shape: &TaggedShape,
) -> Option<Vec<String>> {
    let mut keys = Vec::with_capacity(shape.fields() as usize);
    keys.push(TAG.to_owned());
    for lane in &shape.lanes {
        let field = table.field(shape.ty, Some(lane.variant), lane.field)?;
        let key = field_key_name(interns, field.key)?;
        keys.extend(std::iter::repeat_n(key, lane.node.fields() as usize));
    }
    Some(keys)
}

fn variants_present_cond(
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
        let field = table.field(shape.ty, Some(lane.variant), lane.field)?;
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
            Some(variants_present_cond(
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
        let field = table.field(shape.ty, Some(lane.variant), lane.field)?;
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
    let has_reuse = shape.has_slot_reuse();
    let mut entries = Vec::with_capacity(shape.lanes.len() + 1);
    entries.push((TAG.to_owned(), tag.clone()));
    for lane in &shape.lanes {
        let field = table.field(shape.ty, Some(lane.variant), lane.field)?;
        let key = field_key_name(interns, field.key)?;
        if key == "__proto__" {
            return None;
        }
        let start = lane.slot_offset as usize;
        let end = start + lane.node.fields() as usize;
        let slice = payloads.get(start..end)?;
        let mut iter = slice.iter().cloned();
        let mut value = rebuild_product_node(table, interns, &lane.node, &mut iter)?;
        if iter.next().is_some() {
            return None;
        }
        if has_reuse && lane.present_variants.len() < total_variants {
            let cond =
                variants_present_cond(table, interns, shape.ty, &tag, &lane.present_variants)?;
            value = jsast::cond(cond, value, jsast::undefined());
        }
        entries.push((key, value));
    }
    let obj = jsast::object(entries);
    Some(if optimized {
        pad_uniform_int_tag_expr(table, interns, table.peeled(shape.ty), obj)
    } else {
        obj
    })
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
                        let name = field_key_name(interns, key)?;
                        if name == "__proto__" {
                            return None;
                        }
                        entries.push((name, value));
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
        _ => table.field(ty, None, field).map(|field| field.key),
    }
}

pub(in crate::lower::js) fn field_key_name(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(name) => Some(interns.str(name)?.to_owned()),
        FieldKey::Index(index) => Some(index.to_string()),
        FieldKey::Transparent => None,
    }
}

/// The **number** an enum value's discriminant is (`value.rs:422-460`): a chain
/// `t === "A" ? 0 : t === "B" ? 1 : 2` for a tagged enum. `None` when `ty` is not an enum.
pub fn discriminant_number_for(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    discr_ty: Option<TypeId>,
    discr_repr: IntRepr,
) -> Option<Expr> {
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    if matches!(repr, EnumRepr::Number { .. }) {
        return Some(value);
    }
    if repr == EnumRepr::State {
        return Some(tag_expr(repr, value));
    }
    if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
        let none_expr = niche_none_expr(table, repr)?;
        return Some(jsast::cond(
            jsast::binary(BinOp::StrictEq, value, none_expr),
            discriminant_literal_for(table, peeled, none_variant, discr_ty, discr_repr),
            discriminant_literal_for(table, peeled, some_variant, discr_ty, discr_repr),
        ));
    }
    if let Some((ok_variant, _, err_variant, _)) = repr.err_box_variants() {
        let ctor = err_box_ctor_expr(table)?;
        return Some(jsast::cond(
            jsast::binary(BinOp::Instanceof, value, ctor),
            discriminant_literal_for(table, peeled, err_variant, discr_ty, discr_repr),
            discriminant_literal_for(table, peeled, ok_variant, discr_ty, discr_repr),
        ));
    }
    let variants = table.variants(peeled);
    let tag = tag_expr(repr, value);
    if matches!(repr, EnumRepr::IntTag { .. })
        && discr_repr == IntRepr::Number
        && variants
            .iter()
            .enumerate()
            .all(|(i, v)| v.logical_discr == i as i128)
    {
        return Some(tag);
    }
    let last = variants.len().checked_sub(1)?;
    let mut number = discriminant_literal_for(table, peeled, last as u32, discr_ty, discr_repr);
    for index in (0..last).rev() {
        let vt = variant_tag(table, interns, peeled, index as u32)?;
        number = jsast::cond(
            jsast::binary(BinOp::StrictEq, tag.clone(), vt),
            discriminant_literal_for(table, peeled, index as u32, discr_ty, discr_repr),
            number,
        );
    }
    Some(number)
}

/// The JavaScript value of one variant of an enum, built out of that variant's already lowered
/// fields (`value.rs:358-378`). `None` when `ty` is not an enum.
pub fn enum_value(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
    mut fields: Vec<(String, Expr)>,
) -> Option<Expr> {
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    Some(match repr {
        EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. } => {
            let (none_variant, some_variant, some_field) = repr.niche_variants()?;
            if variant == none_variant {
                niche_none_expr(table, repr)?
            } else if variant == some_variant {
                let target_field = table
                    .variants(peeled)
                    .get(some_variant as usize)
                    .and_then(|v| v.fields.get(some_field as usize));
                if let Some(field_desc) = target_field {
                    if let Some(target_key) = field_key_name(interns, field_desc.key) {
                        if let Some(pos) = fields.iter().position(|(k, _)| k == &target_key) {
                            return Some(fields.swap_remove(pos).1);
                        }
                    }
                    if let FieldKey::Index(idx) = field_desc.key {
                        let alt = format!("_{idx}");
                        if let Some(pos) = fields.iter().position(|(k, _)| k == &alt) {
                            return Some(fields.swap_remove(pos).1);
                        }
                    }
                }
                if fields.len() == 1 {
                    fields.pop().map(|(_, v)| v)?
                } else {
                    fields
                        .into_iter()
                        .nth(some_field as usize)
                        .map(|(_, v)| v)?
                }
            } else {
                return None;
            }
        }
        EnumRepr::ErrBox {
            ok_variant,
            ok_field,
            err_variant,
            err_field,
        } => {
            let target_field_idx = if variant == ok_variant {
                ok_field
            } else if variant == err_variant {
                err_field
            } else {
                return None;
            };
            let target_field = table
                .variants(peeled)
                .get(variant as usize)
                .and_then(|v| v.fields.get(target_field_idx as usize));
            let payload = if let Some(field_desc) = target_field {
                if let Some(target_key) = field_key_name(interns, field_desc.key) {
                    fields
                        .iter()
                        .position(|(k, _)| k == &target_key)
                        .map(|pos| fields.swap_remove(pos).1)
                } else {
                    None
                }
                .or_else(|| {
                    if let FieldKey::Index(idx) = field_desc.key {
                        let alt = format!("_{idx}");
                        fields
                            .iter()
                            .position(|(k, _)| k == &alt)
                            .map(|pos| fields.swap_remove(pos).1)
                    } else {
                        None
                    }
                })
            } else {
                None
            }
            .or_else(|| {
                if fields.len() == 1 {
                    fields.pop().map(|(_, v)| v)
                } else {
                    fields
                        .into_iter()
                        .nth(target_field_idx as usize)
                        .map(|(_, v)| v)
                }
            })?;
            if variant == ok_variant {
                payload
            } else {
                let ctor = err_box_ctor_expr(table)?;
                jsast::new(ctor, vec![payload])
            }
        }
        EnumRepr::Number { .. }
        | EnumRepr::Tag { fieldless: true }
        | EnumRepr::IntTag { fieldless: true } => variant_tag(table, interns, peeled, variant)?,
        EnumRepr::Tag { fieldless: false }
        | EnumRepr::IntTag { fieldless: false }
        | EnumRepr::State => {
            let mut entries = Vec::with_capacity(fields.len() + 1);
            entries.push((
                TAG.to_string(),
                variant_tag(table, interns, peeled, variant)?,
            ));
            entries.extend(fields);
            jsast::object(entries)
        }
    })
}

/// The JavaScript key of a field descriptor's `FieldKey::Name`.
pub fn key_name(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => Some(interns.str(id).unwrap_or("").to_owned()),
        _ => None,
    }
}

/// Whether ZST fields (`table.is_zst(field.ty)`) may be omitted from JS object literals, fresh
/// containers, and structural clones of struct `ty`.
///
/// Reading a missing property on a JS object evaluates to `undefined` (identical to an explicit
/// `k: undefined` property), and `emit.rs`/`place.rs` already evaluate ZST field reads to
/// `undefined` and ZST field writes to no-ops. Restricted to internal Rust structs
/// (`PinnedBoundary::None`, `BoundaryKind::None`, `NominalAbi::Rust`,
/// `RepresentationCandidate::None`, and no `export_schemas` entry) so host/FFI/export contracts
/// are preserved.
pub fn can_omit_zst_struct_fields(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Struct { .. },
        meta,
        ..
    } = &desc.kind
    else {
        return false;
    };
    meta.boundary == PinnedBoundary::None
        && meta.boundary_kind == BoundaryKind::None
        && meta.abi == NominalAbi::Rust
        && meta.candidate == RepresentationCandidate::None
        && !interns.export_schemas.contains_key(&peeled)
        && !interns.export_schemas.contains_key(&ty)
}

/// Strips pure/droppable ZST field entries (such as `_marker: undefined` and `alloc: undefined`)
/// from an internal struct object literal (recursing into nested struct object literals).
pub fn strip_zst_struct_fields(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: Expr,
) -> Expr {
    strip_zst_struct_fields_at(table, interns, ty, expr, 0)
}

fn strip_zst_struct_fields_at(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: Expr,
    depth: u8,
) -> Expr {
    if depth >= 8 {
        return expr;
    }
    let Expr::Object(entries) = expr else {
        return expr;
    };
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return Expr::Object(entries);
    };
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return Expr::Object(entries);
    };
    let omit_here = can_omit_zst_struct_fields(table, interns, peeled);
    let mut out = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        if let Some(f) = fields
            .iter()
            .find(|f| field_key_name(interns, f.key).as_deref() == Some(k.as_str()))
        {
            if omit_here && table.is_zst(f.ty) && jsast::is_droppable(&v) {
                continue;
            }
            let v = if matches!(v, Expr::Object(_)) {
                strip_zst_struct_fields_at(table, interns, f.ty, v, depth + 1)
            } else {
                v
            };
            out.push((k, v));
        } else {
            out.push((k, v));
        }
    }
    Expr::Object(out)
}

/// Maximum number of distinct non-ZST payload keys for a uniform monomorphic
/// `EnumRepr::IntTag { fieldless: false }` hidden class (`TAG` + up to 12 payload keys).
pub const UNIFORM_INT_TAG_MAX_KEYS: usize = 12;

/// Canonical non-ZST payload keys (in first-seen variant/field order, excluding `TAG`) for an
/// internal `EnumRepr::IntTag { fieldless: false }` enum (`variants.len() >= 2`,
/// `meta.tag_key.is_none()`, `1..=12` distinct plain named non-ZST keys, none `"__proto__"` or
/// `"TAG"`).
///
/// Shared across literal construction (`emit.rs`, `constant.rs`), fresh container allocation
/// (`fresh_container_for`), cloning (`clone_expr_with`), and in-place overwrites
/// (`ptr.rs::try_inline_overwrite`) so every instance of the enum shares one monomorphic V8
/// Hidden Class `{ TAG, k0, k1, ... }`.
pub fn uniform_int_tag_keys(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
) -> Option<Vec<String>> {
    let desc = table.get(peeled_ty)?;
    if !matches!(
        table.enum_repr(peeled_ty),
        Some(EnumRepr::IntTag { fieldless: false })
    ) || desc.tag_key().is_some()
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() < 2 {
        return None;
    }
    let mut union_keys: Vec<String> = Vec::new();
    for variant in variants {
        for field in &variant.fields {
            if matches!(field.key, FieldKey::Transparent) {
                continue;
            }
            if table.is_zst(field.ty) {
                if matches!(
                    key_name(interns, field.key).as_deref(),
                    Some("__proto__" | TAG)
                ) {
                    return None;
                }
                continue;
            }
            let key = key_name(interns, field.key)?;
            if key == "__proto__" || key == TAG {
                return None;
            }
            if !union_keys.contains(&key) {
                union_keys.push(key);
                if union_keys.len() > UNIFORM_INT_TAG_MAX_KEYS {
                    return None;
                }
            }
        }
    }
    if union_keys.is_empty() {
        return None;
    }
    Some(union_keys)
}

/// Whether every non-ZST field mapped to `key` across all variants of `peeled_ty` has peeled type
/// `TypeKind::Float(_)` (and at least one such field exists), meaning the JS property only ever
/// holds IEEE-754 numbers.
pub fn is_pure_float_enum_key(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    key: &str,
) -> bool {
    let Some(desc) = table.get(peeled_ty) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    let mut found = false;
    for variant in variants {
        for field in &variant.fields {
            if table.is_zst(field.ty) || matches!(field.key, FieldKey::Transparent) {
                continue;
            }
            if key_name(interns, field.key).as_deref() != Some(key) {
                continue;
            }
            let peeled_field = table.peeled(field.ty);
            if !matches!(
                table.get(peeled_field).map(|d| &d.kind),
                Some(TypeKind::Float(_))
            ) {
                return false;
            }
            found = true;
        }
    }
    found
}

/// Padding literal for an absent payload key on a uniform `EnumRepr::IntTag { fieldless: false }`
/// object: `-0` (`Expr::Num(-0.0)`) for float-only keys so V8 initializes the property directly as
/// an unboxed `Double` field with zero Smi/HeapObject representation transitions, and `undefined`
/// for all other keys.
pub fn uniform_int_tag_pad_expr(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    key: &str,
) -> Expr {
    if is_pure_float_enum_key(table, interns, peeled_ty, key) {
        Expr::Num(-0.0)
    } else {
        jsast::undefined()
    }
}

fn is_zst_enum_field_key(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    key: &str,
) -> bool {
    let Some(desc) = table.get(peeled_ty) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    variants.iter().any(|variant| {
        variant.fields.iter().any(|field| {
            table.is_zst(field.ty) && key_name(interns, field.key).as_deref() == Some(key)
        })
    })
}

fn is_const_literal_for_reorder(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Undefined
            | Expr::Null
            | Expr::Bool(_)
            | Expr::Num(_)
            | Expr::Str(_)
            | Expr::BigInt(_)
    )
}

/// Normalizes an internal `EnumRepr::IntTag { fieldless: false }` object literal
/// `{ TAG: n, ... }` to the canonical monomorphic key order `[TAG, ...uniform_int_tag_keys]`
/// (padding absent payload keys with `undefined` and dropping pure ZST-only field keys) without
/// ever reordering side-effectful or aliased-read expressions.
pub fn pad_uniform_int_tag_expr(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    expr: Expr,
) -> Expr {
    let Expr::Object(entries) = expr else {
        return expr;
    };
    let Some((tag_key, tag_val)) = entries.first() else {
        return Expr::Object(entries);
    };
    if tag_key != TAG || !matches!(tag_val, Expr::Num(_)) {
        return Expr::Object(entries);
    }
    let Some(union_keys) = uniform_int_tag_keys(table, interns, peeled_ty) else {
        return Expr::Object(entries);
    };
    if entries.len() == 1 + union_keys.len()
        && entries[1..]
            .iter()
            .zip(&union_keys)
            .all(|((k, _), uk)| k == uk)
    {
        return Expr::Object(entries);
    }

    let mut valid = true;
    let mut last_non_lit_pos: Option<usize> = None;
    let mut order_preserved = true;
    let mut all_pure = true;
    let mut seen = HashSet::with_capacity(entries.len());
    for (k, v) in &entries[1..] {
        if !seen.insert(k.as_str()) {
            valid = false;
            break;
        }
        let Some(pos) = union_keys.iter().position(|uk| uk == k) else {
            if jsast::is_droppable(v) && is_zst_enum_field_key(table, interns, peeled_ty, k) {
                continue;
            }
            valid = false;
            break;
        };
        if !jsast::is_droppable(v) {
            all_pure = false;
        }
        if !is_const_literal_for_reorder(v) {
            if let Some(prev) = last_non_lit_pos {
                if pos <= prev {
                    order_preserved = false;
                }
            }
            last_non_lit_pos = Some(pos);
        }
    }
    if !(valid && (order_preserved || all_pure)) {
        return Expr::Object(entries);
    }
    let mut iter = entries.into_iter();
    let tag_entry = iter.next().expect("checked non-empty");
    let mut by_key: BTreeMap<String, Expr> = iter.collect();
    let mut padded = Vec::with_capacity(1 + union_keys.len());
    padded.push(tag_entry);
    for uk in union_keys {
        let val = by_key
            .remove(&uk)
            .unwrap_or_else(|| uniform_int_tag_pad_expr(table, interns, peeled_ty, &uk));
        padded.push((uk, val));
    }
    Expr::Object(padded)
}

/// `base.name`, `base[i]`, or `base` itself for the field of a transparent wrapper
/// (`value.rs:851-857`).
pub fn field_expr(interns: &Interns, base: Expr, key: FieldKey) -> Expr {
    match key {
        FieldKey::Name(id) => jsast::member(base, interns.str(id).unwrap_or("")),
        FieldKey::Index(i) => {
            if let Expr::Array(ref items) = base {
                let idx = i as usize;
                if idx < items.len()
                    && !items[idx].is_spread()
                    && items.iter().enumerate().all(|(j, item)| {
                        j == idx || item.as_value().is_some_and(jsast::is_droppable)
                    })
                {
                    if let Expr::Array(mut items) = base {
                        return items.swap_remove(idx).into_expr();
                    }
                }
            }
            jsast::index(base, jsast::num(i as f64))
        }
        FieldKey::Transparent => base,
    }
}

/// `Object.defineProperty(base, "__proto__", { value, writable: true, enumerable: true, configurable: true })`.
///
/// Defining `"__proto__"` as an own data property avoids triggering `Object.prototype`'s
/// prototype setter when writing into a fresh `{}` container or switching enum variants.
pub fn define_proto_prop(base: Expr, value: Expr) -> Expr {
    jsast::method_call(
        jsast::id("Object"),
        "defineProperty",
        vec![
            base,
            jsast::string("__proto__"),
            jsast::object_of(vec![
                ("value", value),
                ("writable", Expr::Bool(true)),
                ("enumerable", Expr::Bool(true)),
                ("configurable", Expr::Bool(true)),
            ]),
        ],
    )
}

/// `Object.assign({}, value)`, a one level copy for a shape this module cannot take apart.
fn shallow_clone(value: Expr) -> Expr {
    jsast::call(
        jsast::member(jsast::id("Object"), "assign"),
        vec![jsast::object(vec![]), value],
    )
}

/// A copy of an aggregate value that shares nothing with the original (`value.rs:603-689`).
pub fn clone_expr(table: &TypeTable, interns: &Interns, ty: TypeId, value: Expr) -> Expr {
    clone_expr_with(
        table,
        interns,
        ty,
        value,
        crate::lower::NestedClone::default(),
    )
}

/// Bundled whole-program flat-layout plans threaded through clone, container, uninit, and zero
/// synthesizers in `value.rs`.
#[derive(Clone, Copy, Default)]
pub(super) struct FlatPlans<'a> {
    pub(super) pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    pub(super) flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    pub(super) split_i64_fields: Option<&'a BTreeSet<(TypeId, u32)>>,
    pub(super) soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    pub(super) native_map_iters: Option<&'a BTreeSet<TypeId>>,
}

impl<'a> FlatPlans<'a> {
    #[inline]
    fn is_split_i64_field(self, peeled_struct_ty: TypeId, field_idx: u32) -> bool {
        self.split_i64_fields
            .is_some_and(|set| set.contains(&(peeled_struct_ty, field_idx)))
    }

    #[inline]
    fn soa_array_layout(
        self,
        table: &TypeTable,
        ty: TypeId,
    ) -> Option<(&'a crate::plan::soa_vec::SoaLayout, u64)> {
        let soa = self.soa.filter(|s| !s.is_empty())?;
        match kind(table, table.peeled(ty)) {
            Some(TypeKind::Array { element, length }) if *length > 0 => {
                Some((soa.get(table, *element)?, *length))
            }
            _ => None,
        }
    }
}

fn soa_zero_cols_expr(layout: &crate::plan::soa_vec::SoaLayout, len: u64) -> Expr {
    let entries = layout
        .fields
        .iter()
        .map(|f| {
            let col = if len <= 8 {
                jsast::array((0..len).map(|_| jsast::num(0.0)).collect())
            } else if len <= 32 {
                jsast::method_call(
                    jsast::new(jsast::id("Array"), vec![jsast::num(len as f64)]),
                    "fill",
                    vec![jsast::num(0.0)],
                )
            } else {
                jsast::new(jsast::id(f.scalar.ta_ctor()), vec![jsast::num(len as f64)])
            };
            (f.col_name.clone(), col)
        })
        .collect();
    jsast::object(entries)
}

fn soa_clone_cols_expr(layout: &crate::plan::soa_vec::SoaLayout, value: Expr) -> Expr {
    let build = |base: Expr| {
        let entries = layout
            .fields
            .iter()
            .map(|f| {
                (
                    f.col_name.clone(),
                    jsast::method_call(
                        jsast::member(base.clone(), f.col_name.clone()),
                        "slice",
                        vec![],
                    ),
                )
            })
            .collect();
        jsast::object(entries)
    };
    if matches!(value, Expr::Ident(_)) {
        build(value)
    } else {
        jsast::call(
            jsast::arrow(vec![CLONE_PARAM.to_owned()], build(jsast::id(CLONE_PARAM))),
            vec![value],
        )
    }
}

/// Returns `true` when `expr` already evaluates to a freshly allocated (or immutable niche/unit)
/// JavaScript value of `ty` whose nested fields require no further deep cloning, so emitting a
/// second structural clone wrapper around `expr` is a no-op.
fn is_fresh_shallow_value(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: &Expr,
    plans: FlatPlans<'_>,
) -> bool {
    is_fresh_shallow_value_at(table, interns, ty, expr, 0, plans)
}

fn is_fresh_new_array_like(expr: &Expr, allow_ctor: impl Fn(&str) -> bool) -> bool {
    match expr {
        Expr::New(callee, args) => {
            let Expr::Ident(ctor) = callee.as_ref() else {
                return false;
            };
            if !allow_ctor(ctor) {
                return false;
            }
            match args.as_slice() {
                [] => ctor == "Array",
                [arg] => matches!(arg.as_value(), Some(Expr::Num(_) | Expr::Array(_))),
                _ => false,
            }
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Member(recv, method) if method == "fill" => {
                is_fresh_new_array_like(recv, allow_ctor)
            }
            Expr::Member(_, method) if method == "slice" => true,
            _ => false,
        },
        _ => false,
    }
}

fn stmts_always_exit(stmts: &[jsast::Stmt], depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    stmts.iter().any(|stmt| match stmt {
        jsast::Stmt::Return(_) | jsast::Stmt::Throw(_) => true,
        jsast::Stmt::If(_, then_b, Some(else_b)) => {
            stmts_always_exit(then_b, depth + 1) && stmts_always_exit(else_b, depth + 1)
        }
        jsast::Stmt::TryCatch { body, handler, .. } => {
            stmts_always_exit(body, depth + 1) && stmts_always_exit(handler, depth + 1)
        }
        jsast::Stmt::Block(inner) => stmts_always_exit(inner, depth + 1),
        jsast::Stmt::ExprStmt(_)
        | jsast::Stmt::Let(_, _)
        | jsast::Stmt::Lets(_)
        | jsast::Stmt::Const(_, _)
        | jsast::Stmt::If(_, _, None)
        | jsast::Stmt::Switch(_, _)
        | jsast::Stmt::Labeled(_, _)
        | jsast::Stmt::LoopForever(_)
        | jsast::Stmt::While(_, _)
        | jsast::Stmt::Continue(_)
        | jsast::Stmt::Break(_)
        | jsast::Stmt::FunctionDecl { .. }
        | jsast::Stmt::Import { .. }
        | jsast::Stmt::Comment(_)
        | jsast::Stmt::Loc(_) => false,
    })
}

fn is_fresh_shallow_arrow_body(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    body: &jsast::ArrowBody,
    depth: u8,
    plans: FlatPlans<'_>,
) -> bool {
    match body {
        jsast::ArrowBody::Expr(inner) => {
            is_fresh_shallow_value_at(table, interns, ty, inner, depth, plans)
        }
        jsast::ArrowBody::Block(stmts) => {
            if !stmts_always_exit(stmts, 0) {
                return false;
            }
            let mut saw_return = false;
            let mut stack: Vec<&jsast::Stmt> = stmts.iter().collect();
            while let Some(stmt) = stack.pop() {
                match stmt {
                    jsast::Stmt::Return(Some(ret_expr)) => {
                        if !is_fresh_shallow_value_at(table, interns, ty, ret_expr, depth, plans) {
                            return false;
                        }
                        saw_return = true;
                    }
                    jsast::Stmt::Return(None) => return false,
                    jsast::Stmt::If(_, then_b, else_b) => {
                        stack.extend(then_b.iter());
                        if let Some(eb) = else_b {
                            stack.extend(eb.iter());
                        }
                    }
                    jsast::Stmt::Switch(_, cases) => {
                        for c in cases {
                            stack.extend(c.body().iter());
                        }
                    }
                    jsast::Stmt::Labeled(_, inner) => stack.push(inner),
                    jsast::Stmt::LoopForever(body)
                    | jsast::Stmt::While(_, body)
                    | jsast::Stmt::Block(body) => stack.extend(body.iter()),
                    jsast::Stmt::TryCatch { body, handler, .. } => {
                        stack.extend(body.iter());
                        stack.extend(handler.iter());
                    }
                    jsast::Stmt::FunctionDecl { .. }
                    | jsast::Stmt::ExprStmt(_)
                    | jsast::Stmt::Let(_, _)
                    | jsast::Stmt::Lets(_)
                    | jsast::Stmt::Const(_, _)
                    | jsast::Stmt::Continue(_)
                    | jsast::Stmt::Break(_)
                    | jsast::Stmt::Throw(_)
                    | jsast::Stmt::Import { .. }
                    | jsast::Stmt::Comment(_)
                    | jsast::Stmt::Loc(_) => {}
                }
            }
            saw_return
        }
    }
}

fn is_fresh_shallow_value_at(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: &Expr,
    depth: u8,
    plans: FlatPlans<'_>,
) -> bool {
    if depth >= 6 {
        return false;
    }
    if let Expr::Seq(items) = expr {
        return items.last().is_some_and(|last| {
            is_fresh_shallow_value_at(table, interns, ty, last, depth + 1, plans)
        });
    }
    if let Expr::Call(callee, _) = expr {
        if let Expr::Arrow(_, body) = callee.as_ref() {
            return is_fresh_shallow_arrow_body(table, interns, ty, body, depth + 1, plans);
        }
    }
    let peeled = table.peeled(ty);
    if peeled != ty {
        if !table.needs_clone(peeled) {
            return true;
        }
        if table.crosses_transparent_union(ty) && matches!(expr, Expr::Undefined) {
            return true;
        }
        return is_fresh_shallow_value_at(table, interns, peeled, expr, depth + 1, plans);
    }
    if !table.needs_clone(ty) {
        return true;
    }
    if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, peeled)) {
        return match expr {
            Expr::Cond(_, t, e) => {
                is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                    && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
            }
            _ => is_fresh_new_array_like(expr, |ctor| ctor == layout.elem.ta_ctor()),
        };
    }
    if plans
        .flat_i64_array
        .and_then(|p| p.info(table, peeled))
        .is_some()
    {
        return match expr {
            Expr::Cond(_, t, e) => {
                is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                    && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
            }
            _ => is_fresh_new_array_like(expr, |ctor| ctor == "Int32Array"),
        };
    }
    if plans.soa_array_layout(table, peeled).is_some() {
        return false;
    }
    let Some(descriptor) = table.get(ty) else {
        return false;
    };
    match &descriptor.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } if descriptor.candidate() == RepresentationCandidate::None => {
            let all_shallow_plain = fields.iter().all(|field| {
                !table.needs_clone(field.ty)
                    && key_name(interns, field.key).as_deref() != Some("__proto__")
            });
            if !all_shallow_plain {
                return false;
            }
            match expr {
                Expr::Object(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if let Some(repr) = table.enum_repr(ty) {
                if let Some((_, some_variant, some_field)) = repr.niche_variants() {
                    let Some(payload_ty) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.get(some_field as usize))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    let Some(none_expr) = niche_none_expr(table, repr) else {
                        return false;
                    };
                    if expr == &none_expr {
                        return true;
                    }
                    if let Expr::Cond(_, t, e) = expr {
                        return is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                            && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans);
                    }
                    return is_fresh_shallow_value_at(
                        table,
                        interns,
                        payload_ty,
                        expr,
                        depth + 1,
                        plans,
                    );
                }
                if let Some((ok_variant, ok_field, err_variant, err_field)) =
                    repr.err_box_variants()
                {
                    let Some(ok_ty) = variants
                        .get(ok_variant as usize)
                        .and_then(|v| v.fields.get(ok_field as usize))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    let Some(err_ty) = variants
                        .get(err_variant as usize)
                        .and_then(|v| v.fields.get(err_field as usize))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    if let Expr::Cond(_, t, e) = expr {
                        return is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                            && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans);
                    }
                    if let Expr::New(callee, args) = expr {
                        if let Some(ctor) = table.err_box_ctor() {
                            if matches!(callee.as_ref(), Expr::Ident(id) if id == ctor)
                                && args.len() == 1
                            {
                                return !table.needs_clone(err_ty);
                            }
                        }
                    }
                    return !table.needs_clone(ok_ty)
                        && is_fresh_shallow_value_at(
                            table,
                            interns,
                            ok_ty,
                            expr,
                            depth + 1,
                            plans,
                        );
                }
            }
            if enum_payload_needs_deep_or_proto_clone(table, interns, variants) {
                return false;
            }
            let uniform_len = uniform_int_tag_keys(table, interns, peeled).map(|k| 1 + k.len());
            match expr {
                Expr::Object(entries) => uniform_len.is_none_or(|n| entries.len() == n),
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Tuple(_) | TypeKind::Closure { .. } => {
            let all_shallow = descriptor
                .js
                .fields
                .iter()
                .all(|field| !table.needs_clone(field.ty));
            if !all_shallow {
                return false;
            }
            match expr {
                Expr::Array(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Array { element, .. } => {
            if table.needs_clone(*element) {
                return false;
            }
            match expr {
                Expr::Array(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => is_fresh_new_array_like(expr, |ctor| {
                    ctor == "Array"
                        || super::ast_util::TypedArrayKind::from_ctor_name(ctor).is_some()
                }),
            }
        }
        _ => false,
    }
}

/// Like [`clone_expr_with_pod_flat`], also recognizing [`crate::plan::flat_i64_array::FlatI64ArrayPlan`]
/// interleaved `Int32Array(2 * N)` arrays (cloned via `.slice()`).
pub(super) fn clone_expr_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    clone_expr_inner(table, interns, ty, value, nested_clone, policy, plans)
}

#[expect(
    clippy::too_many_arguments,
    reason = "clone entry threads type/intern tables, nested carrier flags, policy, and both flat-layout plans"
)]
pub fn clone_expr_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(TypeId, u32)>>,
) -> Expr {
    clone_expr_inner(
        table,
        interns,
        ty,
        value,
        nested_clone,
        policy,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields,
            soa: None,
            native_map_iters: None,
        },
    )
}

/// Like [`clone_expr`], guarding `Vec`/`String` struct fields against native carriers when
/// `nested_clone` indicates this function may hold nested `NativeVec`/`SliceView` or native
/// `String` carriers inside an aggregate, and cloning [`crate::plan::pod_flat::PodFlatPlan`]
/// structs/tuples via `.slice()`.
pub fn clone_expr_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Expr {
    clone_expr_inner(
        table,
        interns,
        ty,
        value,
        nested_clone,
        policy,
        FlatPlans {
            pod_flat,
            flat_i64_array: None,
            split_i64_fields: None,
            soa: None,
            native_map_iters: None,
        },
    )
}

fn clone_expr_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    if is_fresh_shallow_value(table, interns, ty, &value, plans) {
        return value;
    }
    let peeled = table.peeled(ty);
    if peeled != ty {
        if !table.needs_clone(peeled) {
            return value;
        }
        let copy = clone_expr_inner(
            table,
            interns,
            peeled,
            value.clone(),
            nested_clone,
            policy,
            plans,
        );
        if !table.crosses_transparent_union(ty) {
            return copy;
        }
        return jsast::cond(
            jsast::binary(BinOp::StrictNe, value, jsast::undefined()),
            copy,
            jsast::undefined(),
        );
    }
    if plans.pod_flat.and_then(|p| p.get(table, peeled)).is_some()
        || plans
            .flat_i64_array
            .and_then(|p| p.info(table, peeled))
            .is_some()
    {
        return jsast::method_call(value, "slice", vec![]);
    }
    if let Some((layout, _)) = plans.soa_array_layout(table, peeled) {
        return soa_clone_cols_expr(layout, value);
    }
    let clone_field = |field_ty: TypeId, read: Expr| {
        if table.needs_clone(field_ty) {
            clone_expr_inner(table, interns, field_ty, read, nested_clone, policy, plans)
        } else {
            read
        }
    };
    let Some(descriptor) = table.get(ty) else {
        return shallow_clone(value);
    };
    match &descriptor.kind {
        TypeKind::Adt {
            kind: kind @ (AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. }),
            ..
        } => {
            let is_union = matches!(kind, AdtKind::Union { .. });
            if !is_union
                && policy == ClonePolicy::Size
                && struct_needs_clone_helper_size(table, interns, ty)
            {
                let helper = clone_helper_name(ty, nested_clone, policy);
                return jsast::call(jsast::id(helper), vec![value]);
            }
            clone_struct_inline(
                table,
                interns,
                ty,
                descriptor,
                fields,
                is_union,
                value,
                nested_clone,
                policy,
                plans,
            )
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if let Some(repr) = table.enum_repr(ty) {
                if let Some((_, some_variant, some_field)) = repr.niche_variants() {
                    if let Some(payload_ty) = variants
                        .get(some_variant as usize)
                        .and_then(|v| v.fields.get(some_field as usize))
                        .map(|f| f.ty)
                    {
                        if !table.needs_clone(payload_ty) {
                            return value;
                        }
                        if let Some(none_expr) = niche_none_expr(table, repr) {
                            return clone_once(value, "$co", |v| {
                                jsast::cond(
                                    jsast::binary(BinOp::StrictNe, v.clone(), none_expr.clone()),
                                    clone_expr_inner(
                                        table,
                                        interns,
                                        payload_ty,
                                        v,
                                        nested_clone,
                                        policy,
                                        plans,
                                    ),
                                    none_expr,
                                )
                            });
                        }
                    }
                }
                if let Some((ok_variant, ok_field, err_variant, err_field)) =
                    repr.err_box_variants()
                {
                    if let (Some(ok_ty), Some(err_ty), Some(ctor)) = (
                        variants
                            .get(ok_variant as usize)
                            .and_then(|v| v.fields.get(ok_field as usize))
                            .map(|f| f.ty),
                        variants
                            .get(err_variant as usize)
                            .and_then(|v| v.fields.get(err_field as usize))
                            .map(|f| f.ty),
                        err_box_ctor_expr(table),
                    ) {
                        return clone_once(value, "$ce", |v| {
                            let err_read = jsast::member(v.clone(), "_0");
                            let err_cloned = if table.needs_clone(err_ty) {
                                clone_expr_inner(
                                    table,
                                    interns,
                                    err_ty,
                                    err_read,
                                    nested_clone,
                                    policy,
                                    plans,
                                )
                            } else {
                                err_read
                            };
                            let ok_cloned = if table.needs_clone(ok_ty) {
                                clone_expr_inner(
                                    table,
                                    interns,
                                    ok_ty,
                                    v.clone(),
                                    nested_clone,
                                    policy,
                                    plans,
                                )
                            } else {
                                v.clone()
                            };
                            jsast::cond(
                                jsast::binary(BinOp::Instanceof, v, ctor.clone()),
                                jsast::new(ctor, vec![err_cloned]),
                                ok_cloned,
                            )
                        });
                    }
                }
            }
            clone_enum(
                table,
                interns,
                peeled,
                variants,
                value,
                nested_clone,
                policy,
                plans,
            )
        }
        TypeKind::Tuple(_) | TypeKind::Closure { .. } => jsast::array(
            descriptor
                .js
                .fields
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    clone_field(field.ty, jsast::index(value.clone(), jsast::num(i as f64)))
                })
                .collect(),
        ),
        TypeKind::Array { element, .. } if table.needs_clone(*element) => jsast::method_call(
            value,
            "map",
            vec![jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                clone_expr_inner(
                    table,
                    interns,
                    *element,
                    jsast::id(CLONE_PARAM),
                    nested_clone,
                    policy,
                    plans,
                ),
            )],
        ),
        TypeKind::Array { .. } => jsast::method_call(value, "slice", vec![]),
        _ => shallow_clone(value),
    }
}

pub fn clone_expr_with(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
) -> Expr {
    clone_expr_with_pod_flat(
        table,
        interns,
        ty,
        value,
        nested_clone,
        ClonePolicy::Speed,
        None,
    )
}

/// Like [`clone_expr_with`], parameterized by [`ClonePolicy`] so `ReleaseSize` can outline
/// repeated medium-enum and large/nested-struct deep clones into shared per-type helpers while
/// keeping `ReleaseSpeed` inline thresholds unchanged.
#[cfg(test)]
pub fn clone_expr_with_policy(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
) -> Expr {
    clone_expr_with_pod_flat(table, interns, ty, value, nested_clone, policy, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared struct/union clone builder parameterized by policy, nested carriers, and PodFlatPlan"
)]
fn clone_struct_inline(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    descriptor: &TypeDescriptor,
    fields: &[FieldDescriptor],
    is_union: bool,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    let omit_zst = !is_union && can_omit_zst_struct_fields(table, interns, ty);
    let clone_field = |field_ty: TypeId, read: Expr| {
        if table.needs_clone(field_ty) {
            clone_expr_inner(table, interns, field_ty, read, nested_clone, policy, plans)
        } else {
            read
        }
    };
    let peeled_ty = table.peeled(ty);
    let struct_clone = |src: Expr| {
        let mut entries = Vec::with_capacity(fields.len());
        for (fi, field) in fields.iter().enumerate() {
            if omit_zst && table.is_zst(field.ty) {
                continue;
            }
            let key = key_name(interns, field.key).unwrap_or_default();
            if !is_union && plans.is_split_i64_field(peeled_ty, fi as u32) {
                let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                entries.push((k_lo.clone(), jsast::member(src.clone(), k_lo)));
                entries.push((k_hi.clone(), jsast::member(src.clone(), k_hi)));
                continue;
            }
            let field_read = jsast::member(src.clone(), key.clone());
            let read = if is_union && table.needs_clone(field.ty) {
                // Only one union field is active at runtime; inactive fields are
                // `undefined` and must not invoke `.slice()` / field clones.
                clone_once(field_read, "$cu", |v| {
                    jsast::cond(
                        jsast::binary(BinOp::StrictNe, v.clone(), jsast::undefined()),
                        clone_field(field.ty, v),
                        jsast::undefined(),
                    )
                })
            } else {
                clone_field(field.ty, field_read)
            };
            entries.push((key, read));
        }
        jsast::object(entries)
    };
    // A struct/enum containing a Vec or String field may carry a native carrier
    // (`NativeVec`, `SliceView`, `HostString`, `StringBuilder`) at runtime when cloned
    // via `OpKind::Copy` (e.g. `Result::branch`, `Option::take`, `mem::replace`). Only
    // emit the native-shape guard in functions that actually carry nested native carriers.
    match descriptor.candidate() {
        RepresentationCandidate::Vec
            if nested_clone.native_vec
                && descriptor.allocator()
                    == mires_object::jir::types::AllocatorIdentity::Global =>
        {
            clone_once(value, "$cv", |v| {
                jsast::object_of(vec![
                    ("buf", jsast::member(v.clone(), "buf")),
                    ("len", jsast::member(v, "len")),
                ])
            })
        }
        RepresentationCandidate::String if nested_clone.native_string => {
            clone_once(value, "$cs", |v| {
                jsast::object_of(vec![
                    ("s", jsast::member(v.clone(), "s")),
                    ("cap", jsast::member(v, "cap")),
                ])
            })
        }
        RepresentationCandidate::BTreeMap if nested_clone.map => clone_once(value, "$cm", |v| {
            jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(v.clone(), "size"),
                    jsast::undefined(),
                ),
                v.clone(),
                struct_clone(v),
            )
        }),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
            if nested_clone.rc_cell
                && descriptor.allocator()
                    == mires_object::jir::types::AllocatorIdentity::Global =>
        {
            clone_once(value, "$cr", |v| {
                jsast::object_of(vec![("ptr", jsast::member(v, "ptr"))])
            })
        }
        RepresentationCandidate::RefCell
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::RwLock
            if nested_clone.rc_cell =>
        {
            let (flag_key, payload_key) = match descriptor.candidate() {
                RepresentationCandidate::RefCell => ("borrow", "value"),
                RepresentationCandidate::Mutex => ("locked", "data"),
                RepresentationCandidate::RwLock => ("state", "data"),
                _ => unreachable!(),
            };
            let val_ty = fields
                .iter()
                .find(|f| key_name(interns, f.key).as_deref() == Some(payload_key))
                .map(|f| f.ty);
            if let Some(val_ty) = val_ty {
                clone_once(value, "$cc", |v| {
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(v.clone(), flag_key),
                            jsast::undefined(),
                        ),
                        jsast::object_of(vec![(
                            "value",
                            clone_field(val_ty, jsast::member(v.clone(), "value")),
                        )]),
                        struct_clone(v),
                    )
                })
            } else {
                struct_clone(value)
            }
        }
        RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard
            if nested_clone.rc_cell =>
        {
            let flag_key = match descriptor.candidate() {
                RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut => {
                    "borrow"
                }
                _ => "lock",
            };
            clone_once(value, "$cg", |v| {
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(v.clone(), flag_key),
                        jsast::undefined(),
                    ),
                    v.clone(),
                    struct_clone(v),
                )
            })
        }
        _ if nested_clone.map
            && plans
                .native_map_iters
                .is_some_and(|iters| iters.contains(&peeled_ty)) =>
        {
            shallow_clone(value)
        }
        _ if nested_clone.map
            && matches!(
                descriptor.boundary_kind(),
                BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
            ) =>
        {
            clone_once(value, "$cm", |v| {
                jsast::cond(
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(v.clone(), "size"),
                            jsast::undefined(),
                        ),
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(v.clone(), "c"),
                            jsast::undefined(),
                        ),
                    ),
                    v.clone(),
                    struct_clone(v),
                )
            })
        }
        _ => struct_clone(value),
    }
}

/// Evaluates `value` once when `build` references it multiple times.
fn clone_once(value: Expr, param: &str, build: impl FnOnce(Expr) -> Expr) -> Expr {
    if matches!(&value, Expr::Ident(_)) {
        build(value)
    } else {
        jsast::call(
            jsast::arrow(vec![param.to_owned()], build(jsast::id(param))),
            vec![value],
        )
    }
}

/// The parameter of the clone arrow (`value.rs`, `ptr.rs`): `$`-prefixed so it cannot shadow a
/// local.
pub const CLONE_PARAM: &str = "$e";

fn nested_clone_mask(nested_clone: crate::lower::NestedClone) -> u8 {
    u8::from(nested_clone.map)
        | (u8::from(nested_clone.native_string) << 1)
        | (u8::from(nested_clone.native_vec) << 2)
        | (u8::from(nested_clone.rc_cell) << 3)
}

fn nested_clone_from_mask(mask: u8) -> Option<crate::lower::NestedClone> {
    if mask > 15 {
        return None;
    }
    Some(crate::lower::NestedClone {
        map: (mask & 1) != 0,
        native_string: (mask & 2) != 0,
        native_vec: (mask & 4) != 0,
        rc_cell: (mask & 8) != 0,
    })
}

/// Deterministic link name of the deep-clone helper synthesized for `ty` under `policy`.
pub fn clone_helper_name(
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
) -> String {
    let mask = nested_clone_mask(nested_clone);
    match (policy, mask) {
        (ClonePolicy::Speed, 0) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}", ty.0),
        (ClonePolicy::Speed, m) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_m{m}", ty.0),
        (ClonePolicy::Size, 0) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_s", ty.0),
        (ClonePolicy::Size, m) => format!("{LARGE_ENUM_CLONE_PREFIX}{:032x}_s{m}", ty.0),
    }
}

/// Deterministic link name of the deep-clone helper synthesized for a large enum `ty`.
#[cfg(test)]
pub fn large_enum_clone_helper_name(ty: TypeId, nested_clone: crate::lower::NestedClone) -> String {
    clone_helper_name(ty, nested_clone, ClonePolicy::Speed)
}

fn parse_large_enum_clone_helper_name(
    name: &str,
) -> Option<(TypeId, crate::lower::NestedClone, ClonePolicy)> {
    let rest = name.strip_prefix(LARGE_ENUM_CLONE_PREFIX)?;
    let (hex, mask, policy) = if let Some((hex, mask_str)) = rest.split_once("_s") {
        let mask = if mask_str.is_empty() {
            0
        } else {
            mask_str.parse::<u8>().ok()?
        };
        (hex, mask, ClonePolicy::Size)
    } else if let Some((hex, mask_str)) = rest.split_once("_m") {
        (hex, mask_str.parse::<u8>().ok()?, ClonePolicy::Speed)
    } else {
        (rest, 0, ClonePolicy::Speed)
    };
    if hex.len() != 32 {
        return None;
    }
    let raw = u128::from_str_radix(hex, 16).ok()?;
    let nested_clone = nested_clone_from_mask(mask)?;
    Some((TypeId(raw), nested_clone, policy))
}

fn enum_payload_needs_deep_or_proto_clone(
    table: &TypeTable,
    interns: &Interns,
    variants: &[VariantDescriptor],
) -> bool {
    variants.iter().any(|variant| {
        variant.fields.iter().any(|field| {
            table.needs_clone(field.ty)
                || key_name(interns, field.key).as_deref() == Some("__proto__")
        })
    })
}

fn ty_has_nested_deep_clone(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    let peeled = table.peeled(ty);
    if !table.needs_clone(peeled) {
        return false;
    }
    if depth >= 2 {
        return true;
    }
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => fields
            .iter()
            .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty))
        }),
        TypeKind::Array { element, .. } => table.needs_clone(*element),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| !table.is_zst(e) && table.needs_clone(e)),
        TypeKind::Closure { .. } => desc
            .js
            .fields
            .iter()
            .any(|f| !table.is_zst(f.ty) && table.needs_clone(f.ty)),
        _ => false,
    }
}

/// Whether `peeled` is a deep-cloning struct large or nested enough to outline into a shared
/// per-type clone helper in `ReleaseSize`.
fn struct_needs_clone_helper_size(table: &TypeTable, interns: &Interns, peeled: TypeId) -> bool {
    if !table.needs_clone(peeled) {
        return false;
    }
    let Some(descriptor) = table.get(peeled) else {
        return false;
    };
    if matches!(
        descriptor.candidate(),
        RepresentationCandidate::Vec | RepresentationCandidate::String
    ) {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &descriptor.kind
    else {
        return false;
    };
    let omit_zst = can_omit_zst_struct_fields(table, interns, peeled);
    let mut live_fields = 0usize;
    let mut cloned_fields = 0usize;
    let mut has_nested_deep = false;
    for field in fields {
        let is_zst = table.is_zst(field.ty);
        if !(omit_zst && is_zst) {
            live_fields += 1;
        }
        if !is_zst && table.needs_clone(field.ty) {
            cloned_fields += 1;
            if ty_has_nested_deep_clone(table, field.ty, 1) {
                has_nested_deep = true;
            }
        }
    }
    cloned_fields >= MIN_SIZE_CLONED_STRUCT_DEEP_FIELDS
        || (live_fields >= MIN_SIZE_CLONED_STRUCT_LIVE_FIELDS && cloned_fields >= 1)
        || (cloned_fields >= 2 && has_nested_deep)
}

fn enum_needs_clone_helper_with_policy(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ClonePolicy,
) -> bool {
    let peeled = table.peeled(ty);
    let Some(descriptor) = table.get(peeled) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return false;
    };
    if let Some(repr) = table.enum_repr(peeled) {
        if repr.niche_variants().is_some()
            || repr.err_box_variants().is_some()
            || matches!(
                repr,
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        {
            return false;
        }
    }
    if !enum_payload_needs_deep_or_proto_clone(table, interns, variants) {
        return false;
    }
    if variants.len() > MAX_CLONED_VARIANTS {
        return true;
    }
    if policy == ClonePolicy::Size {
        let deep_variants = variants
            .iter()
            .filter(|variant| {
                variant.fields.iter().any(|field| {
                    (!table.is_zst(field.ty) && table.needs_clone(field.ty))
                        || key_name(interns, field.key).as_deref() == Some("__proto__")
                })
            })
            .count();
        return deep_variants >= MIN_SIZE_CLONED_ENUM_VARIANTS;
    }
    false
}

/// Whether `ty` outlines its structural copy to a per-type clone helper under `policy`.
pub fn type_needs_clone_helper(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ClonePolicy,
) -> bool {
    let peeled = table.peeled(ty);
    enum_needs_clone_helper_with_policy(table, interns, peeled, policy)
        || (policy == ClonePolicy::Size && struct_needs_clone_helper_size(table, interns, peeled))
}

/// Every synthesized deep-clone helper name that lowerings over reachable items of `work_table`
/// may emit (covering both `Speed` large-enum helpers and `Size` medium-enum / large-struct
/// helpers).
pub fn all_large_enum_clone_helper_names(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<JsName> {
    let mut seen_interns: HashSet<InternsKey> = HashSet::new();
    let mut seen_types: HashSet<TypeId> = HashSet::new();
    let mut out = Vec::new();
    for name in reachable {
        let Some(item) = work_table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !seen_interns.insert(InternsKey::of(interns)) {
            continue;
        }
        let table = &interns.types;
        for desc in table.iter() {
            let peeled = table.peeled(desc.id);
            if !seen_types.insert(peeled) {
                continue;
            }
            let speed = type_needs_clone_helper(table, interns, peeled, ClonePolicy::Speed);
            let size = speed || type_needs_clone_helper(table, interns, peeled, ClonePolicy::Size);
            if !size {
                continue;
            }
            for mask in 0..8u8 {
                let nc = nested_clone_from_mask(mask).expect("mask 0..8 is valid");
                if speed {
                    out.push(JsName::new(clone_helper_name(
                        peeled,
                        nc,
                        ClonePolicy::Speed,
                    )));
                }
                out.push(JsName::new(clone_helper_name(
                    peeled,
                    nc,
                    ClonePolicy::Size,
                )));
            }
        }
    }
    out
}

fn uniform_shallow_clone_object(src: Expr, union_keys: &[String]) -> Expr {
    let mut entries = Vec::with_capacity(1 + union_keys.len());
    entries.push((TAG.to_string(), jsast::member(src.clone(), TAG)));
    for key in union_keys {
        entries.push((key.clone(), jsast::member(src.clone(), key.clone())));
    }
    jsast::object(entries)
}

#[expect(
    clippy::too_many_arguments,
    reason = "uniform variant clone helper shares context with clone_enum and clone helper builder"
)]
fn uniform_variant_clone_object(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    src: Expr,
    tag: Expr,
    variant: &VariantDescriptor,
    union_keys: &[String],
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    let mut by_key: BTreeMap<String, Expr> = BTreeMap::new();
    for field in &variant.fields {
        if table.is_zst(field.ty) || matches!(field.key, FieldKey::Transparent) {
            continue;
        }
        let Some(key) = key_name(interns, field.key) else {
            continue;
        };
        let read = jsast::member(src.clone(), key.clone());
        let read = if table.needs_clone(field.ty) {
            clone_expr_inner(table, interns, field.ty, read, nested_clone, policy, plans)
        } else {
            read
        };
        by_key.insert(key, read);
    }
    let mut entries = Vec::with_capacity(1 + union_keys.len());
    entries.push((TAG.to_string(), tag));
    for uk in union_keys {
        let val = by_key
            .remove(uk)
            .unwrap_or_else(|| uniform_int_tag_pad_expr(table, interns, peeled_ty, uk));
        entries.push((uk.clone(), val));
    }
    jsast::object(entries)
}

fn finish_clone_helper_item(
    name: &JsName,
    param: &str,
    body: Vec<jsast::Stmt>,
) -> crate::lower::LoweredItem {
    let decl = jsast::function(name.as_str(), vec![param.to_owned()], body);
    let refs = crate::link::compile::refs_of(&decl, name);
    crate::lower::LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: BTreeMap::new(),
    }
}

fn build_large_enum_clone_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let uniform_keys = uniform_int_tag_keys(table, interns, peeled);
    let param = "$v";
    let mut cases = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        let needs_explicit = variant.fields.iter().any(|field| {
            table.needs_clone(field.ty)
                || key_name(interns, field.key).as_deref() == Some("__proto__")
        });
        if !needs_explicit {
            continue;
        }
        let tag = variant_tag(table, interns, peeled, index as u32)
            .unwrap_or_else(|| tag_literal(interns, variant));
        let rebuilt = if let Some(ref union_keys) = uniform_keys {
            uniform_variant_clone_object(
                table,
                interns,
                peeled,
                jsast::id(param),
                tag.clone(),
                variant,
                union_keys,
                nested_clone,
                policy,
                plans,
            )
        } else {
            let mut entries = vec![(TAG.to_string(), tag.clone())];
            for field in &variant.fields {
                let key = key_name(interns, field.key).unwrap_or_default();
                let read = jsast::member(jsast::id(param), key.clone());
                let read = if table.needs_clone(field.ty) {
                    clone_expr_with_plans(
                        table,
                        interns,
                        field.ty,
                        read,
                        nested_clone,
                        policy,
                        plans.pod_flat,
                        plans.flat_i64_array,
                        plans.split_i64_fields,
                    )
                } else {
                    read
                };
                entries.push((key, read));
            }
            jsast::object(entries)
        };
        cases.push(jsast::case(tag, vec![jsast::ret(rebuilt)]));
    }
    let default_copy = if let Some(ref union_keys) = uniform_keys {
        uniform_shallow_clone_object(jsast::id(param), union_keys)
    } else {
        shallow_clone(jsast::id(param))
    };
    cases.push(jsast::default_case(vec![jsast::ret(default_copy)]));
    let body = vec![jsast::switch(jsast::member(jsast::id(param), TAG), cases)];
    Some(finish_clone_helper_item(name, param, body))
}

fn build_struct_clone_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    let param = "$v";
    let body_expr = clone_struct_inline(
        table,
        interns,
        peeled,
        descriptor,
        fields,
        false,
        jsast::id(param),
        nested_clone,
        policy,
        plans,
    );
    Some(finish_clone_helper_item(
        name,
        param,
        vec![jsast::ret(body_expr)],
    ))
}

fn build_clone_helper_lowering(
    name: &JsName,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Option<crate::lower::LoweredItem> {
    let peeled = table.peeled(ty);
    let descriptor = table.get(peeled)?;
    match &descriptor.kind {
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => build_large_enum_clone_lowering(
            name,
            table,
            interns,
            peeled,
            nested_clone,
            policy,
            plans,
        ),
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => build_struct_clone_lowering(name, table, interns, peeled, nested_clone, policy, plans),
        _ => None,
    }
}

fn needed_enum_clone_lowerings_inner<'a>(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: impl IntoIterator<Item = &'a JsName>,
    referenced: &BTreeSet<JsName>,
    is_existing: impl Fn(&JsName) -> bool,
    plans: FlatPlans<'_>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    let mut queue: VecDeque<JsName> = referenced
        .iter()
        .filter(|name| !is_existing(name) && name.as_str().starts_with(LARGE_ENUM_CLONE_PREFIX))
        .cloned()
        .collect();
    if queue.is_empty() {
        return Vec::new();
    }
    // Deduplicate borrowed `Interns` once by `InternsKey` (preserving deterministic first-seen
    // order in `reachable`) and resolve only the requested `TypeId`s on demand via `TypeTable::get`
    // instead of scanning every descriptor across every `TypeTable`.
    let mut unique_interns: Vec<&Interns> = Vec::new();
    let mut seen_interns: HashSet<InternsKey> = HashSet::new();
    for name in reachable {
        let Some(item) = work_table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            unique_interns.push(interns);
        }
    }
    let mut type_sources: BTreeMap<TypeId, Option<&Interns>> = BTreeMap::new();
    let mut emitted: BTreeSet<JsName> = BTreeSet::new();
    let mut out = Vec::new();
    while let Some(name) = queue.pop_front() {
        if is_existing(&name) || !emitted.insert(name.clone()) {
            continue;
        }
        let Some((ty, nested_clone, policy)) = parse_large_enum_clone_helper_name(name.as_str())
        else {
            continue;
        };
        let Some(interns) = *type_sources.entry(ty).or_insert_with(|| {
            unique_interns.iter().copied().find(|interns| {
                let table = &interns.types;
                table.get(ty).is_some()
                    && table.peeled(ty) == ty
                    && type_needs_clone_helper(table, interns, ty, ClonePolicy::Size)
            })
        }) else {
            continue;
        };
        let table = &interns.types;
        let Some(lowering) =
            build_clone_helper_lowering(&name, table, interns, ty, nested_clone, policy, plans)
        else {
            continue;
        };
        for r in &lowering.refs {
            if !is_existing(r)
                && !emitted.contains(r)
                && r.as_str().starts_with(LARGE_ENUM_CLONE_PREFIX)
            {
                queue.push_back(r.clone());
            }
        }
        out.push((name, lowering));
    }
    out
}

/// Synthesizes [`crate::lower::LoweredItem`]s for every per-type clone helper transitively
/// referenced by `referenced` that is not already in `existing`, using only `reachable` items'
/// specialized `TypeTable`s (never unreachable items whose `Interns` were not rewritten by
/// `plan::enum_repr::specialize_table`).
#[cfg(test)]
pub fn needed_enum_clone_lowerings_with_pod_flat(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_inner(
        work_table,
        reachable,
        referenced,
        |name| existing.contains(name),
        FlatPlans {
            pod_flat,
            flat_i64_array: None,
            split_i64_fields: None,
            soa: None,
            native_map_iters: None,
        },
    )
}

/// Synthesizes [`crate::lower::LoweredItem`]s for every per-type clone helper transitively
/// referenced by `referenced` that is not already present in `work_table`, checking
/// `work_table.contains_key` directly so callers never have to clone all `work_table.keys()`.
#[expect(
    clippy::too_many_arguments,
    reason = "table-wide enum-clone synthesis forwards lowering flags alongside plan metadata"
)]
pub fn needed_enum_clone_lowerings_for_table<'a>(
    work_table: &BTreeMap<JsName, LinkItem>,
    candidate_items: impl IntoIterator<Item = &'a JsName>,
    referenced: &BTreeSet<JsName>,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(TypeId, u32)>>,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
    native_map_iters: Option<&BTreeSet<TypeId>>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_inner(
        work_table,
        candidate_items,
        referenced,
        |name| work_table.contains_key(name),
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields,
            soa,
            native_map_iters,
        },
    )
}

#[cfg(test)]
pub fn needed_enum_clone_lowerings(
    work_table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
) -> Vec<(JsName, crate::lower::LoweredItem)> {
    needed_enum_clone_lowerings_with_pod_flat(work_table, reachable, referenced, existing, None)
}

/// A copy of an enum value: `TAG === "A" ? { TAG: "A", _0: ... } : ...` (`value.rs:700-758`),
/// or a call to a deduplicated per-type deep-clone helper when `policy` outlines the enum.
#[expect(
    clippy::too_many_arguments,
    reason = "enum clone builder parameterized by policy, nested carriers, and PodFlatPlan"
)]
fn clone_enum(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variants: &[VariantDescriptor],
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    let uniform_keys = uniform_int_tag_keys(table, interns, ty);
    if !enum_payload_needs_deep_or_proto_clone(table, interns, variants) {
        if let Some(union_keys) = uniform_keys {
            return clone_once(value, "$ce", |v| {
                uniform_shallow_clone_object(v, &union_keys)
            });
        }
        return shallow_clone(value);
    }
    if enum_needs_clone_helper_with_policy(table, interns, ty, policy) {
        let helper = clone_helper_name(ty, nested_clone, policy);
        return jsast::call(jsast::id(helper), vec![value]);
    }
    if let Some(union_keys) = uniform_keys {
        return clone_once(value, "$ce", |v| {
            let mut deep_indices: Vec<usize> = Vec::new();
            let mut shallow_indices: Vec<usize> = Vec::new();
            for (index, variant) in variants.iter().enumerate() {
                let is_deep = variant
                    .fields
                    .iter()
                    .any(|field| !table.is_zst(field.ty) && table.needs_clone(field.ty));
                if is_deep {
                    deep_indices.push(index);
                } else {
                    shallow_indices.push(index);
                }
            }
            if deep_indices.is_empty() {
                return uniform_shallow_clone_object(v, &union_keys);
            }
            let variant_copy = |index: usize| {
                let variant = &variants[index];
                let tag = variant_tag(table, interns, ty, index as u32)
                    .unwrap_or_else(|| tag_literal(interns, variant));
                let rebuilt = uniform_variant_clone_object(
                    table,
                    interns,
                    ty,
                    v.clone(),
                    tag.clone(),
                    variant,
                    &union_keys,
                    nested_clone,
                    policy,
                    plans,
                );
                (tag, rebuilt)
            };
            let (tested, mut copy) = match shallow_indices.as_slice() {
                [] => {
                    let (&last_idx, rest) = deep_indices
                        .split_last()
                        .expect("deep_indices checked non-empty");
                    (rest, variant_copy(last_idx).1)
                }
                &[sole_shallow] => (deep_indices.as_slice(), variant_copy(sole_shallow).1),
                _ => (
                    deep_indices.as_slice(),
                    uniform_shallow_clone_object(v.clone(), &union_keys),
                ),
            };
            for &index in tested.iter().rev() {
                let (tag, rebuilt) = variant_copy(index);
                copy = jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::member(v.clone(), TAG), tag),
                    rebuilt,
                    copy,
                );
            }
            copy
        });
    }
    let variant_copy = |index: usize, variant: &VariantDescriptor| {
        let tag = variant_tag(table, interns, ty, index as u32)
            .unwrap_or_else(|| tag_literal(interns, variant));
        let mut entries = vec![(TAG.to_string(), tag.clone())];
        for field in &variant.fields {
            let key = key_name(interns, field.key).unwrap_or_default();
            let read = jsast::member(value.clone(), key.clone());
            let read = if table.needs_clone(field.ty) {
                clone_expr_inner(table, interns, field.ty, read, nested_clone, policy, plans)
            } else {
                read
            };
            entries.push((key, read));
        }
        (tag, jsast::object(entries))
    };
    let Some((last_idx, last)) = variants.iter().enumerate().next_back() else {
        return shallow_clone(value);
    };
    let mut copy = variant_copy(last_idx, last).1;
    for (index, variant) in variants[..variants.len() - 1].iter().enumerate().rev() {
        let (tag, rebuilt) = variant_copy(index, variant);
        copy = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::member(value.clone(), TAG), tag),
            rebuilt,
            copy,
        );
    }
    copy
}

/// The empty container a value of `ty` is assembled in when MIR writes its fields one by one into a
/// local that was never assigned whole (`lower/assembly.rs`): `[]`
/// for a tuple, an array or the environment of a closure or an async closure, `{}` for a struct, a
/// union or an enum with a payload. `None` for every other value, including a zero-sized one and a
/// transparent wrapper around a scalar, whose field write is a write of the whole value.
pub fn fresh_container(table: &TypeTable, ty: TypeId) -> Option<Expr> {
    if table.is_zst(ty) {
        return None;
    }
    match kind(table, ty)? {
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. } => Some(jsast::array(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
            ..
        } => Some(jsast::object(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(table.peeled(ty)),
            Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
        ) =>
        {
            Some(jsast::object(Vec::new()))
        }
        _ => None,
    }
}

/// Like [`fresh_container`], but under `optimized == true` pre-populates plain `1..=12`-field
/// structs (`{ f0: undefined, f1: undefined, ... }`) and uniform internal
/// `EnumRepr::IntTag { fieldless: false }` enums (`{ TAG: undefined, k0: undefined, ... }`) so
/// field-by-field MIR assembly enters the canonical monomorphic V8 Hidden Class immediately.
#[cfg(test)]
pub fn fresh_container_for_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(TypeId, u32)>>,
) -> Option<Expr> {
    fresh_container_for_with_flat_plans(
        table,
        interns,
        ty,
        optimized,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields,
            soa: None,
            native_map_iters: None,
        },
    )
}

pub(super) fn fresh_container_for_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    plans: FlatPlans<'_>,
) -> Option<Expr> {
    let pod_flat = plans.pod_flat;
    let flat_i64_array = plans.flat_i64_array;
    let split_i64_fields = plans.split_i64_fields;
    if table.is_zst(ty) {
        return None;
    }
    let peeled = table.peeled(ty);
    if let Some(layout) = pod_flat.and_then(|p| p.get(table, peeled)) {
        return Some(jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        ));
    }
    if let Some(info) = flat_i64_array.and_then(|p| p.info(table, ty)) {
        return Some(super::constant::flat_i64_array_zero_expr(info));
    }
    if let Some((layout, len)) = plans.soa_array_layout(table, peeled) {
        return Some(soa_zero_cols_expr(layout, len));
    }
    let desc = table.get(peeled)?;
    match &desc.kind {
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. } => Some(jsast::array(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if optimized
                && desc.candidate() == RepresentationCandidate::None
                && desc.layout.is_sized()
                && desc.js.unsized_tail.is_none()
                && !fields.is_empty()
            {
                let omit_zst = can_omit_zst_struct_fields(table, interns, peeled);
                let mut keys: Vec<String> = Vec::with_capacity(fields.len());
                let mut valid = true;
                for (fi, field) in fields.iter().enumerate() {
                    if omit_zst && table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(key) = key_name(interns, field.key) else {
                        valid = false;
                        break;
                    };
                    if split_i64_fields.is_some_and(|s| s.contains(&(peeled, fi as u32))) {
                        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                        if keys.contains(&k_lo) || keys.contains(&k_hi) {
                            valid = false;
                            break;
                        }
                        keys.push(k_lo);
                        keys.push(k_hi);
                    } else {
                        if key == "__proto__" || keys.contains(&key) {
                            valid = false;
                            break;
                        }
                        keys.push(key);
                    }
                    if keys.len() > UNIFORM_INT_TAG_MAX_KEYS {
                        valid = false;
                        break;
                    }
                }
                if valid && !keys.is_empty() {
                    let entries = keys.into_iter().map(|k| (k, jsast::undefined())).collect();
                    return Some(jsast::object(entries));
                }
            }
            Some(jsast::object(Vec::new()))
        }
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        } => Some(jsast::object(Vec::new())),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } if matches!(
            table.enum_repr(peeled),
            Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
        ) =>
        {
            if optimized {
                if let Some(union_keys) = uniform_int_tag_keys(table, interns, peeled) {
                    let mut entries = Vec::with_capacity(1 + union_keys.len());
                    entries.push((TAG.to_string(), jsast::undefined()));
                    for key in union_keys {
                        let pad = uniform_int_tag_pad_expr(table, interns, peeled, &key);
                        entries.push((key, pad));
                    }
                    return Some(jsast::object(entries));
                }
            }
            Some(jsast::object(Vec::new()))
        }
        _ => None,
    }
}

#[cfg(test)]
pub fn fresh_container_for_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<Expr> {
    fresh_container_for_with_plans(table, interns, ty, optimized, pod_flat, None, None)
}

#[cfg(test)]
pub fn fresh_container_for(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    optimized: bool,
) -> Option<Expr> {
    fresh_container_for_with_plans(table, interns, ty, optimized, None, None, None)
}

/// The value of an *uninitialized* place of type `ty` (`rvalue.rs:811-820`): `undefined`,
/// `new Uint8Array(N)`/`new Int8Array(N)` for a `PodFlat` struct/tuple, `new Int32Array(2 * N)`
/// for a `FlatI64Array`, or `new Array(N)` for an array payload.
#[cfg(test)]
pub fn uninit_with_plans(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Expr {
    uninit_with_flat_plans(
        table,
        ty,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields: None,
            soa: None,
            native_map_iters: None,
        },
    )
}

pub(super) fn uninit_with_flat_plans(table: &TypeTable, ty: TypeId, plans: FlatPlans<'_>) -> Expr {
    let peeled = table.peeled(ty);
    if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, peeled)) {
        return jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        );
    }
    if let Some(info) = plans.flat_i64_array.and_then(|p| p.info(table, ty)) {
        return super::constant::flat_i64_array_zero_expr(info);
    }
    if let Some((layout, len)) = plans.soa_array_layout(table, peeled) {
        return soa_zero_cols_expr(layout, len);
    }
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Array { element, length }) if *length > 0 => {
            if let Some((ctor, _)) = super::rvalue::typed_array_ctor(table, *element) {
                jsast::new(jsast::id(ctor), vec![jsast::num(*length as f64)])
            } else {
                jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)])
            }
        }
        Some(TypeKind::Array { length, .. }) => {
            jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)])
        }
        _ => jsast::undefined(),
    }
}

#[cfg(test)]
pub fn uninit_with_pod_flat(
    table: &TypeTable,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Expr {
    uninit_with_plans(table, ty, pod_flat, None)
}

/// The size of `ty` in bytes, or `None` when it has no layout or no statically known size.
pub fn size_of(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized() {
        return None;
    }
    descriptor.layout.size()
}

/// The alignment of `ty` in bytes (used by `min_align_of`).
pub fn align_of(table: &TypeTable, ty: TypeId) -> Option<u64> {
    table.get(ty)?.layout.align()
}

/// Whether `ty` is a `Reference` or `RawPointer` after peeling.
pub fn is_pointer(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    )
}

/// The pointee of a pointer type, after peeling.
pub fn pointee_of(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    table.pointee(ty)
}

/// Whether the peeled type is a raw pointer (`ptr.rs::is_raw`).
pub fn is_raw(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    )
}

/// The peeled kind of `ty`.
pub fn kind(table: &TypeTable, ty: TypeId) -> Option<&TypeKind> {
    table.get(table.peeled(ty)).map(|d| &d.kind)
}

/// Whether the type is `str` after peeling.
pub fn is_str(table: &TypeTable, ty: TypeId) -> bool {
    matches!(kind(table, ty), Some(TypeKind::Str))
}

/// Whether the peeled type is a mutable reference or mutable raw pointer (`&mut T` / `*mut T`).
pub fn is_mutable_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        kind(table, ty),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

/// Whether the peeled type is a `str` pointer represented as a live `{ buf, off, len }` UTF-8 byte
/// slice (`&mut str`, `*const str`, `*mut str`, and transparent wrappers such as `NonNull<str>`,
/// `Unique<str>`, `Box<str>`) rather than an immutable JavaScript string (`&str`).
pub fn is_mut_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        kind(table, ty),
        Some(
            TypeKind::Reference {
                pointee,
                mutable: true,
            } | TypeKind::RawPointer { pointee, .. }
        ) if is_str(table, *pointee)
    )
}

/// Whether the peeled type is an immutable shared `&str` reference, represented as a JavaScript
/// string (`PointerForm::Str`).
pub fn is_const_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        kind(table, ty),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if is_str(table, *pointee)
    )
}

/// Whether the type is `bool` after peeling.
pub fn is_bool(table: &TypeTable, ty: TypeId) -> bool {
    matches!(kind(table, ty), Some(TypeKind::Bool))
}

/// Whether the type is `char` after peeling.
pub fn is_char(table: &TypeTable, ty: TypeId) -> bool {
    matches!(kind(table, ty), Some(TypeKind::Char))
}

/// The float width, if the type is a float after peeling.
pub fn float_bits(table: &TypeTable, ty: TypeId) -> Option<u32> {
    match kind(table, ty) {
        Some(TypeKind::Float(width)) => Some(width.bits()),
        _ => None,
    }
}

/// Whether the type is `u8` after peeling.
pub fn is_u8(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        kind(table, ty),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        })
    )
}

/// Whether `===` on two values of this type answers the question Rust's `==` asks
/// (`rvalue.rs:775-789`).
pub fn compares_by_value(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_primitive_enum(ty) {
        return true;
    }
    matches!(
        table.get(ty).map(|d| &d.kind),
        Some(
            TypeKind::Integer { .. }
                | TypeKind::Float(..)
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. }
        )
    )
}

/// Whether a *raw* pointer to `pointee` is a slot record (`ptr.rs::is_slot_pointee`): every
/// sized non-zero-sized pointee except `str`.
pub fn is_slot_pointee(table: &TypeTable, pointee: TypeId) -> bool {
    if is_str(table, pointee) {
        return false;
    }
    match table.get(pointee) {
        Some(descriptor) => descriptor.layout.is_sized() && !descriptor.layout.is_zst(),
        None => false,
    }
}

/// Whether a value of pointer type `pointer_ty` is a slot record (`ptr.rs::is_slot`).
pub fn is_slot(table: &TypeTable, pointer_ty: TypeId) -> bool {
    match kind(table, pointer_ty) {
        Some(TypeKind::Reference { pointee, .. }) => {
            !table.is_indirect(*pointee) && is_slot_pointee(table, *pointee)
        }
        Some(TypeKind::RawPointer { pointee, .. }) => is_slot_pointee(table, *pointee),
        _ => false,
    }
}

/// The JavaScript value a `ty` whose bytes are all zero has, if this lowering can spell one
/// (`alloc_support.rs::zero_value`, over the type table instead of a scratch allocation).
#[cfg(test)]
pub fn zero_value(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<Expr> {
    zero_value_at(
        table,
        interns,
        ty,
        0,
        false,
        false,
        None,
        FlatPlans::default(),
    )
}

/// Empty universal flat `Vec<T, Global>` literal matching `NativeVecNew` (`{ buf, len }`).
pub fn empty_native_vec_expr(table: &TypeTable, interns: &Interns, vec_ty: TypeId) -> Option<Expr> {
    let elem = crate::analysis::heap::global_vec_elem_ty(table, vec_ty)?;
    let elem_desc = table.get(elem)?;
    if elem_desc.layout.is_zst() {
        return Some(jsast::object_of(vec![
            ("buf", jsast::undefined()),
            ("len", jsast::num(0)),
        ]));
    }
    if let Some(k) = crate::analysis::heap::native_vec_ta_kind(table, interns, elem) {
        return Some(jsast::object_of(vec![
            (
                "buf",
                super::shim_call(ShimHelper::NvEt, vec![jsast::num(f64::from(k))]),
            ),
            ("len", jsast::num(0)),
        ]));
    }
    let align = elem_desc.layout.align().unwrap_or(1).max(1);
    Some(jsast::object_of(vec![
        (
            "buf",
            super::shim_call(ShimHelper::NvEa, vec![jsast::num(align as f64)]),
        ),
        ("len", jsast::num(0)),
    ]))
}

/// Empty universal flat `Vec<T, Global>` literal honoring [`crate::analysis::heap::HeapPlan::packed_arr_vec_types`]:
/// returns a fresh mutable `{ buf: [], len: 0 }` for dense `PACKED_ELEMENTS` array vectors
/// instead of the shared frozen `_nv_ea` sentinel.
pub fn empty_native_vec_expr_for_heap(
    table: &TypeTable,
    interns: &Interns,
    vec_ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
) -> Option<Expr> {
    if heap.utf16_str_enabled && crate::analysis::utf16_str::is_u16_vec_ty(table, vec_ty) {
        return Some(jsast::object_of(vec![
            ("buf", jsast::string("")),
            ("len", jsast::num(0)),
        ]));
    }
    if heap.is_packed_arr_vec(table, vec_ty) {
        return Some(jsast::object_of(vec![
            ("buf", jsast::array(Vec::new())),
            ("len", jsast::num(0)),
        ]));
    }
    empty_native_vec_expr(table, interns, vec_ty)
}

pub(super) fn zero_value_for_heap_plan_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    plans: FlatPlans<'_>,
) -> Option<Expr> {
    zero_value_at(
        table,
        interns,
        ty,
        0,
        heap.native_string_enabled,
        heap.native_vec_enabled,
        Some(heap),
        plans,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-value synthesizer threads type/intern tables, heap mode flags, and flat-layout plans"
)]
pub fn zero_value_for_heap_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    native_string: bool,
    native_vec: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    split_i64_fields: Option<&BTreeSet<(TypeId, u32)>>,
) -> Option<Expr> {
    zero_value_at(
        table,
        interns,
        ty,
        0,
        native_string,
        native_vec,
        None,
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields,
            soa: None,
            native_map_iters: None,
        },
    )
}

#[cfg(test)]
pub fn zero_value_for_heap_plan_with_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    heap: &crate::analysis::heap::HeapPlan,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Option<Expr> {
    zero_value_at(
        table,
        interns,
        ty,
        0,
        heap.native_string_enabled,
        heap.native_vec_enabled,
        Some(heap),
        FlatPlans {
            pod_flat,
            flat_i64_array,
            split_i64_fields: Some(&heap.split_i64_fields),
            soa: None,
            native_map_iters: None,
        },
    )
}

pub fn zero_value_for_heap_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    native_string: bool,
    native_vec: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<Expr> {
    zero_value_for_heap_with_plans(
        table,
        interns,
        ty,
        native_string,
        native_vec,
        pod_flat,
        None,
        None,
    )
}

pub fn zero_value_for_heap(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    native_string: bool,
    native_vec: bool,
) -> Option<Expr> {
    zero_value_for_heap_with_pod_flat(table, interns, ty, native_string, native_vec, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive zero-value synthesizer threading heap and flat-layout plans"
)]
fn zero_value_at(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    depth: u32,
    native_string: bool,
    native_vec: bool,
    heap: Option<&crate::analysis::heap::HeapPlan>,
    plans: FlatPlans<'_>,
) -> Option<Expr> {
    if depth > 16 {
        return None;
    }
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized() {
        return None;
    }
    if descriptor.layout.is_zst() {
        return Some(jsast::undefined());
    }
    if native_string && descriptor.candidate() == RepresentationCandidate::String {
        return Some(jsast::object_of(vec![
            ("s", jsast::string("")),
            ("cap", jsast::num(0)),
        ]));
    }
    if native_vec
        && heap.is_none_or(|h| h.is_native_vec_ty(table, ty))
        && crate::analysis::heap::is_direct_global_vec_ty(table, ty)
    {
        let empty = match heap {
            Some(h) => empty_native_vec_expr_for_heap(table, interns, ty, h),
            None => empty_native_vec_expr(table, interns, ty),
        };
        if let Some(empty) = empty {
            return Some(empty);
        }
    }
    if let Some(inner) = descriptor.js.transparent {
        if let Some(value) = zero_value_at(
            table,
            interns,
            inner.ty,
            depth + 1,
            native_string,
            native_vec,
            heap,
            plans,
        ) {
            return Some(value);
        }
        // A transparent union (such as `MaybeUninit<&str>` inside `BTreeMap` `LeafNode::keys`)
        // is valid for all-zero / uninitialized storage even when its active payload type has no
        // zero value of its own.
        if matches!(
            descriptor.kind,
            TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            }
        ) {
            return Some(jsast::undefined());
        }
        return None;
    }
    if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, ty)) {
        return Some(jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(layout.len as f64)],
        ));
    }
    if let Some(info) = plans.flat_i64_array.and_then(|p| p.info(table, ty)) {
        return Some(super::constant::flat_i64_array_zero_expr(info));
    }
    if let Some((layout, len)) = plans.soa_array_layout(table, ty) {
        return Some(soa_zero_cols_expr(layout, len));
    }
    match &descriptor.kind {
        TypeKind::Bool => Some(jsast::boolean(false)),
        TypeKind::Char | TypeKind::Float(..) => Some(jsast::num(0)),
        TypeKind::Integer { .. } => int_literal(table, ty, 0),
        // A zeroed pointer is the null address, which is the number zero.
        TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => Some(jsast::num(0)),
        TypeKind::Pattern(base) => zero_value_at(
            table,
            interns,
            *base,
            depth + 1,
            native_string,
            native_vec,
            heap,
            plans,
        ),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let omit_zst = can_omit_zst_struct_fields(table, interns, ty);
            let peeled_ty = table.peeled(ty);
            let mut entries = Vec::with_capacity(fields.len());
            for (fi, field) in fields.iter().enumerate() {
                if omit_zst && table.is_zst(field.ty) {
                    continue;
                }
                let key = key_name(interns, field.key)?;
                if plans.is_split_i64_field(peeled_ty, fi as u32) {
                    let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                    entries.push((k_lo, jsast::num(0)));
                    entries.push((k_hi, jsast::num(0)));
                    continue;
                }
                entries.push((
                    key,
                    zero_value_at(
                        table,
                        interns,
                        field.ty,
                        depth + 1,
                        native_string,
                        native_vec,
                        heap,
                        plans,
                    )?,
                ));
            }
            Some(jsast::object(entries))
        }
        TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } => {
            let index = zero_variant(table, variants, tag_layout)?;
            let variant = variants.get(index as usize)?;
            let mut fields = Vec::with_capacity(variant.fields.len());
            for field in &variant.fields {
                let key = key_name(interns, field.key)?;
                fields.push((
                    key,
                    zero_value_at(
                        table,
                        interns,
                        field.ty,
                        depth + 1,
                        native_string,
                        native_vec,
                        heap,
                        plans,
                    )?,
                ));
            }
            let expr = enum_value(table, interns, ty, index, fields)?;
            Some(pad_uniform_int_tag_expr(
                table,
                interns,
                table.peeled(ty),
                expr,
            ))
        }
        TypeKind::Tuple(elements) => Some(jsast::array(
            elements
                .iter()
                .map(|element| {
                    zero_value_at(
                        table,
                        interns,
                        *element,
                        depth + 1,
                        native_string,
                        native_vec,
                        heap,
                        plans,
                    )
                })
                .collect::<Option<Vec<_>>>()?,
        )),
        TypeKind::Array { element, length } => {
            let zero = zero_value_at(
                table,
                interns,
                *element,
                depth + 1,
                native_string,
                native_vec,
                heap,
                plans,
            )?;
            Some(jsast::array((0..*length).map(|_| zero.clone()).collect()))
        }
        _ => None,
    }
}

/// The variant an all-zero enum value holds: the one whose direct tag is zero, or under a niche
/// the variant the bit pattern `0` names ([`niche_variant`]).
fn zero_variant(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    tag_layout: &EnumTagLayout,
) -> Option<u32> {
    match tag_layout {
        EnumTagLayout::Niche(niche) => Some(niche_variant(table, variants, niche, 0)),
        EnumTagLayout::Direct(width) => variants
            .iter()
            .position(|variant| width.truncate(variant.logical_discr as u128) == 0)
            .map(|position| position as u32),
        // A single variant layout: the one variant.
        EnumTagLayout::None => (variants.len() == 1).then_some(0),
    }
}

/// Whether a type is uninhabited (`!`, a 0-variant enum, or an aggregate containing one).
pub fn is_uninhabited(table: &TypeTable, ty: TypeId) -> bool {
    let mut inhabited_cache: Option<HashSet<TypeId>> = None;
    let mut hit_cutoff = false;
    is_uninhabited_at(table, ty, 0, &mut inhabited_cache, &mut hit_cutoff)
}

fn is_uninhabited_at(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    inhabited_cache: &mut Option<HashSet<TypeId>>,
    hit_cutoff: &mut bool,
) -> bool {
    if depth > 16 {
        *hit_cutoff = true;
        return false;
    }
    if inhabited_cache
        .as_ref()
        .is_some_and(|cache| cache.contains(&ty))
    {
        return false;
    }
    let mut sub_cutoff = false;
    let uninhabited = match kind(table, ty) {
        Some(TypeKind::Never) => true,
        Some(TypeKind::Pattern(base)) => {
            is_uninhabited_at(table, *base, depth + 1, inhabited_cache, &mut sub_cutoff)
        }
        Some(TypeKind::Tuple(elements)) => elements.iter().any(|element| {
            is_uninhabited_at(table, *element, depth + 1, inhabited_cache, &mut sub_cutoff)
        }),
        Some(TypeKind::Array { element, length }) => {
            *length > 0
                && is_uninhabited_at(table, *element, depth + 1, inhabited_cache, &mut sub_cutoff)
        }
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) => fields.iter().any(|field| {
            is_uninhabited_at(table, field.ty, depth + 1, inhabited_cache, &mut sub_cutoff)
        }),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) => {
            // Any fieldless variant proves the enum inhabited immediately without recursing into
            // earlier payload variants (crucial for large AST enums).
            if variants.iter().any(|variant| variant.fields.is_empty()) {
                false
            } else {
                variants.iter().all(|variant| {
                    variant.fields.iter().any(|field| {
                        is_uninhabited_at(
                            table,
                            field.ty,
                            depth + 1,
                            inhabited_cache,
                            &mut sub_cutoff,
                        )
                    })
                })
            }
        }
        _ => return false,
    };
    if sub_cutoff {
        *hit_cutoff = true;
    } else if !uninhabited && depth >= 1 {
        inhabited_cache.get_or_insert_with(HashSet::new).insert(ty);
    }
    uninhabited
}

/// The inhabited niche variants of a niche-encoded enum and the raw tag bit pattern each one
/// occupies at width `bits` (`(variant_index, raw_bits)`).
///
/// Matches rustc's `TagEncoding::Niche` numbering (`niche_start.wrapping_add(v - start) & mask`,
/// skipping `untagged_variant` and uninhabited variants while preserving their slot offsets).
pub fn niche_variant_tags(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &mires_object::jir::types::Niche,
    bits: u32,
) -> Option<Vec<(u32, u128)>> {
    let present = |index: usize| {
        !variants[index]
            .fields
            .iter()
            .any(|field| is_uninhabited(table, field.ty))
    };
    let start = (0..variants.len())
        .find(|index| *index as u32 != niche.untagged_variant && present(*index))?;
    let end = (0..variants.len())
        .rev()
        .find(|index| *index as u32 != niche.untagged_variant && present(*index))?;
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let mut out = Vec::new();
    for index in start..=end {
        if index as u32 == niche.untagged_variant || !present(index) {
            continue;
        }
        let offset = (index - start) as u128;
        let raw_bits = niche.niche_start.wrapping_add(offset) & mask;
        out.push((index as u32, raw_bits));
    }
    (!out.is_empty()).then_some(out)
}

/// The variant a niche-encoded enum holds when its niche scalar reads `bits`
/// (`rustc_abi::TagEncoding::Niche`): the variant `niche_variants.start + (bits - niche_start)`
/// when that lands on a niche variant, the untagged variant otherwise.
///
/// The table records the untagged variant and `niche_start`; `niche_variants.start` is the first
/// present variant that is not the untagged one (rustc numbers the niche values from it, the
/// untagged variant's own slot in that numbering unused).
pub fn niche_variant(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &mires_object::jir::types::Niche,
    bits: u128,
) -> u32 {
    let present = |index: usize| {
        !variants[index]
            .fields
            .iter()
            .any(|field| is_uninhabited(table, field.ty))
    };
    let Some(start) = (0..variants.len())
        .find(|index| *index as u32 != niche.untagged_variant && present(*index))
    else {
        return niche.untagged_variant;
    };
    let Some(end) = (0..variants.len())
        .rev()
        .find(|index| *index as u32 != niche.untagged_variant && present(*index))
    else {
        return niche.untagged_variant;
    };
    // The width of the niche scalar decides how the subtraction wraps: the niche field's own
    // width when the path reaches an integer, the pointer width otherwise.
    let width = niche_width(table, variants, niche)
        .filter(|&w| w > 0)
        .unwrap_or(128);
    let mask = if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    };
    let relative = bits.wrapping_sub(niche.niche_start) & mask;
    let count = (end - start + 1) as u128;
    if relative < count {
        let variant = start as u128 + relative;
        if variant as u32 != niche.untagged_variant && present(variant as usize) {
            return variant as u32;
        }
    }
    niche.untagged_variant
}

/// The width in bits of the scalar a niche lives in, following the niche field path down the
/// untagged variant.
pub fn niche_width(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &mires_object::jir::types::Niche,
) -> Option<u32> {
    niche_width_at(table, variants, niche, 0)
}

fn niche_width_at(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &mires_object::jir::types::Niche,
    depth: usize,
) -> Option<u32> {
    enum StepFields<'a> {
        Fields(&'a [mires_object::jir::types::FieldDescriptor]),
        Single(TypeId),
        Array(TypeId, u64),
    }

    if depth > 16 {
        return None;
    }
    let mut step_fields =
        StepFields::Fields(&variants.get(niche.untagged_variant as usize)?.fields);
    let mut ty = None;
    for step in &niche.niche_field {
        // Follow the unpeeled field chain (`niche_facts` records rustc's unpeeled field indices,
        // including transparent wrappers like `NonZero<T>`, single-inhabited-variant enums, array
        // elements, and `ty::Pat` single-field steps).
        let next_ty = match step_fields {
            StepFields::Single(base) => {
                if *step != 0 {
                    return None;
                }
                base
            }
            StepFields::Array(element, length) => {
                if u64::from(*step) >= length {
                    return None;
                }
                element
            }
            StepFields::Fields(fields) => fields.get(*step as usize)?.ty,
        };
        ty = Some(next_ty);
        let descriptor = table.get(next_ty)?;
        step_fields = match &descriptor.kind {
            TypeKind::Pattern(base) => StepFields::Single(*base),
            TypeKind::Array { element, length } => StepFields::Array(*element, *length),
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                if let EnumTagLayout::Niche(inner_niche) = tag_layout {
                    StepFields::Fields(
                        variants
                            .get(inner_niche.untagged_variant as usize)
                            .map_or(&[], |v| v.fields.as_slice()),
                    )
                } else {
                    // Only a single-inhabited-variant enum (`Variants::Single`) has an unambiguous
                    // field list to descend into; 0 or >1 inhabited variants stop the path.
                    let mut inhabited = variants.iter().filter(|variant| {
                        !variant
                            .fields
                            .iter()
                            .any(|field| is_uninhabited(table, field.ty))
                    });
                    match (inhabited.next(), inhabited.next()) {
                        (Some(sole), None) => StepFields::Fields(sole.fields.as_slice()),
                        _ => StepFields::Fields(&[]),
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                ..
            } => StepFields::Fields(fields.as_slice()),
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => StepFields::Fields(&[]),
            _ => StepFields::Fields(&descriptor.js.fields),
        };
    }
    let ty = ty?;
    let peeled = table.peeled(ty);
    if let Some((_, bits)) = table.int_info(peeled) {
        return (bits > 0).then_some(bits);
    }
    match kind(table, peeled) {
        Some(TypeKind::Bool) => Some(8),
        Some(TypeKind::Char) => Some(32),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. }) => {
            Some(32)
        }
        Some(TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants: inner_variants,
                    tag_layout: EnumTagLayout::Niche(inner_niche),
                    ..
                },
            ..
        }) => niche_width_at(table, inner_variants, inner_niche, depth + 1),
        _ => size_of(table, peeled)
            .filter(|&bytes| bytes > 0)
            .map(|bytes| (bytes * 8) as u32),
    }
}

/// The variant of a `Number` enum whose logical discriminant is `discr`.
pub fn variant_with_logical_discr(table: &TypeTable, ty: TypeId, discr: i128) -> Option<u32> {
    enum_variants(table, ty)
        .iter()
        .position(|variant| variant.logical_discr == discr)
        .map(|position| position as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        FieldDescriptor, IntFacts, JsFacts, LayoutFacts, TypeDescriptor,
    };

    fn mk_u32(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn mk_zst(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn mk_arr(id: TypeId, elem: TypeId, len: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array {
                element: elem,
                length: len,
            },
            layout: LayoutFacts::sized(4 * len, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn mk_struct(
        interns: &mut Interns,
        id: TypeId,
        hash: u64,
        fields: &[(&str, TypeId)],
        candidate: RepresentationCandidate,
    ) -> TypeDescriptor {
        let vname = interns.intern_str("S");
        let fdescs: Vec<FieldDescriptor> = fields
            .iter()
            .enumerate()
            .map(|(i, (k, ty))| FieldDescriptor {
                key: FieldKey::Name(interns.intern_str(k)),
                ty: *ty,
                offset: (i * 4) as u64,
            })
            .collect();
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: vname,
                    fields: fdescs,
                },
                meta: mires_object::jir::types::AdtMeta {
                    candidate,
                    ..Default::default()
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn mk_int_tag_enum(
        interns: &mut Interns,
        id: TypeId,
        hash: u64,
        variants_spec: &[(&str, &[(&str, TypeId)])],
    ) -> TypeDescriptor {
        let variants = variants_spec
            .iter()
            .enumerate()
            .map(|(vi, (vname, fields))| VariantDescriptor {
                name: interns.intern_str(vname),
                fields: fields
                    .iter()
                    .enumerate()
                    .map(|(fi, (k, ty))| FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str(k)),
                        ty: *ty,
                        offset: 4 + (fi * 4) as u64,
                    })
                    .collect(),
                logical_discr: vi as i128,
            })
            .collect();
        interns.types.set_specialized_enum_repr(
            id,
            mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants,
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn uniform_int_tag_keys_covers_2_to_12_keys_and_skips_zst() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let zst_ty = TypeId(2);
        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_zst(zst_ty));

        // 2-variant enum with a ZST field on variant 0 and scalar on variant 1.
        let e2 = TypeId(10);
        let d2 = mk_int_tag_enum(
            &mut interns,
            e2,
            10,
            &[("A", &[("_0", u32_ty), ("_z", zst_ty)]), ("B", &[])],
        );
        interns.intern_type(d2);
        assert_eq!(
            uniform_int_tag_keys(&interns.types, &interns, e2),
            Some(vec!["_0".to_owned()])
        );

        // Padding drops pure ZST key `_z: undefined` and pads absent `_0: undefined`.
        let padded_a = pad_uniform_int_tag_expr(
            &interns.types,
            &interns,
            e2,
            jsast::object_of(vec![
                (TAG, jsast::num(0)),
                ("_0", jsast::id("x")),
                ("_z", jsast::undefined()),
            ]),
        );
        assert_eq!(jsast::expr_to_string(&padded_a), "{ TAG: 0, _0: x }");
        let padded_b = pad_uniform_int_tag_expr(
            &interns.types,
            &interns,
            e2,
            jsast::object_of(vec![(TAG, jsast::num(1))]),
        );
        assert_eq!(
            jsast::expr_to_string(&padded_b),
            "{ TAG: 1, _0: undefined }"
        );

        // Float-only uniform key `_0$f` pads absent variants with `-0` (V8 Double repr),
        // while non-float sibling key `_0` still pads with `undefined`.
        let f64_ty = TypeId(3);
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: f64_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let e_float = TypeId(15);
        let d_float = mk_int_tag_enum(
            &mut interns,
            e_float,
            15,
            &[("F64", &[("_0$f", f64_ty)]), ("U64", &[("_0", u32_ty)])],
        );
        interns.intern_type(d_float);
        assert!(is_pure_float_enum_key(
            &interns.types,
            &interns,
            e_float,
            "_0$f"
        ));
        assert!(!is_pure_float_enum_key(
            &interns.types,
            &interns,
            e_float,
            "_0"
        ));
        let padded_f = pad_uniform_int_tag_expr(
            &interns.types,
            &interns,
            e_float,
            jsast::object_of(vec![(TAG, jsast::num(0)), ("_0$f", jsast::id("x"))]),
        );
        assert_eq!(
            jsast::expr_to_string(&padded_f),
            "{ TAG: 0, _0$f: x, _0: undefined }"
        );
        let padded_u = pad_uniform_int_tag_expr(
            &interns.types,
            &interns,
            e_float,
            jsast::object_of(vec![(TAG, jsast::num(1)), ("_0", jsast::id("b"))]),
        );
        assert_eq!(
            jsast::expr_to_string(&padded_u),
            "{ TAG: 1, _0$f: -0, _0: b }"
        );
        let fresh_f = fresh_container_for(&interns.types, &interns, e_float, true)
            .expect("fresh enum container");
        assert_eq!(
            jsast::expr_to_string(&fresh_f),
            "{ TAG: undefined, _0$f: -0, _0: undefined }"
        );

        // 12-key enum is accepted; 13-key enum is rejected.
        let keys12: Vec<String> = (0..12).map(|i| format!("k{i}")).collect();
        let fields12: Vec<(&str, TypeId)> = keys12.iter().map(|k| (k.as_str(), u32_ty)).collect();
        let e12 = TypeId(11);
        let d12 = mk_int_tag_enum(&mut interns, e12, 11, &[("Big", &fields12), ("Empty", &[])]);
        interns.intern_type(d12);
        assert_eq!(
            uniform_int_tag_keys(&interns.types, &interns, e12).map(|v| v.len()),
            Some(12)
        );

        let keys13: Vec<String> = (0..13).map(|i| format!("k{i}")).collect();
        let fields13: Vec<(&str, TypeId)> = keys13.iter().map(|k| (k.as_str(), u32_ty)).collect();
        let e13 = TypeId(12);
        let d13 = mk_int_tag_enum(
            &mut interns,
            e13,
            12,
            &[("TooBig", &fields13), ("Empty", &[])],
        );
        interns.intern_type(d13);
        assert_eq!(uniform_int_tag_keys(&interns.types, &interns, e13), None);

        // `__proto__` field is rejected.
        let e_proto = TypeId(13);
        let d_proto = mk_int_tag_enum(
            &mut interns,
            e_proto,
            13,
            &[("A", &[("__proto__", u32_ty)]), ("B", &[])],
        );
        interns.intern_type(d_proto);
        assert_eq!(
            uniform_int_tag_keys(&interns.types, &interns, e_proto),
            None
        );
    }

    #[test]
    fn fresh_container_for_initializes_monomorphic_structs_and_int_tag_enums() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        interns.intern_type(mk_u32(u32_ty));

        let s_plain = TypeId(20);
        let ds_plain = mk_struct(
            &mut interns,
            s_plain,
            20,
            &[("x", u32_ty), ("y", u32_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_plain);
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, s_plain, true).unwrap()
            ),
            "{ x: undefined, y: undefined }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, s_plain, false).unwrap()
            ),
            "{}"
        );

        // Native candidate structs (e.g. String) keep empty `{}` container.
        let s_str = TypeId(21);
        let ds_str = mk_struct(
            &mut interns,
            s_str,
            21,
            &[("vec", u32_ty)],
            RepresentationCandidate::String,
        );
        interns.intern_type(ds_str);
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, s_str, true).unwrap()
            ),
            "{}"
        );

        // Uniform IntTag enum pre-populates TAG and payload keys when optimized.
        let e_tok = TypeId(22);
        let de_tok = mk_int_tag_enum(
            &mut interns,
            e_tok,
            22,
            &[
                ("Num", &[("_0", u32_ty)]),
                ("Pair", &[("_0", u32_ty), ("_1", u32_ty)]),
                ("Eof", &[]),
            ],
        );
        interns.intern_type(de_tok);
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, e_tok, true).unwrap()
            ),
            "{ TAG: undefined, _0: undefined, _1: undefined }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, e_tok, false).unwrap()
            ),
            "{}"
        );
    }

    #[test]
    fn clone_int_tag_enum_avoids_object_assign_and_preserves_uniform_shape() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let arr_ty = TypeId(2);
        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_arr(arr_ty, u32_ty, 4));

        // 1. Shallow-clonable 3-variant IntTag enum: direct `{ TAG: v.TAG, _0: v._0, _1: v._1 }`.
        let e_shallow = TypeId(30);
        let d_shallow = mk_int_tag_enum(
            &mut interns,
            e_shallow,
            30,
            &[
                ("A", &[("_0", u32_ty)]),
                ("B", &[("_0", u32_ty), ("_1", u32_ty)]),
                ("C", &[]),
            ],
        );
        interns.intern_type(d_shallow);
        let cloned_shallow = clone_expr(&interns.types, &interns, e_shallow, jsast::id("v"));
        assert_eq!(
            jsast::expr_to_string(&cloned_shallow),
            "{ TAG: v.TAG, _0: v._0, _1: v._1 }"
        );

        // 2. Deep-cloning 3-variant IntTag enum (1 deep variant + 2 shallow variants):
        //    collapses shallow arms to `{ TAG: v.TAG, a: v.a, b: v.b }` and pads deep arm!
        let e_deep = TypeId(31);
        let d_deep = mk_int_tag_enum(
            &mut interns,
            e_deep,
            31,
            &[
                ("Arr", &[("a", arr_ty)]),
                ("Num", &[("b", u32_ty)]),
                ("Unit", &[]),
            ],
        );
        interns.intern_type(d_deep);
        let cloned_deep = clone_expr(&interns.types, &interns, e_deep, jsast::id("v"));
        let deep_js = jsast::expr_to_string(&cloned_deep);
        assert!(
            !deep_js.contains("Object.assign"),
            "uniform IntTag deep clone must not use Object.assign: {deep_js}"
        );
        assert_eq!(
            deep_js,
            "v.TAG === 0 ? { TAG: 0, a: v.a.slice(), b: undefined } : { TAG: v.TAG, a: v.a, b: v.b }"
        );

        // 3. Large (>8-variant) IntTag enum helper pads explicit case arms and replaces default
        //    `Object.assign({}, $v)` with `{ TAG: $v.TAG, a: $v.a, b: $v.b }`.
        let e_large = TypeId(32);
        let d_large = mk_int_tag_enum(
            &mut interns,
            e_large,
            32,
            &[
                ("V0", &[("a", arr_ty)]),
                ("V1", &[("b", u32_ty)]),
                ("V2", &[]),
                ("V3", &[]),
                ("V4", &[]),
                ("V5", &[]),
                ("V6", &[]),
                ("V7", &[]),
                ("V8", &[]),
            ],
        );
        interns.intern_type(d_large);
        let helper = build_large_enum_clone_lowering(
            &JsName::new("$__mires_clone_test".to_owned()),
            &interns.types,
            &interns,
            e_large,
            crate::lower::NestedClone::default(),
            ClonePolicy::Speed,
            FlatPlans::default(),
        )
        .expect("large enum helper");
        let helper_js = jsast::stmt_to_string(&helper.decl);
        assert!(
            !helper_js.contains("Object.assign"),
            "large IntTag clone helper must not emit Object.assign:\n{helper_js}"
        );
        assert!(
            helper_js.contains("{ TAG: 0, a: $v.a.slice(), b: undefined }"),
            "deep case arm must be padded to uniform hidden class:\n{helper_js}"
        );
        assert!(
            helper_js.contains("{ TAG: $v.TAG, a: $v.a, b: $v.b }"),
            "default arm must copy uniform keys directly:\n{helper_js}"
        );
    }

    #[test]
    fn clone_expr_skips_redundant_clone_on_fresh_shallow_values_and_keeps_aliasing_or_deep() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let arr_ty = TypeId(2);
        let tree_idx_ty = TypeId(40);
        let opt_tree_idx_ty = TypeId(41);
        let deep_struct_ty = TypeId(42);
        let tup_ty = TypeId(43);

        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_arr(arr_ty, u32_ty, 4));
        let d_tree = mk_struct(
            &mut interns,
            tree_idx_ty,
            40,
            &[("_0", u32_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(d_tree);
        let d_deep = mk_struct(
            &mut interns,
            deep_struct_ty,
            42,
            &[("arr", arr_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(d_deep);

        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let f0_name = interns.intern_str("_0");
        interns.intern_type(TypeDescriptor {
            id: opt_tree_idx_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 41,
                },
                args: vec![tree_idx_ty],
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: tree_idx_ty,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: opt_tree_idx_ty,
                unsized_tail: None,
                enum_repr: Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.set_specialized_enum_repr(
            opt_tree_idx_ty,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        interns.intern_type(TypeDescriptor {
            id: tup_ty,
            name: None,
            kind: TypeKind::Tuple(vec![u32_ty, u32_ty]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: tup_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: u32_ty,
                        offset: 4,
                    },
                ],
            },
        });

        // Fresh shallow values skip redundant wrapping.
        let fresh_idx = jsast::object_of(vec![("_0", jsast::id("x"))]);
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                tree_idx_ty,
                fresh_idx.clone()
            )),
            "{ _0: x }"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                opt_tree_idx_ty,
                Expr::Null
            )),
            "null"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                opt_tree_idx_ty,
                fresh_idx
            )),
            "{ _0: x }"
        );
        let fresh_opt = jsast::cond(
            jsast::binary(BinOp::StrictNe, jsast::id("c"), Expr::Null),
            jsast::object_of(vec![("_0", jsast::member(jsast::id("c"), "_0"))]),
            Expr::Null,
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                opt_tree_idx_ty,
                fresh_opt
            )),
            "c !== null ? { _0: c._0 } : null"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                tup_ty,
                jsast::array(vec![jsast::id("a"), jsast::id("b")])
            )),
            "[a, b]"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                arr_ty,
                jsast::array(vec![
                    jsast::num(1),
                    jsast::num(2),
                    jsast::num(3),
                    jsast::num(4)
                ])
            )),
            "[1, 2, 3, 4]"
        );

        // Soundness: aliased identifiers and structs with `needs_clone` fields MUST still clone!
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                tree_idx_ty,
                jsast::id("v")
            )),
            "{ _0: v._0 }"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                opt_tree_idx_ty,
                jsast::id("opt")
            )),
            "opt !== null ? { _0: opt._0 } : null"
        );
        let deep_lit = jsast::object_of(vec![("arr", jsast::id("a"))]);
        let deep_cloned = jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            deep_struct_ty,
            deep_lit,
        ));
        assert!(
            deep_cloned.contains(".slice()"),
            "struct with nested needs_clone array field must still deep-clone: {deep_cloned}"
        );
    }

    #[test]
    fn omits_zst_fields_on_internal_structs_and_preserves_host_or_exported_structs() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let zst_ty = TypeId(2);
        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_zst(zst_ty));

        // 1. Internal Rust struct with ZST `_marker` and `alloc` fields.
        let s_internal = TypeId(50);
        let ds_internal = mk_struct(
            &mut interns,
            s_internal,
            50,
            &[("ptr", u32_ty), ("_marker", zst_ty), ("alloc", zst_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_internal);
        assert!(can_omit_zst_struct_fields(
            &interns.types,
            &interns,
            s_internal
        ));
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, s_internal, true).unwrap()
            ),
            "{ ptr: undefined }"
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                s_internal,
                jsast::id("v")
            )),
            "{ ptr: v.ptr }"
        );
        assert_eq!(
            jsast::expr_to_string(&zero_value(&interns.types, &interns, s_internal).unwrap()),
            "{ ptr: 0 }"
        );
        let stripped = strip_zst_struct_fields(
            &interns.types,
            &interns,
            s_internal,
            jsast::object_of(vec![
                ("ptr", jsast::id("p")),
                ("_marker", jsast::undefined()),
                ("alloc", jsast::undefined()),
            ]),
        );
        assert_eq!(jsast::expr_to_string(&stripped), "{ ptr: p }");

        // Side-effecting ZST field expression MUST NOT be dropped.
        let impure = strip_zst_struct_fields(
            &interns.types,
            &interns,
            s_internal,
            jsast::object_of(vec![
                ("ptr", jsast::id("p")),
                ("_marker", jsast::call(jsast::id("side"), vec![])),
                ("alloc", jsast::undefined()),
            ]),
        );
        assert_eq!(
            jsast::expr_to_string(&impure),
            "{ ptr: p, _marker: side() }"
        );

        // 2. Host-boundary, repr(C), and ExportSchema structs MUST keep ZST fields intact.
        let s_host = TypeId(51);
        let mut ds_host = mk_struct(
            &mut interns,
            s_host,
            51,
            &[("ptr", u32_ty), ("_marker", zst_ty)],
            RepresentationCandidate::None,
        );
        if let TypeKind::Adt { meta, .. } = &mut ds_host.kind {
            meta.boundary = PinnedBoundary::Host;
        }
        interns.intern_type(ds_host);
        assert!(!can_omit_zst_struct_fields(
            &interns.types,
            &interns,
            s_host
        ));
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                s_host,
                jsast::id("v")
            )),
            "{ ptr: v.ptr, _marker: v._marker }"
        );

        let s_repr_c = TypeId(52);
        let mut ds_repr_c = mk_struct(
            &mut interns,
            s_repr_c,
            52,
            &[("ptr", u32_ty), ("_marker", zst_ty)],
            RepresentationCandidate::None,
        );
        if let TypeKind::Adt { meta, .. } = &mut ds_repr_c.kind {
            meta.abi = NominalAbi::C;
        }
        interns.intern_type(ds_repr_c);
        assert!(!can_omit_zst_struct_fields(
            &interns.types,
            &interns,
            s_repr_c
        ));

        let s_exported = TypeId(53);
        let ds_exported = mk_struct(
            &mut interns,
            s_exported,
            53,
            &[("ptr", u32_ty), ("_marker", zst_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_exported);
        interns.export_schemas.insert(
            s_exported,
            mires_object::jir::types::ExportSchema::default(),
        );
        assert!(!can_omit_zst_struct_fields(
            &interns.types,
            &interns,
            s_exported
        ));
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for(&interns.types, &interns, s_exported, true).unwrap()
            ),
            "{ ptr: undefined, _marker: undefined }"
        );
    }

    #[test]
    fn release_size_outlines_large_structs_and_medium_enums_while_speed_stays_inline() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let arr_ty = TypeId(2);
        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_arr(arr_ty, u32_ty, 4));

        // 1. Large struct with 4 deep-cloned array fields.
        let s_big = TypeId(60);
        let ds_big = mk_struct(
            &mut interns,
            s_big,
            60,
            &[("a", arr_ty), ("b", arr_ty), ("c", arr_ty), ("d", arr_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_big);

        // 2. Outer struct containing two nested deep structs (2 cloned fields, nested deep).
        let s_outer = TypeId(61);
        let ds_outer = mk_struct(
            &mut interns,
            s_outer,
            61,
            &[("left", s_big), ("right", s_big), ("tag", u32_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_outer);

        // 3. Small struct with only 1 cloned field: stays inline even in Size mode.
        let s_small = TypeId(62);
        let ds_small = mk_struct(
            &mut interns,
            s_small,
            62,
            &[("a", arr_ty), ("n", u32_ty)],
            RepresentationCandidate::None,
        );
        interns.intern_type(ds_small);

        // 4. Medium enum (4 variants, 3 payload-cloning variants): outlined in Size, inline in Speed.
        let e_med = TypeId(63);
        let de_med = mk_int_tag_enum(
            &mut interns,
            e_med,
            63,
            &[
                ("V0", &[("a", arr_ty)]),
                ("V1", &[("b", arr_ty)]),
                ("V2", &[("c", arr_ty)]),
                ("Unit", &[]),
            ],
        );
        interns.intern_type(de_med);

        let nc = crate::lower::NestedClone::default();

        // Speed keeps large struct, outer struct, and medium enum inline.
        assert!(!type_needs_clone_helper(
            &interns.types,
            &interns,
            s_big,
            ClonePolicy::Speed
        ));
        assert!(!type_needs_clone_helper(
            &interns.types,
            &interns,
            e_med,
            ClonePolicy::Speed
        ));
        let speed_big = jsast::expr_to_string(&clone_expr_with_policy(
            &interns.types,
            &interns,
            s_big,
            jsast::id("v"),
            nc,
            ClonePolicy::Speed,
        ));
        assert!(
            speed_big.contains("v.a.slice()") && !speed_big.contains(LARGE_ENUM_CLONE_PREFIX),
            "Speed mode must keep struct clone inline: {speed_big}"
        );
        let speed_med = jsast::expr_to_string(&clone_expr_with_policy(
            &interns.types,
            &interns,
            e_med,
            jsast::id("v"),
            nc,
            ClonePolicy::Speed,
        ));
        assert!(
            speed_med.contains("v.TAG === 0") && !speed_med.contains(LARGE_ENUM_CLONE_PREFIX),
            "Speed mode must keep <=8-variant enum clone inline: {speed_med}"
        );

        // Size outlines large struct, nested outer struct, and medium enum, while keeping small struct inline.
        assert!(type_needs_clone_helper(
            &interns.types,
            &interns,
            s_big,
            ClonePolicy::Size
        ));
        assert!(type_needs_clone_helper(
            &interns.types,
            &interns,
            s_outer,
            ClonePolicy::Size
        ));
        assert!(!type_needs_clone_helper(
            &interns.types,
            &interns,
            s_small,
            ClonePolicy::Size
        ));
        assert!(type_needs_clone_helper(
            &interns.types,
            &interns,
            e_med,
            ClonePolicy::Size
        ));

        let outer_helper = clone_helper_name(s_outer, nc, ClonePolicy::Size);
        let big_helper = clone_helper_name(s_big, nc, ClonePolicy::Size);
        let med_helper = clone_helper_name(e_med, nc, ClonePolicy::Size);

        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_policy(
                &interns.types,
                &interns,
                s_outer,
                jsast::id("v"),
                nc,
                ClonePolicy::Size,
            )),
            format!("{outer_helper}(v)")
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_policy(
                &interns.types,
                &interns,
                e_med,
                jsast::id("v"),
                nc,
                ClonePolicy::Size,
            )),
            format!("{med_helper}(v)")
        );
        let small_size = jsast::expr_to_string(&clone_expr_with_policy(
            &interns.types,
            &interns,
            s_small,
            jsast::id("v"),
            nc,
            ClonePolicy::Size,
        ));
        assert_eq!(small_size, "{ a: v.a.slice(), n: v.n }");

        // Synthesized helper for `s_outer` delegates nested fields to `big_helper`, and
        // `build_clone_helper_lowering` produces valid non-recursive helpers for all three!
        let outer_item = build_clone_helper_lowering(
            &JsName::new(outer_helper),
            &interns.types,
            &interns,
            s_outer,
            nc,
            ClonePolicy::Size,
            FlatPlans::default(),
        )
        .expect("outer struct clone helper");
        let outer_js = jsast::stmt_to_string(&outer_item.decl);
        assert!(
            outer_js.contains(&format!("{big_helper}($v.left)"))
                && outer_js.contains(&format!("{big_helper}($v.right)"))
                && outer_item.refs.contains(&JsName::new(big_helper.clone())),
            "outer struct helper must transitively call nested struct helper:\n{outer_js}"
        );

        let big_item = build_clone_helper_lowering(
            &JsName::new(big_helper.clone()),
            &interns.types,
            &interns,
            s_big,
            nc,
            ClonePolicy::Size,
            FlatPlans::default(),
        )
        .expect("big struct clone helper");
        let big_js = jsast::stmt_to_string(&big_item.decl);
        assert!(
            big_js.contains("$v.a.slice()") && !big_item.refs.contains(&JsName::new(big_helper)),
            "big struct helper must expand fields inline without self-recursion:\n{big_js}"
        );

        let med_item = build_clone_helper_lowering(
            &JsName::new(med_helper),
            &interns.types,
            &interns,
            e_med,
            nc,
            ClonePolicy::Size,
            FlatPlans::default(),
        )
        .expect("medium enum clone helper");
        let med_js = jsast::stmt_to_string(&med_item.decl);
        assert!(
            med_js.contains("switch ($v.TAG)") && med_js.contains("$v.a.slice()"),
            "medium enum helper must switch on TAG and clone deep variants:\n{med_js}"
        );

        // Name parsing round-trips both Speed and Size modes across masks 0..8.
        for policy in [ClonePolicy::Speed, ClonePolicy::Size] {
            for mask in 0..8u8 {
                let nc_m = nested_clone_from_mask(mask).unwrap();
                let name = clone_helper_name(s_big, nc_m, policy);
                assert_eq!(
                    parse_large_enum_clone_helper_name(&name),
                    Some((s_big, nc_m, policy)),
                    "round-trip failed for {name}"
                );
            }
        }
    }

    fn build_pod_flat_value_fixture() -> (Interns, crate::plan::pod_flat::PodFlatPlan) {
        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let flat_u8_ty = TypeId(10);
        let flat_i8_ty = TypeId(11);
        let mu_flat_ty = TypeId(12);
        let outer_struct_ty = TypeId(13);
        let enum_ty = TypeId(14);

        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: Some(mires_object::jir::types::IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u8_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: true,
                fields: Vec::new(),
            },
        });
        interns.intern_type(mk_u32(u32_ty));

        let mut d_flat_u8 = mk_struct(
            &mut interns,
            flat_u8_ty,
            10,
            &[("a", u8_ty), ("b", u8_ty), ("c", u8_ty), ("d", u8_ty)],
            RepresentationCandidate::None,
        );
        d_flat_u8.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap());
        d_flat_u8.js.needs_clone = true;
        interns.intern_type(d_flat_u8);

        let mut d_flat_i8 = mk_struct(
            &mut interns,
            flat_i8_ty,
            11,
            &[("x", u8_ty), ("y", u8_ty)],
            RepresentationCandidate::None,
        );
        d_flat_i8.layout = LayoutFacts::sized(2, std::num::NonZeroU64::new(1).unwrap());
        d_flat_i8.js.needs_clone = true;
        interns.intern_type(d_flat_i8);

        let mu_name = interns.intern_str("MaybeUninit");
        let val_key = interns.intern_str("value");
        interns.intern_type(TypeDescriptor {
            id: mu_flat_ty,
            name: Some(mu_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: Vec::new(),
                kind: AdtKind::Union {
                    name: mu_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(val_key),
                        ty: flat_u8_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: true,
                crosses_transparent_union: true,
                transparent: Some(mires_object::jir::types::TransparentField {
                    field: 0,
                    ty: flat_u8_ty,
                }),
                peeled: flat_u8_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let mut d_outer = mk_struct(
            &mut interns,
            outer_struct_ty,
            13,
            &[("id", u32_ty), ("buf", flat_u8_ty)],
            RepresentationCandidate::None,
        );
        d_outer.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
        d_outer.js.needs_clone = true;
        interns.intern_type(d_outer);

        let d_enum = mk_int_tag_enum(
            &mut interns,
            enum_ty,
            14,
            &[
                ("Flat", &[("buf", flat_u8_ty)]),
                ("Flat2", &[("buf2", flat_i8_ty)]),
                ("Flat3", &[("buf3", flat_u8_ty)]),
                ("Empty", &[]),
            ],
        );
        interns.intern_type(d_enum);

        let mut layouts = BTreeMap::new();
        layouts.insert(
            flat_u8_ty,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 1,
                fields: vec![
                    PodFlatFieldKind::ByteLeaf { offset: 0 },
                    PodFlatFieldKind::ByteLeaf { offset: 1 },
                    PodFlatFieldKind::ByteLeaf { offset: 2 },
                    PodFlatFieldKind::ByteLeaf { offset: 3 },
                ],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            flat_i8_ty,
            PodFlatLayout {
                elem: PodFlatElem::I8,
                len: 2,
                depth: 1,
                fields: vec![
                    PodFlatFieldKind::ByteLeaf { offset: 0 },
                    PodFlatFieldKind::ByteLeaf { offset: 1 },
                ],
                nested_pod_flat: Vec::new(),
            },
        );
        (interns, PodFlatPlan::from_layouts(layouts))
    }

    #[test]
    fn pod_flat_clone_uninit_fresh_container_and_zero_value() {
        let (interns, pf) = build_pod_flat_value_fixture();
        let flat_u8_ty = TypeId(10);
        let flat_i8_ty = TypeId(11);
        let mu_flat_ty = TypeId(12);
        let outer_struct_ty = TypeId(13);
        let enum_ty = TypeId(14);
        let nc = crate::lower::NestedClone::default();

        // Direct PodFlat clone emits `.slice()`, even in Size mode (never struct helper).
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                jsast::id("v"),
                nc,
                ClonePolicy::Size,
                Some(&pf),
            )),
            "v.slice()"
        );
        // MaybeUninit<PodFlat> guards undefined and clones via `.slice()`.
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                mu_flat_ty,
                jsast::id("m"),
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "m !== undefined ? m.slice() : undefined"
        );
        // Outer struct containing PodFlat clones that field via `.slice()`.
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                outer_struct_ty,
                jsast::id("o"),
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "{ id: o.id, buf: o.buf.slice() }"
        );
        // Fresh PodFlat expressions skip redundant `.slice()`, while aliasing views keep it.
        let fresh_new = jsast::new(jsast::id("Uint8Array"), vec![jsast::num(4)]);
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                fresh_new,
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "new Uint8Array(4)"
        );
        let fresh_slice = jsast::method_call(jsast::id("v"), "slice", vec![]);
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                fresh_slice,
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "v.slice()"
        );
        let aliasing_ab = jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::id("ab"), jsast::num(0), jsast::num(4)],
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                aliasing_ab,
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "new Uint8Array(ab, 0, 4).slice()"
        );
        let aliasing_subarray = jsast::method_call(
            jsast::id("v"),
            "subarray",
            vec![jsast::num(0), jsast::num(4)],
        );
        assert_eq!(
            jsast::expr_to_string(&clone_expr_with_pod_flat(
                &interns.types,
                &interns,
                flat_u8_ty,
                aliasing_subarray,
                nc,
                ClonePolicy::Speed,
                Some(&pf),
            )),
            "v.subarray(0, 4).slice()"
        );

        // Synthesized enum clone helper threads `PodFlatPlan` so PodFlat variant fields use `.slice()`.
        let enum_helper = build_clone_helper_lowering(
            &JsName::new(clone_helper_name(enum_ty, nc, ClonePolicy::Size)),
            &interns.types,
            &interns,
            enum_ty,
            nc,
            ClonePolicy::Size,
            FlatPlans {
                pod_flat: Some(&pf),
                flat_i64_array: None,
                split_i64_fields: None,
                soa: None,
                native_map_iters: None,
            },
        )
        .expect("enum helper");
        let enum_helper_js = jsast::stmt_to_string(&enum_helper.decl);
        assert!(
            enum_helper_js.contains("$v.buf.slice()") && enum_helper_js.contains("$v.buf2.slice()"),
            "enum clone helper must clone PodFlat variant fields with .slice():\n{enum_helper_js}"
        );

        // uninit / fresh_container / zero_value_for_heap.
        assert_eq!(
            jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, flat_u8_ty, Some(&pf))),
            "new Uint8Array(4)"
        );
        assert_eq!(
            jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, mu_flat_ty, Some(&pf))),
            "new Uint8Array(4)"
        );
        assert_eq!(
            jsast::expr_to_string(&uninit_with_pod_flat(&interns.types, flat_i8_ty, Some(&pf))),
            "new Int8Array(2)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &fresh_container_for_with_pod_flat(
                    &interns.types,
                    &interns,
                    flat_u8_ty,
                    true,
                    Some(&pf),
                )
                .expect("fresh container")
            ),
            "new Uint8Array(4)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &zero_value_for_heap_with_pod_flat(
                    &interns.types,
                    &interns,
                    flat_i8_ty,
                    false,
                    false,
                    Some(&pf),
                )
                .expect("zero value")
            ),
            "new Int8Array(2)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &zero_value_for_heap_with_pod_flat(
                    &interns.types,
                    &interns,
                    outer_struct_ty,
                    false,
                    false,
                    Some(&pf),
                )
                .expect("outer zero value")
            ),
            "{ id: 0, buf: new Uint8Array(4) }"
        );
    }

    #[test]
    fn clone_expr_elides_clone_on_fresh_shallow_iifes_and_keeps_unsafe_iifes() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let f64_ty = TypeId(2);
        let arr_u8_ty = TypeId(3);
        let complex_ty = TypeId(4);
        let deep_ty = TypeId(5);

        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: Some(mires_object::jir::types::IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u8_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: true,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: f64_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: arr_u8_ty,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: arr_u8_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let mut d_complex = mk_struct(
            &mut interns,
            complex_ty,
            4,
            &[("re", f64_ty), ("im", f64_ty)],
            RepresentationCandidate::None,
        );
        d_complex.js.needs_clone = true;
        interns.intern_type(d_complex);

        let mut d_deep = mk_struct(
            &mut interns,
            deep_ty,
            5,
            &[("bytes", arr_u8_ty)],
            RepresentationCandidate::None,
        );
        d_deep.js.needs_clone = true;
        interns.intern_type(d_deep);

        // 1. Expression-body IIFE building `[u8; 4]` (like `to_le_bytes()`): must NOT emit `.slice()`.
        let bytes_iife = jsast::call(
            jsast::arrow(
                vec!["$b".to_owned()],
                jsast::array(vec![
                    jsast::binary(BinOp::BitAnd, jsast::id("$b"), jsast::num(255)),
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::binary(BinOp::UShr, jsast::id("$b"), jsast::num(8)),
                        jsast::num(255),
                    ),
                ]),
            ),
            vec![jsast::id("x")],
        );
        let bytes_iife_str = jsast::expr_to_string(&bytes_iife);
        assert_eq!(
            jsast::expr_to_string(&clone_expr(&interns.types, &interns, arr_u8_ty, bytes_iife)),
            bytes_iife_str
        );

        // 2. Expression-body IIFE building shallow `Complex<f64>`: must NOT emit outer clone.
        let complex_iife = jsast::call(
            jsast::arrow(
                vec!["$j".to_owned()],
                jsast::object_of(vec![("re", jsast::id("$j")), ("im", jsast::num(0))]),
            ),
            vec![jsast::id("x")],
        );
        let complex_iife_str = jsast::expr_to_string(&complex_iife);
        assert_eq!(
            jsast::expr_to_string(&clone_expr(
                &interns.types,
                &interns,
                complex_ty,
                complex_iife,
            )),
            complex_iife_str
        );

        // 3. Block-body IIFE whose every exit returns a fresh array literal: elides `.slice()`.
        let block_fresh = jsast::call(
            jsast::arrow_block(
                vec!["$j".to_owned()],
                vec![jsast::if_else(
                    jsast::id("$j"),
                    vec![jsast::ret(jsast::array(vec![jsast::num(1), jsast::num(2)]))],
                    vec![jsast::ret(jsast::array(vec![jsast::num(3), jsast::num(4)]))],
                )],
            ),
            vec![jsast::id("c")],
        );
        assert!(!jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            arr_u8_ty,
            block_fresh,
        ))
        .ends_with(".slice()"));

        // 4. Soundness: aliasing IIFE `($j => $j)(x)` MUST still emit `.slice()`.
        let alias_iife = jsast::call(
            jsast::arrow(vec!["$j".to_owned()], jsast::id("$j")),
            vec![jsast::id("x")],
        );
        assert!(jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            arr_u8_ty,
            alias_iife
        ))
        .ends_with(".slice()"));

        // 5. Soundness: block IIFE with possible undefined fallthrough MUST still emit `.slice()`.
        let fallthrough_iife = jsast::call(
            jsast::arrow_block(
                vec!["$j".to_owned()],
                vec![jsast::if_(
                    jsast::id("$j"),
                    vec![jsast::ret(jsast::array(vec![jsast::num(1), jsast::num(2)]))],
                )],
            ),
            vec![jsast::id("c")],
        );
        assert!(jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            arr_u8_ty,
            fallthrough_iife,
        ))
        .ends_with(".slice()"));

        // 6. Soundness: throw-only block IIFE (no `return`) MUST NOT be treated as fresh shallow.
        let throw_iife = jsast::call(
            jsast::arrow_block(vec![], vec![jsast::throw_abort("boom")]),
            vec![],
        );
        assert!(jsast::expr_to_string(&clone_expr(
            &interns.types,
            &interns,
            arr_u8_ty,
            throw_iife
        ))
        .ends_with(".slice()"));

        // 7. Soundness: IIFE returning struct with `needs_clone` field MUST still deep-clone.
        let deep_iife = jsast::call(
            jsast::arrow(
                vec!["$j".to_owned()],
                jsast::object_of(vec![("bytes", jsast::id("$j"))]),
            ),
            vec![jsast::id("arr")],
        );
        let deep_cloned =
            jsast::expr_to_string(&clone_expr(&interns.types, &interns, deep_ty, deep_iife));
        assert!(
            deep_cloned.contains(".slice()"),
            "IIFE returning deep struct must still clone nested bytes field: {deep_cloned}"
        );
    }

    #[test]
    fn needed_enum_clone_lowerings_for_table_matches_with_pod_flat() {
        use std::sync::Arc;

        use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
        use crate::jir::summary::ItemSummary;

        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        let arr_ty = TypeId(2);
        let inner_enum = TypeId(40);
        let outer_enum = TypeId(41);
        interns.intern_type(mk_u32(u32_ty));
        interns.intern_type(mk_arr(arr_ty, u32_ty, 4));
        let inner_desc = mk_int_tag_enum(
            &mut interns,
            inner_enum,
            40,
            &[
                ("I0", &[("a", arr_ty)]),
                ("I1", &[("b", u32_ty)]),
                ("I2", &[]),
                ("I3", &[]),
                ("I4", &[]),
                ("I5", &[]),
                ("I6", &[]),
                ("I7", &[]),
                ("I8", &[]),
            ],
        );
        interns.intern_type(inner_desc);
        let outer_desc = mk_int_tag_enum(
            &mut interns,
            outer_enum,
            41,
            &[
                ("O0", &[("inner", inner_enum)]),
                ("O1", &[("b", u32_ty)]),
                ("O2", &[]),
                ("O3", &[]),
                ("O4", &[]),
                ("O5", &[]),
                ("O6", &[]),
                ("O7", &[]),
                ("O8", &[]),
            ],
        );
        interns.intern_type(outer_desc);

        let fn_name = JsName::new("app$use_enums$h1".to_owned());
        let summary = ItemSummary::synthetic_available(fn_name.clone(), None);
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        table.insert(
            fn_name.clone(),
            LinkItem {
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::use_enums".to_owned(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(summary, Arc::new(interns)),
            },
        );

        let nc = crate::lower::NestedClone::default();
        let outer_helper = JsName::new(clone_helper_name(outer_enum, nc, ClonePolicy::Speed));
        let inner_helper = JsName::new(clone_helper_name(inner_enum, nc, ClonePolicy::Speed));
        let non_clone_ref = JsName::new("app$other$h2".to_owned());
        let referenced = BTreeSet::from([outer_helper.clone(), non_clone_ref]);
        let candidates = vec![fn_name];

        let existing: BTreeSet<JsName> = table.keys().cloned().collect();
        let expected = needed_enum_clone_lowerings_with_pod_flat(
            &table,
            &candidates,
            &referenced,
            &existing,
            None,
        );
        let actual = needed_enum_clone_lowerings_for_table(
            &table,
            &candidates,
            &referenced,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            actual.len(),
            2,
            "must synthesize outer and transitive inner helpers"
        );
        assert_eq!(actual.len(), expected.len());
        for ((a_name, a_item), (e_name, e_item)) in actual.iter().zip(expected.iter()) {
            assert_eq!(a_name, e_name);
            assert_eq!(a_item.refs, e_item.refs);
            assert_eq!(
                jsast::stmt_to_string(&a_item.decl),
                jsast::stmt_to_string(&e_item.decl)
            );
        }

        // When the inner helper is already present in `table`, both paths omit it identically.
        table.insert(
            inner_helper.clone(),
            LinkItem {
                name: inner_helper,
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "large enum clone helper".to_owned(),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::Synthesized,
            },
        );
        let existing2: BTreeSet<JsName> = table.keys().cloned().collect();
        let expected2 = needed_enum_clone_lowerings_with_pod_flat(
            &table,
            &candidates,
            &referenced,
            &existing2,
            None,
        );
        let actual2 = needed_enum_clone_lowerings_for_table(
            &table,
            &candidates,
            &referenced,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(actual2.len(), 1);
        assert_eq!(actual2[0].0, outer_helper);
        assert_eq!(actual2[0].0, expected2[0].0);
        assert_eq!(
            jsast::stmt_to_string(&actual2[0].1.decl),
            jsast::stmt_to_string(&expected2[0].1.decl)
        );
    }

    #[test]
    fn needed_enum_clone_lowerings_dedups_shared_interns_and_resolves_across_tables() {
        use std::sync::Arc;

        use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
        use crate::jir::summary::ItemSummary;

        let u32_ty = TypeId(1);
        let arr_ty = TypeId(2);
        let enum_a = TypeId(50);
        let enum_b = TypeId(51);

        let mut interns_a = Interns::new();
        interns_a.intern_type(mk_u32(u32_ty));
        interns_a.intern_type(mk_arr(arr_ty, u32_ty, 4));
        let desc_a = mk_int_tag_enum(
            &mut interns_a,
            enum_a,
            50,
            &[
                ("A0", &[("x", arr_ty)]),
                ("A1", &[("y", u32_ty)]),
                ("A2", &[]),
                ("A3", &[]),
                ("A4", &[]),
                ("A5", &[]),
                ("A6", &[]),
                ("A7", &[]),
                ("A8", &[]),
            ],
        );
        interns_a.intern_type(desc_a);
        let shared_a = Arc::new(interns_a);

        let mut interns_b = Interns::new();
        interns_b.intern_type(mk_u32(u32_ty));
        interns_b.intern_type(mk_arr(arr_ty, u32_ty, 4));
        let desc_b = mk_int_tag_enum(
            &mut interns_b,
            enum_b,
            51,
            &[
                ("B0", &[("a", enum_a)]),
                ("B1", &[("x", arr_ty)]),
                ("B2", &[]),
                ("B3", &[]),
                ("B4", &[]),
                ("B5", &[]),
                ("B6", &[]),
                ("B7", &[]),
                ("B8", &[]),
            ],
        );
        interns_b.intern_type(desc_b);
        let desc_a_in_b = mk_int_tag_enum(
            &mut interns_b,
            enum_a,
            50,
            &[
                ("A0", &[("x", arr_ty)]),
                ("A1", &[("y", u32_ty)]),
                ("A2", &[]),
                ("A3", &[]),
                ("A4", &[]),
                ("A5", &[]),
                ("A6", &[]),
                ("A7", &[]),
                ("A8", &[]),
            ],
        );
        interns_b.intern_type(desc_a_in_b);
        let shared_b = Arc::new(interns_b);

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut candidates: Vec<JsName> = Vec::new();
        for i in 0..16 {
            let name = JsName::new(format!("app$fn_a_{i}$h1"));
            let summary = ItemSummary::synthetic_available(name.clone(), None);
            table.insert(
                name.clone(),
                LinkItem {
                    name: name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: format!("app::fn_a_{i}"),
                    crate_name: "app".to_owned(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_summary_with_interns(summary, Arc::clone(&shared_a)),
                },
            );
            candidates.push(name);
        }
        let fn_b = JsName::new("app$fn_b$h2".to_owned());
        table.insert(
            fn_b.clone(),
            LinkItem {
                name: fn_b.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::fn_b".to_owned(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(fn_b.clone(), None),
                    shared_b,
                ),
            },
        );
        let extra = [fn_b];

        let nc = crate::lower::NestedClone::default();
        let helper_b = JsName::new(clone_helper_name(enum_b, nc, ClonePolicy::Speed));
        let helper_a = JsName::new(clone_helper_name(enum_a, nc, ClonePolicy::Speed));
        let referenced = BTreeSet::from([helper_b.clone()]);

        let lowered = needed_enum_clone_lowerings_for_table(
            &table,
            candidates.iter().chain(extra.iter()),
            &referenced,
            None,
            None,
            None,
            None,
            None,
        );
        let names: BTreeSet<JsName> = lowered.iter().map(|(n, _)| n.clone()).collect();
        assert_eq!(names, BTreeSet::from([helper_b, helper_a]));
    }

    #[test]
    fn uninit_with_plans_uses_typed_arrays_for_nonzero_primitive_arrays() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let arr_u8 = TypeId(4);
        let arr_u32 = TypeId(5);
        let arr_empty = TypeId(6);
        let arr_bool = TypeId(7);
        let plain_js = |id: TypeId, int: Option<(bool, IntWidth)>| JsFacts {
            int: int.map(|(signed, width)| mires_object::jir::types::IntFacts { signed, width }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: matches!(int, Some((false, IntWidth::W8))),
            fields: Vec::new(),
        };
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: plain_js(u8_ty, Some((false, IntWidth::W8))),
        });
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(u32_ty, Some((false, IntWidth::W32))),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: plain_js(bool_ty, None),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_u8,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 64,
            },
            layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(1).unwrap()),
            js: plain_js(arr_u8, None),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_u32,
            name: None,
            kind: TypeKind::Array {
                element: u32_ty,
                length: 16,
            },
            layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(arr_u32, None),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_empty,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 0,
            },
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: plain_js(arr_empty, None),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_bool,
            name: None,
            kind: TypeKind::Array {
                element: bool_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
            js: plain_js(arr_bool, None),
        });
        assert_eq!(
            jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_u8, None, None)),
            "new Uint8Array(64)"
        );
        assert_eq!(
            jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_u32, None, None)),
            "new Uint32Array(16)"
        );
        assert_eq!(
            jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_empty, None, None)),
            "new Array(0)"
        );
        assert_eq!(
            jsast::expr_to_string(&uninit_with_plans(&interns.types, arr_bool, None, None)),
            "new Array(4)"
        );
    }

    #[test]
    fn repr_u128_and_i128_discriminant_literals_and_resign_mask_preserve_high_bit() {
        let mut interns = Interns::new();
        let sym_a = interns.intern_str("A");
        let sym_b = interns.intern_str("B");
        let sym_c = interns.intern_str("C");

        let make_enum = |id: TypeId, def_hash: u64, signed: bool, discrs: [i128; 3]| {
            let variants = vec![
                VariantDescriptor {
                    name: sym_a,
                    fields: Vec::new(),
                    logical_discr: discrs[0],
                },
                VariantDescriptor {
                    name: sym_b,
                    fields: Vec::new(),
                    logical_discr: discrs[1],
                },
                VariantDescriptor {
                    name: sym_c,
                    fields: Vec::new(),
                    logical_discr: discrs[2],
                },
            ];
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: def_hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants,
                        tag_layout: EnumTagLayout::Direct(IntWidth::W128),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: Some(mires_object::jir::types::WireEnumRepr::Number {
                        width: IntWidth::W128,
                        signed,
                    }),
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        let u128_enum = TypeId(701);
        let i128_enum = TypeId(702);
        interns.intern_type(make_enum(
            u128_enum,
            701,
            false,
            [0, (1u128 << 127) as i128, u128::MAX as i128],
        ));
        interns.intern_type(make_enum(i128_enum, 702, true, [i128::MIN, -1, i128::MAX]));

        assert_eq!(
            jsast::expr_to_string(&discriminant_literal(
                &interns.types,
                u128_enum,
                0,
                IntRepr::BigInt
            )),
            "0n"
        );
        assert_eq!(
            jsast::expr_to_string(&discriminant_literal(
                &interns.types,
                u128_enum,
                1,
                IntRepr::BigInt
            )),
            "170141183460469231731687303715884105728n"
        );
        assert_eq!(
            jsast::expr_to_string(&discriminant_literal(
                &interns.types,
                u128_enum,
                2,
                IntRepr::BigInt
            )),
            "340282366920938463463374607431768211455n"
        );
        assert_eq!(
            jsast::expr_to_string(&discriminant_literal(
                &interns.types,
                i128_enum,
                0,
                IntRepr::BigInt
            )),
            "-170141183460469231731687303715884105728n"
        );
        assert_eq!(
            jsast::expr_to_string(&discriminant_literal(
                &interns.types,
                i128_enum,
                1,
                IntRepr::BigInt
            )),
            "-1n"
        );

        // `resign` masks high sign-extended bits for narrower widths.
        assert_eq!(resign(false, 64, (-1i128) as u128), u64::MAX as i128);
        assert_eq!(resign(true, 8, (-1i128) as u128), -1);
        assert_eq!(resign(false, 8, (-1i128) as u128), 255);
    }
}
