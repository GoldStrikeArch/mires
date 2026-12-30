//! Enum tags, discriminants, niche decoding, and uniform `IntTag` shape helpers.

use std::collections::{BTreeMap, HashSet};

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldIdx, FieldKey, IntRepr, PinnedBoundary,
    SpecializedEnumRepr, TaggedIntPayloadKind, TaggedIntRepr, TypeId, TypeKind, TypeTable,
    TypeofTag, TypeofUnionRepr, VariantDescriptor, VariantIdx, WireEnumRepr,
};

use super::classify::{field_key_name, is_uninhabited, key_name, kind, size_of};
use super::integers::{resign, signed_literal, wide_int_literal};

/// The key an enum object carries its variant name under (`value.rs:211`).
pub const TAG: &str = "TAG";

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

/// The name of one variant.
pub fn variant_name<'a>(interns: &'a Interns, variant: &VariantDescriptor) -> &'a str {
    interns
        .str(variant.name)
        .expect("invariant: variant name StrId must be interned")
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
    let Some(logical_discr) = table.logical_discriminant(peeled, VariantIdx(variant)) else {
        return jsast::num(0);
    };
    match table.enum_repr(peeled) {
        Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) => match width.int_repr() {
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

/// The private module-scope sentinel expression (`$sn`) for
/// [`SpecializedEnumRepr::SentinelNiche`].
pub fn sentinel_none_expr(table: &TypeTable) -> Option<Expr> {
    table.sentinel_none().map(jsast::id)
}

/// The private module-scope constructor expression (`$er`) for
/// [`SpecializedEnumRepr::ErrBox`].
pub fn err_box_ctor_expr(table: &TypeTable) -> Option<Expr> {
    table.err_box_ctor().map(jsast::id)
}

/// The JavaScript expression standing for the `none_variant` of a niche enum (`null` for
/// [`SpecializedEnumRepr::NullNiche`], `$sn` for [`SpecializedEnumRepr::SentinelNiche`], `0` for
/// [`SpecializedEnumRepr::ZeroNicheU32`]).
pub fn niche_none_expr(table: &TypeTable, repr: EnumRepr) -> Option<Expr> {
    match repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche { .. }) => Some(jsast::null()),
        EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche { .. }) => {
            sentinel_none_expr(table)
        }
        EnumRepr::Specialized(SpecializedEnumRepr::ZeroNicheU32 { .. }) => Some(jsast::num(0)),
        _ => None,
    }
}

/// Computes an exact non-negative 32-bit upper bound `u` (`0 <= expr <= u <= u32::MAX`) for a
/// pure JS numeric expression when provable from its syntactic structure.
fn expr_u32_upper_bound(expr: &Expr, depth: u8) -> Option<u32> {
    if depth >= 8 {
        return None;
    }
    match expr {
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
        {
            Some(*n as u32)
        }
        Expr::Binary(BinOp::UShr, _, r) => {
            if let Expr::Num(n) = r.as_ref() {
                if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 31.0 {
                    return Some(u32::MAX >> (*n as u32));
                }
            }
            Some(u32::MAX)
        }
        Expr::Binary(BinOp::BitAnd, l, r) => {
            let bl = expr_u32_upper_bound(l, depth + 1).filter(|&b| b <= i32::MAX as u32);
            let br = expr_u32_upper_bound(r, depth + 1).filter(|&b| b <= i32::MAX as u32);
            match (bl, br) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        Expr::Binary(BinOp::BitOr | BinOp::BitXor, l, r) => {
            let a = expr_u32_upper_bound(l, depth + 1).filter(|&b| b <= i32::MAX as u32)?;
            let b = expr_u32_upper_bound(r, depth + 1).filter(|&b| b <= i32::MAX as u32)?;
            Some(a | b)
        }
        Expr::Binary(BinOp::Shl, l, r) => {
            let a = expr_u32_upper_bound(l, depth + 1)?;
            let shift = match r.as_ref() {
                Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 31.0 => {
                    *n as u32
                }
                _ => return None,
            };
            let max_in = (i32::MAX as u32) >> shift;
            (a <= max_in).then_some(a << shift)
        }
        Expr::Binary(BinOp::Add, l, r) => {
            let a = expr_u32_upper_bound(l, depth + 1)?;
            let b = expr_u32_upper_bound(r, depth + 1)?;
            a.checked_add(b)
        }
        Expr::Binary(BinOp::Mul, l, r) => {
            let a = expr_u32_upper_bound(l, depth + 1)?;
            let b = expr_u32_upper_bound(r, depth + 1)?;
            a.checked_mul(b)
        }
        Expr::Cond(_, t, f) => {
            let a = expr_u32_upper_bound(t, depth + 1)?;
            let b = expr_u32_upper_bound(f, depth + 1)?;
            Some(a.max(b))
        }
        _ => None,
    }
}

/// Encodes one payload value of a [`TaggedIntRepr`] enum variant into its packed JS number
/// representation (constant-folding literal numeric/boolean payloads directly into a number).
pub(in crate::lower::js) fn tagged_int_encode_payload(
    ti: TaggedIntRepr,
    variant: VariantIdx,
    payload: Expr,
) -> Expr {
    tagged_int_encode_payload_bounded(ti, variant, payload, None)
}

/// Like [`tagged_int_encode_payload`], additionally accepting an optional proven upper bound
/// `max_payload` on a `U32` payload (e.g. `SmiU32` / range-bounded indices): whenever
/// `max_payload <= (i32::MAX as u32) >> shift`, `(payload << shift) | tag` is a non-negative Smi
/// bit-for-bit identical to `payload * stride + tag` with zero float64 multiply.
pub(in crate::lower::js) fn tagged_int_encode_payload_bounded(
    ti: TaggedIntRepr,
    variant: VariantIdx,
    payload: Expr,
    max_payload: Option<u32>,
) -> Expr {
    let tag = variant.as_u32();
    let shift = ti.shift();
    let stride = ti.stride();
    let Some(tv) = ti.variant(variant) else {
        return jsast::num(f64::from(tag));
    };
    let kind = tv.kind;
    if kind.is_unit() {
        return jsast::num(f64::from(tag));
    }
    match (kind, &payload) {
        (TaggedIntPayloadKind::Bool, Expr::Bool(b)) => {
            return jsast::num(f64::from(if *b { stride + tag } else { tag }));
        }
        (TaggedIntPayloadKind::U8, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 255.0 =>
        {
            return jsast::num(f64::from(((*n as u32) << shift) | tag));
        }
        (TaggedIntPayloadKind::I8, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= -128.0 && *n <= 127.0 =>
        {
            let u = ((*n as i32) as u32) & 0xff;
            return jsast::num(f64::from((u << shift) | tag));
        }
        (TaggedIntPayloadKind::U16, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 65535.0 =>
        {
            return jsast::num(f64::from(((*n as u32) << shift) | tag));
        }
        (TaggedIntPayloadKind::I16, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= -32768.0 && *n <= 32767.0 =>
        {
            let u = ((*n as i32) as u32) & 0xffff;
            return jsast::num(f64::from((u << shift) | tag));
        }
        (TaggedIntPayloadKind::Char, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(0x10_FFFFu32) =>
        {
            return jsast::num(f64::from(((*n as u32) << shift) | tag));
        }
        (TaggedIntPayloadKind::U32, Expr::Num(n))
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
        {
            let packed = (*n as u64) * u64::from(stride) + u64::from(tag);
            return jsast::num(packed as f64);
        }
        (TaggedIntPayloadKind::I32, Expr::Num(n))
            if n.is_finite()
                && n.fract() == 0.0
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(i32::MAX) =>
        {
            let u = (*n as i32) as u32;
            let packed = u64::from(u) * u64::from(stride) + u64::from(tag);
            return jsast::num(packed as f64);
        }
        _ => {}
    }

    let with_tag_or = |shifted: Expr| -> Expr {
        if tag == 0 {
            shifted
        } else {
            jsast::binary(BinOp::BitOr, shifted, jsast::num(f64::from(tag)))
        }
    };
    match kind {
        TaggedIntPayloadKind::Unit => jsast::num(f64::from(tag)),
        TaggedIntPayloadKind::Bool => jsast::cond(
            payload,
            jsast::num(f64::from(stride + tag)),
            jsast::num(f64::from(tag)),
        ),
        TaggedIntPayloadKind::U8 | TaggedIntPayloadKind::U16 | TaggedIntPayloadKind::Char => {
            with_tag_or(jsast::binary(
                BinOp::Shl,
                payload,
                jsast::num(f64::from(shift)),
            ))
        }
        TaggedIntPayloadKind::I8 => {
            let masked = jsast::binary(BinOp::BitAnd, payload, jsast::num(0xff));
            with_tag_or(jsast::binary(
                BinOp::Shl,
                masked,
                jsast::num(f64::from(shift)),
            ))
        }
        TaggedIntPayloadKind::I16 => {
            let masked = jsast::binary(BinOp::BitAnd, payload, jsast::num(0xffff));
            with_tag_or(jsast::binary(
                BinOp::Shl,
                masked,
                jsast::num(f64::from(shift)),
            ))
        }
        TaggedIntPayloadKind::U32 => {
            let smi_max = (i32::MAX as u32) >> shift;
            let fits_smi_shift = max_payload.is_some_and(|m| m <= smi_max)
                || expr_u32_upper_bound(&payload, 0).is_some_and(|ub| ub <= smi_max);
            if fits_smi_shift {
                with_tag_or(jsast::binary(
                    BinOp::Shl,
                    payload,
                    jsast::num(f64::from(shift)),
                ))
            } else {
                let scaled = jsast::binary(BinOp::Mul, payload, jsast::num(f64::from(stride)));
                if tag == 0 {
                    scaled
                } else {
                    jsast::binary(BinOp::Add, scaled, jsast::num(f64::from(tag)))
                }
            }
        }
        TaggedIntPayloadKind::I32 => {
            let scaled = jsast::binary(
                BinOp::Mul,
                jsast::u32_wrap(payload),
                jsast::num(f64::from(stride)),
            );
            if tag == 0 {
                scaled
            } else {
                jsast::binary(BinOp::Add, scaled, jsast::num(f64::from(tag)))
            }
        }
    }
}

/// Decodes the payload value of `variant` from a packed [`TaggedIntRepr`] JS number expression.
pub(in crate::lower::js) fn tagged_int_decode_payload(
    ti: TaggedIntRepr,
    variant: VariantIdx,
    value: Expr,
) -> Expr {
    tagged_int_decode_payload_bounded(ti, variant, value, None)
}

/// Like [`tagged_int_decode_payload`], additionally accepting an optional proven upper bound
/// `max_payload` on a `U32`/`I32` payload (e.g. `SmiU32` or niche-bounded indices): whenever
/// `max_payload * stride + mask <= u32::MAX` (or `value` is syntactically proven to lie in
/// `[0, u32::MAX]`), emits `value >>> shift` instead of `value * (1 / stride) >>> 0`, avoiding
/// float64 multiply in V8 while failing closed for full 32-bit payloads that can exceed `2^32 - 1`.
pub(in crate::lower::js) fn tagged_int_decode_payload_bounded(
    ti: TaggedIntRepr,
    variant: VariantIdx,
    value: Expr,
    max_payload: Option<u32>,
) -> Expr {
    let shift = ti.shift();
    let stride = ti.stride();
    let Some(tv) = ti.variant(variant) else {
        return jsast::undefined();
    };
    let kind = tv.kind;
    if kind.is_unit() {
        return jsast::undefined();
    }
    if let Expr::Num(n) = value {
        if n.is_finite() && n.fract() == 0.0 && (0.0..9_007_199_254_740_992.0).contains(&n) {
            let packed = n as u64;
            let shifted = packed >> shift;
            return match kind {
                TaggedIntPayloadKind::Unit => jsast::undefined(),
                TaggedIntPayloadKind::Bool => jsast::boolean(shifted != 0),
                TaggedIntPayloadKind::U8 => jsast::num(f64::from((shifted as u32) & 0xff)),
                TaggedIntPayloadKind::I8 => jsast::num(f64::from((shifted as u8) as i8)),
                TaggedIntPayloadKind::U16 => jsast::num(f64::from((shifted as u32) & 0xffff)),
                TaggedIntPayloadKind::I16 => jsast::num(f64::from((shifted as u16) as i16)),
                TaggedIntPayloadKind::Char | TaggedIntPayloadKind::U32 => {
                    jsast::num(f64::from(shifted as u32))
                }
                TaggedIntPayloadKind::I32 => jsast::num(f64::from((shifted as u32) as i32)),
            };
        }
    }
    let inv_stride = 1.0 / f64::from(stride);
    let packed_fits_u32 = max_payload.is_some_and(|m| {
        u64::from(m) * u64::from(stride) + u64::from(ti.mask()) <= u64::from(u32::MAX)
    }) || expr_u32_upper_bound(&value, 0).is_some();
    match kind {
        TaggedIntPayloadKind::Unit => jsast::undefined(),
        TaggedIntPayloadKind::Bool => jsast::binary(
            BinOp::StrictNe,
            jsast::binary(BinOp::UShr, value, jsast::num(f64::from(shift))),
            jsast::num(0),
        ),
        TaggedIntPayloadKind::U8 | TaggedIntPayloadKind::U16 | TaggedIntPayloadKind::Char => {
            jsast::binary(BinOp::UShr, value, jsast::num(f64::from(shift)))
        }
        TaggedIntPayloadKind::I8 => {
            let left = jsast::binary(BinOp::Shl, value, jsast::num(f64::from(24 - shift)));
            jsast::binary(BinOp::Shr, left, jsast::num(24))
        }
        TaggedIntPayloadKind::I16 => {
            let left = jsast::binary(BinOp::Shl, value, jsast::num(f64::from(16 - shift)));
            jsast::binary(BinOp::Shr, left, jsast::num(16))
        }
        // `tagged_int_encode_payload` packs both `U32` (`p * stride + tag`) and `I32`
        // (`(p >>> 0) * stride + tag`) as non-negative exact integers `< 2^36 < 2^53`.
        // When the packed value is proven to fit in `[0, u32::MAX]` (e.g. `SmiU32` with
        // `max_payload <= 0x7FFF_FFFF` at `shift == 1`), `value >>> shift` is exact with ZERO
        // float64 multiply. Otherwise fail closed to `value * (1 / stride) >>> 0` / `| 0`.
        TaggedIntPayloadKind::U32 => {
            if packed_fits_u32 {
                jsast::binary(BinOp::UShr, value, jsast::num(f64::from(shift)))
            } else {
                let scaled = jsast::binary(BinOp::Mul, value, jsast::num(inv_stride));
                jsast::u32_wrap(scaled)
            }
        }
        TaggedIntPayloadKind::I32 => {
            if packed_fits_u32 {
                jsast::binary(BinOp::UShr, value, jsast::num(f64::from(shift)))
            } else {
                let scaled = jsast::binary(BinOp::Mul, value, jsast::num(inv_stride));
                jsast::i32_wrap(scaled)
            }
        }
    }
}

/// Number of times [`typeof_tag_test_with_null`] references its value expression.
pub(in crate::lower::js) const fn typeof_tag_ref_count(
    active_has_null: bool,
    tag: TypeofTag,
) -> u32 {
    match tag {
        TypeofTag::Null | TypeofTag::Boolean | TypeofTag::Number | TypeofTag::String => 1,
        TypeofTag::Object => {
            if active_has_null {
                2
            } else {
                1
            }
        }
        TypeofTag::StringOrObject => {
            if active_has_null {
                3
            } else {
                2
            }
        }
    }
}

/// Emits a JS boolean predicate testing whether `value` (which MUST be a pure, repeatable
/// expression when [`typeof_tag_ref_count`] > 1) belongs to `tag`, assuming JS `null` is a
/// possible runtime value iff `active_has_null` is true.
pub(in crate::lower::js) fn typeof_tag_test_with_null(
    active_has_null: bool,
    tag: TypeofTag,
    value: Expr,
    negated: bool,
) -> Expr {
    let eq = if negated {
        BinOp::StrictNe
    } else {
        BinOp::StrictEq
    };
    let typeof_eq = |v: Expr, ty_name: &str, op: BinOp| {
        jsast::binary(op, jsast::unary(UnOp::TypeOf, v), jsast::string(ty_name))
    };
    match tag {
        TypeofTag::Null => jsast::binary(eq, value, jsast::null()),
        TypeofTag::Boolean => typeof_eq(value, "boolean", eq),
        TypeofTag::Number => typeof_eq(value, "number", eq),
        TypeofTag::String => typeof_eq(value, "string", eq),
        TypeofTag::Object => {
            if !active_has_null {
                typeof_eq(value, "object", eq)
            } else if !negated {
                jsast::binary(
                    BinOp::And,
                    typeof_eq(value.clone(), "object", BinOp::StrictEq),
                    jsast::binary(BinOp::StrictNe, value, jsast::null()),
                )
            } else {
                jsast::binary(
                    BinOp::Or,
                    typeof_eq(value.clone(), "object", BinOp::StrictNe),
                    jsast::binary(BinOp::StrictEq, value, jsast::null()),
                )
            }
        }
        TypeofTag::StringOrObject => {
            let is_str = typeof_eq(value.clone(), "string", eq);
            let is_obj =
                typeof_tag_test_with_null(active_has_null, TypeofTag::Object, value, negated);
            jsast::binary(if negated { BinOp::And } else { BinOp::Or }, is_str, is_obj)
        }
    }
}

/// Plans the minimum-reference JS boolean test for `variant(v) ∈ (matched_mask & active_mask)`
/// given that `variant(v)` is already known to be in `active_mask`.
///
/// Returns `(use_negated, tested_mask, active_has_null, ref_count)`.
pub(in crate::lower::js) fn typeof_subset_test_plan(
    repr: TypeofUnionRepr,
    active_mask: u8,
    matched_mask: u8,
) -> (bool, u8, bool, u32) {
    let matched = matched_mask & active_mask;
    let complement = active_mask & !matched;
    let variants = repr.variants();
    let active_has_null = variants
        .iter()
        .enumerate()
        .any(|(i, tv)| (active_mask & (1u8 << i)) != 0 && tv.tag == TypeofTag::Null);
    let mut pos_cost = 0u32;
    let mut neg_cost = 0u32;
    for (i, tv) in variants.iter().enumerate() {
        let bit = 1u8 << i;
        if (matched & bit) != 0 {
            pos_cost += typeof_tag_ref_count(active_has_null, tv.tag);
        } else if (complement & bit) != 0 {
            neg_cost += typeof_tag_ref_count(active_has_null, tv.tag);
        }
    }
    if pos_cost <= neg_cost {
        (false, matched, active_has_null, pos_cost)
    } else {
        (true, complement, active_has_null, neg_cost)
    }
}

/// Emits the minimum-reference JS boolean test for `variant(value) ∈ (matched_mask & active_mask)`.
pub(in crate::lower::js) fn typeof_subset_test(
    repr: TypeofUnionRepr,
    active_mask: u8,
    matched_mask: u8,
    value: Expr,
) -> Expr {
    let (use_negated, tested_mask, active_has_null, _) =
        typeof_subset_test_plan(repr, active_mask, matched_mask);
    let join = if use_negated { BinOp::And } else { BinOp::Or };
    let mut tests = repr
        .variants()
        .iter()
        .enumerate()
        .filter(|&(i, _)| (tested_mask & (1u8 << i)) != 0)
        .map(|(_, tv)| {
            typeof_tag_test_with_null(active_has_null, tv.tag, value.clone(), use_negated)
        });
    let Some(first) = tests.next() else {
        return jsast::boolean(use_negated);
    };
    tests.fold(first, |acc, t| jsast::binary(join, acc, t))
}

/// The tag of one variant: the value that distinguishes it from the enum's others
/// (`value.rs:386-405`). `None` when `ty` is not an enum.
pub fn variant_tag(table: &TypeTable, interns: &Interns, ty: TypeId, variant: u32) -> Option<Expr> {
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    Some(match repr {
        EnumRepr::Wire(WireEnumRepr::State)
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { .. }) => jsast::num(variant as f64),
        EnumRepr::Wire(WireEnumRepr::Number { .. }) => {
            discriminant_literal(table, peeled, variant, IntRepr::Number)
        }
        EnumRepr::Wire(WireEnumRepr::Tag { .. }) => {
            tag_literal(interns, table.variants(peeled).get(variant as usize)?)
        }
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { none_variant, .. }
            | SpecializedEnumRepr::SentinelNiche { none_variant, .. }
            | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
        ) => {
            if VariantIdx(variant) == none_variant {
                niche_none_expr(table, repr)?
            } else {
                return None;
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. }) => return None,
        EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu)) => {
            if tu.variant(VariantIdx(variant))?.tag == TypeofTag::Null {
                jsast::null()
            } else {
                return None;
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti)) => {
            ti.variant(VariantIdx(variant))?;
            jsast::num(f64::from(variant))
        }
    })
}

/// How an enum value's tag is reached: the value itself where it *is* the tag, its `TAG`
/// otherwise (`value.rs:406-411`).
pub fn tag_expr(repr: EnumRepr, value: Expr) -> Expr {
    match repr {
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
        | EnumRepr::Specialized(
            SpecializedEnumRepr::IntTag { fieldless: true }
            | SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. }
            | SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_),
        ) => value,
        EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti)) => {
            jsast::binary(BinOp::BitAnd, value, jsast::num(f64::from(ti.mask())))
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State)
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            jsast::member(value, TAG)
        }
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
    if matches!(repr, EnumRepr::Wire(WireEnumRepr::Number { .. })) {
        return Some(value);
    }
    if repr == EnumRepr::Wire(WireEnumRepr::State) {
        return Some(tag_expr(repr, value));
    }
    if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
        let none_expr = niche_none_expr(table, repr)?;
        return Some(jsast::cond(
            jsast::binary(BinOp::StrictEq, value, none_expr),
            discriminant_literal_for(table, peeled, none_variant.as_u32(), discr_ty, discr_repr),
            discriminant_literal_for(table, peeled, some_variant.as_u32(), discr_ty, discr_repr),
        ));
    }
    if let Some((ok_variant, _, err_variant, _)) = repr.err_box_variants() {
        let ctor = err_box_ctor_expr(table)?;
        return Some(jsast::cond(
            jsast::binary(BinOp::Instanceof, value, ctor),
            discriminant_literal_for(table, peeled, err_variant.as_u32(), discr_ty, discr_repr),
            discriminant_literal_for(table, peeled, ok_variant.as_u32(), discr_ty, discr_repr),
        ));
    }
    if let Some(tu) = repr.typeof_union() {
        let catch_all = tu.catch_all_variant();
        let mut active_mask: u8 = (1u8 << tu.len()) - 1;
        let mut checks: Vec<(VariantIdx, Expr)> = Vec::with_capacity(tu.len() - 1);
        for (idx, tv) in tu.variants().iter().enumerate() {
            let vi = VariantIdx(idx as u32);
            if vi == catch_all {
                continue;
            }
            let active_has_null = tu
                .variants()
                .iter()
                .enumerate()
                .any(|(j, t)| (active_mask & (1u8 << j)) != 0 && t.tag == TypeofTag::Null);
            checks.push((
                vi,
                typeof_tag_test_with_null(active_has_null, tv.tag, value.clone(), false),
            ));
            active_mask &= !(1u8 << idx);
        }
        let mut expr =
            discriminant_literal_for(table, peeled, catch_all.as_u32(), discr_ty, discr_repr);
        for (vi, cond) in checks.into_iter().rev() {
            let lit = discriminant_literal_for(table, peeled, vi.as_u32(), discr_ty, discr_repr);
            expr = jsast::cond(cond, lit, expr);
        }
        return Some(expr);
    }
    let tag = tag_expr(repr, value);
    discriminant_number_from_tag(table, interns, peeled, tag, discr_ty, discr_repr)
}

/// Converts an already-extracted JS enum `tag` expression (e.g. from a `VirtualTagged` slot) into
/// the Rust discriminant literal/number matching `discr_ty` and `discr_repr`.
pub fn discriminant_number_from_tag(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    tag: Expr,
    discr_ty: Option<TypeId>,
    discr_repr: IntRepr,
) -> Option<Expr> {
    let peeled = table.peeled(ty);
    let repr = table.enum_repr(peeled)?;
    let variants = table.variants(peeled);
    if matches!(
        repr,
        EnumRepr::Specialized(
            SpecializedEnumRepr::IntTag { .. } | SpecializedEnumRepr::TaggedInt(_)
        )
    ) && discr_repr == IntRepr::Number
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
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. },
        ) => {
            let (none_variant, some_variant, some_field) = repr.niche_variants()?;
            if VariantIdx(variant) == none_variant {
                niche_none_expr(table, repr)?
            } else if VariantIdx(variant) == some_variant {
                let target_field = table
                    .variants(peeled)
                    .get(some_variant.as_usize())
                    .and_then(|v| v.fields.get(some_field));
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
                        .nth(some_field.as_usize())
                        .map(|(_, v)| v)?
                }
            } else {
                return None;
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
            ok_variant,
            ok_field,
            err_variant,
            err_field,
        }) => {
            let target_field_idx = if VariantIdx(variant) == ok_variant {
                ok_field
            } else if VariantIdx(variant) == err_variant {
                err_field
            } else {
                return None;
            };
            let target_field = table
                .variants(peeled)
                .get(variant as usize)
                .and_then(|v| v.fields.get(target_field_idx));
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
                        .nth(target_field_idx.as_usize())
                        .map(|(_, v)| v)
                }
            })?;
            if VariantIdx(variant) == ok_variant {
                payload
            } else {
                let ctor = err_box_ctor_expr(table)?;
                jsast::new(ctor, vec![payload])
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu)) => {
            let tv = tu.variant(VariantIdx(variant))?;
            match tv.field_idx() {
                None => {
                    let mut pre: Vec<Expr> = fields
                        .into_iter()
                        .map(|(_, v)| v)
                        .filter(|e| !jsast::is_droppable(e))
                        .collect();
                    if pre.is_empty() {
                        jsast::null()
                    } else {
                        pre.push(jsast::null());
                        jsast::seq(pre)
                    }
                }
                Some(target_field_idx) => {
                    let target_field = table
                        .variants(peeled)
                        .get(variant as usize)
                        .and_then(|v| v.fields.get(target_field_idx));
                    let chosen_pos = target_field
                        .and_then(|field_desc| {
                            field_key_name(interns, field_desc.key)
                                .and_then(|target_key| {
                                    fields.iter().position(|(k, _)| k == &target_key)
                                })
                                .or_else(|| {
                                    if let FieldKey::Index(idx) = field_desc.key {
                                        let alt = format!("_{idx}");
                                        fields.iter().position(|(k, _)| k == &alt)
                                    } else {
                                        None
                                    }
                                })
                        })
                        .or_else(|| {
                            if fields.len() == 1 {
                                Some(0)
                            } else {
                                let idx = target_field_idx.as_usize();
                                (idx < fields.len()).then_some(idx)
                            }
                        })?;
                    let mut pre = Vec::new();
                    let mut payload = None;
                    for (pos, (_, expr)) in fields.into_iter().enumerate() {
                        if pos == chosen_pos {
                            payload = Some(expr);
                        } else if !jsast::is_droppable(&expr) {
                            pre.push(expr);
                        }
                    }
                    let payload = payload?;
                    if pre.is_empty() {
                        payload
                    } else {
                        pre.push(payload);
                        jsast::seq(pre)
                    }
                }
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti)) => {
            let vi = VariantIdx(variant);
            let tv = ti.variant(vi)?;
            match tv.field_idx() {
                None => {
                    let mut pre: Vec<Expr> = fields
                        .into_iter()
                        .map(|(_, v)| v)
                        .filter(|e| !jsast::is_droppable(e))
                        .collect();
                    let tag_lit = jsast::num(f64::from(variant));
                    if pre.is_empty() {
                        tag_lit
                    } else {
                        pre.push(tag_lit);
                        jsast::seq(pre)
                    }
                }
                Some(target_field_idx) => {
                    let target_field = table
                        .variants(peeled)
                        .get(variant as usize)
                        .and_then(|v| v.fields.get(target_field_idx));
                    let chosen_pos = target_field
                        .and_then(|field_desc| {
                            field_key_name(interns, field_desc.key)
                                .and_then(|target_key| {
                                    fields.iter().position(|(k, _)| k == &target_key)
                                })
                                .or_else(|| {
                                    if let FieldKey::Index(idx) = field_desc.key {
                                        let alt = format!("_{idx}");
                                        fields.iter().position(|(k, _)| k == &alt)
                                    } else {
                                        None
                                    }
                                })
                        })
                        .or_else(|| {
                            if fields.len() == 1 {
                                Some(0)
                            } else {
                                let idx = target_field_idx.as_usize();
                                (idx < fields.len()).then_some(idx)
                            }
                        })?;
                    let mut pre = Vec::new();
                    let mut payload = None;
                    for (pos, (_, expr)) in fields.into_iter().enumerate() {
                        if pos == chosen_pos {
                            payload = Some(expr);
                        } else if !jsast::is_droppable(&expr) {
                            pre.push(expr);
                        }
                    }
                    let encoded = tagged_int_encode_payload(ti, vi, payload?);
                    if pre.is_empty() {
                        encoded
                    } else {
                        pre.push(encoded);
                        jsast::seq(pre)
                    }
                }
            }
        }
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => {
            variant_tag(table, interns, peeled, variant)?
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State)
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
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

/// Maximum number of distinct non-ZST payload keys for a uniform monomorphic
/// `EnumRepr::IntTag { fieldless: false }` hidden class (`TAG` + up to 12 payload keys).
pub const UNIFORM_INT_TAG_MAX_KEYS: usize = 12;

/// Only consider compact shapes when the union contains more than this many payload keys.
pub const COMPACT_ENUM_MIN_UNION_KEYS: usize = 4;

/// Minimum variant count before a sparse positionally-packed enum switches from
/// [`IntTagShape::Uniform`] back to [`IntTagShape::CompactPerVariant`].
const SPARSE_COMPACT_MIN_VARIANTS: usize = 16;

/// Maximum number of variants for which [`IntTagShape::CompactPerVariant`] emits inline
/// per-variant overwrite switches in `overwrite.rs`.
pub const COMPACT_ENUM_MAX_INLINE_OVERWRITE_VARIANTS: usize = 32;

/// One variant's non-ZST payload keys for a [`IntTagShape::CompactPerVariant`] enum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactVariantLayout {
    /// Distinct non-ZST plain named payload keys in declaration order (excluding `TAG`).
    pub keys: Vec<(String, TypeId)>,
}

/// A common tag read can become megamorphic when it exceeds V8's polymorphic
/// inline cache. Padding also costs space on every allocation. Reserve it for
/// enums averaging at least two payload-bearing variants per stored layout.
fn prefer_uniform_dispatch(variants: &[CompactVariantLayout]) -> bool {
    const POLYMORPHIC_LIMIT: usize = 4;
    // Even with a tag-only layout we need two variants per remaining layout.
    if variants.len() <= 2 * POLYMORPHIC_LIMIT {
        return false;
    }
    let mut layouts = HashSet::new();
    let mut payloads = 0;
    for variant in variants {
        if !variant.keys.is_empty() {
            payloads += 1;
            // Compact objects create properties in declaration order.
            layouts.insert(
                variant
                    .keys
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            );
        }
    }
    // Unit variants contribute one tag-only layout and no payload reuse.
    let tag_only = usize::from(payloads < variants.len());
    layouts.len() + tag_only > POLYMORPHIC_LIMIT && layouts.len() <= payloads / 2
}

/// Object-shape layout strategy for an internal `EnumRepr::Specialized(IntTag { fieldless: false })`
/// multi-variant enum (`variants.len() >= 2`, `tag_key.is_none()`, valid plain named non-ZST keys,
/// none `"__proto__"` or `"TAG"`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntTagShape {
    /// Single monomorphic V8 Hidden Class `{ TAG, k0, k1, ... }` shared by all variants.
    /// Used for 2-variant enums (e.g. `Result`/`Option`), small `<= 4` union-key enums, and
    /// enums with shared payloads that would fan out into many shapes at dispatch.
    Uniform(Vec<String>),
    /// Compact per-variant V8 Hidden Classes `{ TAG, ...variant_k_keys }` (no placeholder fields
    /// from other variants). Avoids allocating unused slots in sparse payloads.
    CompactPerVariant {
        variants: Vec<CompactVariantLayout>,
        union_keys: Vec<String>,
    },
}

/// Classifies an internal `EnumRepr::IntTag { fieldless: false }` enum into either a single
/// monomorphic [`IntTagShape::Uniform`] shape or [`IntTagShape::CompactPerVariant`] shapes.
///
/// Shared across literal construction (`emit/ops.rs`, `constant.rs`, `emit/sentinel.rs`,
/// `value/product.rs`), fresh container allocation (`fresh_container_for_with_flat_plans`),
/// zero synthesis (`zero_value_at`), cloning (`clone.rs`, `clone_helpers.rs`), and in-place
/// overwrites (`overwrite.rs`) so every producer and consumer agrees on the exact object shape.
pub fn int_tag_shape(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
) -> Option<IntTagShape> {
    let desc = table.get(peeled_ty)?;
    if !matches!(
        table.enum_repr(peeled_ty),
        Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
            fieldless: false,
        }))
    ) || desc.tag_key().is_some()
        || desc.boundary() != PinnedBoundary::None
        || interns.export_schemas.contains_key(&peeled_ty)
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
    let mut compact_variants: Vec<CompactVariantLayout> = Vec::with_capacity(variants.len());
    let mut max_variant_fields = 0usize;
    for variant in variants {
        let mut v_keys: Vec<(String, TypeId)> = Vec::new();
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
            if v_keys.iter().any(|(existing, _)| existing == &key) {
                return None;
            }
            if !union_keys.contains(&key) {
                union_keys.push(key.clone());
            }
            v_keys.push((key, field.ty));
        }
        max_variant_fields = max_variant_fields.max(v_keys.len());
        compact_variants.push(CompactVariantLayout { keys: v_keys });
    }
    if union_keys.is_empty() {
        return None;
    }
    // Keys suffixed with `$f` come from `split_float_keys_on_int_tag_enums` to keep float fields
    // stably `Double` inside a uniform hidden class; do not let float isolation alone tip a
    // positionally packed enum back to `CompactPerVariant`.
    let non_float_split_keys = union_keys.iter().filter(|k| !k.ends_with("$f")).count();
    let total_payload_fields: usize = compact_variants.iter().map(|v| v.keys.len()).sum();
    // Large positionally-packed enums (`>= 16` variants, `>= 4` union keys) already share one V8
    // hidden class per arity under `CompactPerVariant`; when average occupancy across all variants
    // is below half of `max_variant_fields`, `Uniform` pads most small variants with unused `null`
    // slots and bloats live heap/GC.
    let large_sparse_packed = variants.len() >= SPARSE_COMPACT_MIN_VARIANTS
        && union_keys.len() >= COMPACT_ENUM_MIN_UNION_KEYS
        && max_variant_fields >= non_float_split_keys
        && total_payload_fields.saturating_mul(2)
            < variants.len().saturating_mul(max_variant_fields);
    let use_compact = large_sparse_packed
        || (variants.len() >= 3
            && union_keys.len() > COMPACT_ENUM_MIN_UNION_KEYS
            && (union_keys.len() > UNIFORM_INT_TAG_MAX_KEYS
                || (max_variant_fields < non_float_split_keys
                    && !prefer_uniform_dispatch(&compact_variants))));
    if use_compact {
        return Some(IntTagShape::CompactPerVariant {
            variants: compact_variants,
            union_keys,
        });
    }
    if union_keys.len() > UNIFORM_INT_TAG_MAX_KEYS {
        return None;
    }
    Some(IntTagShape::Uniform(union_keys))
}

/// Canonical non-ZST payload keys (in first-seen variant/field order, excluding `TAG`) for an
/// internal `EnumRepr::IntTag { fieldless: false }` enum using the single uniform monomorphic
/// hidden class (`IntTagShape::Uniform`). Returns `None` for non-`IntTag`, boundary, or
/// [`IntTagShape::CompactPerVariant`] enums.
pub fn uniform_int_tag_keys(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
) -> Option<Vec<String>> {
    match int_tag_shape(table, interns, peeled_ty)? {
        IntTagShape::Uniform(keys) => Some(keys),
        IntTagShape::CompactPerVariant { .. } => None,
    }
}

/// Whether every non-ZST field mapped to `key` across all variants of `peeled_ty` has peeled type
/// `TypeKind::Float(_)` (and at least one such field exists), meaning the JS property only ever
/// holds IEEE-754 numbers.
#[cfg(test)]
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

/// V8 hidden-class property representation bucket for pre-populated struct containers and
/// absent payload keys on uniform `IntTag` enums.
///
/// Using literal constants (`0`, `-0`, `false`, `""`, `null`) instead of `undefined` bakes the
/// exact V8 field representation (`Smi`, unboxed `Double`, `HeapObject`) straight into the object
/// boilerplate with zero `None -> HeapObject -> Tagged` hidden-class deprecations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PlaceholderKind {
    /// V8 `Smi` (`0`): `i8..=u32`, `isize/usize`, `char`, `IntTag { fieldless: true }`,
    /// `WireEnumRepr::Number` with `IntRepr::Number`.
    Smi,
    /// V8 unboxed `Double` (`-0`): `f16`/`f32`/`f64`/`f128` (or `Smi` + `Double` join).
    Double,
    /// V8 `HeapObject` boolean (`false`): `bool`.
    Bool,
    /// V8 `HeapObject` string (`""`): `str`, non-fat `&str`, `WireEnumRepr::Tag { fieldless: true }`.
    Str,
    /// V8 `HeapObject` (`null`): `BigInt` ints (`i64`/`u64`/`i128`/`u128`), non-ZST aggregates,
    /// non-ZST-pointee references/pointers, tagged/niche enums, or mixed `HeapObject` variants.
    HeapObj,
    /// Must remain `undefined`: ZSTs, `MaybeUninit`/transparent-union fields (whose clone/uninit
    /// checks test `!== undefined`), unions, host-boundary/opaque types, or keys mixing numeric
    /// (`Smi`/`Double`) and `HeapObject` representations across enum variants.
    Undefined,
}

impl PlaceholderKind {
    pub(super) fn to_expr(self) -> Expr {
        match self {
            Self::Smi => jsast::num(0),
            Self::Double => Expr::Num(-0.0),
            Self::Bool => jsast::boolean(false),
            Self::Str => jsast::string(""),
            Self::HeapObj => jsast::null(),
            Self::Undefined => jsast::undefined(),
        }
    }

    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Smi, Self::Double) | (Self::Double, Self::Smi) => Self::Double,
            (Self::Bool | Self::Str | Self::HeapObj, Self::Bool | Self::Str | Self::HeapObj) => {
                Self::HeapObj
            }
            _ => Self::Undefined,
        }
    }
}

fn typed_placeholder_kind_at(table: &TypeTable, ty: TypeId, depth: u8) -> PlaceholderKind {
    if depth >= 16 || table.is_zst(ty) || table.crosses_transparent_union(ty) {
        return PlaceholderKind::Undefined;
    }
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return PlaceholderKind::Undefined;
    };
    if desc.layout.is_zst() || desc.boundary() != PinnedBoundary::None {
        return PlaceholderKind::Undefined;
    }
    match &desc.kind {
        TypeKind::Bool => PlaceholderKind::Bool,
        TypeKind::Char => PlaceholderKind::Smi,
        TypeKind::Float(_) => PlaceholderKind::Double,
        TypeKind::Integer { width, .. } => match width.int_repr() {
            IntRepr::Number => PlaceholderKind::Smi,
            IntRepr::BigInt => PlaceholderKind::HeapObj,
        },
        TypeKind::Str => PlaceholderKind::Str,
        TypeKind::Pattern(base) => typed_placeholder_kind_at(table, *base, depth + 1),
        TypeKind::Reference { pointee, .. } => {
            if super::classify::is_const_str_ptr(table, peeled) {
                PlaceholderKind::Str
            } else if table.is_zst(*pointee) {
                PlaceholderKind::Undefined
            } else {
                PlaceholderKind::HeapObj
            }
        }
        TypeKind::RawPointer { pointee, .. } => {
            if table.is_zst(*pointee) {
                PlaceholderKind::Undefined
            } else {
                PlaceholderKind::HeapObj
            }
        }
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. } => PlaceholderKind::HeapObj,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => PlaceholderKind::HeapObj,
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => match table.enum_repr(peeled) {
            Some(EnumRepr::Wire(WireEnumRepr::Number { width, .. })) => match width.int_repr() {
                IntRepr::Number => PlaceholderKind::Smi,
                IntRepr::BigInt => PlaceholderKind::HeapObj,
            },
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::IntTag { fieldless: true }
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::TaggedInt(_),
            )) => PlaceholderKind::Smi,
            Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true })) => PlaceholderKind::Str,
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State)
                | EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { fieldless: false }
                    | SpecializedEnumRepr::NullNiche { .. }
                    | SpecializedEnumRepr::SentinelNiche { .. },
                ),
            ) => PlaceholderKind::HeapObj,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                ..
            })) => variants
                .get(ok_variant)
                .and_then(|v| v.fields.get(ok_field))
                .map_or(PlaceholderKind::Undefined, |f| {
                    typed_placeholder_kind_at(table, f.ty, depth + 1)
                }),
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => {
                let mut joined: Option<PlaceholderKind> = None;
                for (vi, tv) in tu.variants().iter().enumerate() {
                    let k = match tv.tag {
                        TypeofTag::Null | TypeofTag::Object | TypeofTag::StringOrObject => {
                            PlaceholderKind::HeapObj
                        }
                        TypeofTag::Boolean => PlaceholderKind::Bool,
                        TypeofTag::String => PlaceholderKind::Str,
                        TypeofTag::Number => tv
                            .field_idx()
                            .and_then(|fi| {
                                variants
                                    .get(VariantIdx(vi as u32))
                                    .and_then(|v| v.fields.get(fi))
                            })
                            .map_or(PlaceholderKind::Double, |f| {
                                typed_placeholder_kind_at(table, f.ty, depth + 1)
                            }),
                    };
                    joined = Some(match joined {
                        None => k,
                        Some(prev) => prev.join(k),
                    });
                }
                joined.unwrap_or(PlaceholderKind::Undefined)
            }
            None => PlaceholderKind::Undefined,
        },
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Never
        | TypeKind::Slice(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Foreign(_) => PlaceholderKind::Undefined,
    }
}

/// Typed V8-hygienic placeholder expression for one struct or compact-enum field of type `ty`.
pub(in crate::lower::js) fn typed_placeholder_expr(table: &TypeTable, ty: TypeId) -> Expr {
    typed_placeholder_kind_at(table, ty, 0).to_expr()
}

/// Whether a field of type `ty` may hold a GC-managed JavaScript heap reference (object, array,
/// closure, string, BigInt, or opaque/untyped value) that should be cleared when an in-place
/// overwrite switches away from the owning variant.
pub(in crate::lower::js) fn placeholder_may_hold_gc_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        typed_placeholder_kind_at(table, ty, 0),
        PlaceholderKind::HeapObj | PlaceholderKind::Str | PlaceholderKind::Undefined
    )
}

/// Padding literal for an absent payload key on a uniform `EnumRepr::IntTag { fieldless: false }`
/// object: emits the joined V8-compatible literal (`0` for Smi ints/chars/fieldless IntTag, `-0`
/// for floats or int+float mixes, `false` for bool, `""` for strings, `null` for objects/refs/
/// niche/BigInt, `undefined` only for genuinely polymorphic or `MaybeUninit`/union keys) so every
/// variant shares one monomorphic V8 hidden class with zero representation deprecations.
pub fn uniform_int_tag_pad_expr(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    key: &str,
) -> Expr {
    let Some(desc) = table.get(peeled_ty) else {
        return jsast::undefined();
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return jsast::undefined();
    };
    let mut joined: Option<PlaceholderKind> = None;
    for variant in variants {
        for field in &variant.fields {
            if table.is_zst(field.ty) || matches!(field.key, FieldKey::Transparent) {
                continue;
            }
            if key_name(interns, field.key).as_deref() != Some(key) {
                continue;
            }
            let k = typed_placeholder_kind_at(table, field.ty, 0);
            joined = Some(match joined {
                None => k,
                Some(prev) => prev.join(k),
            });
            if joined == Some(PlaceholderKind::Undefined) {
                return jsast::undefined();
            }
        }
    }
    joined.map_or_else(jsast::undefined, PlaceholderKind::to_expr)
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

fn is_zst_variant_field_key(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    variant_idx: usize,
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
    let Some(variant) = variants.get(VariantIdx(variant_idx as u32)) else {
        return false;
    };
    variant
        .fields
        .iter()
        .any(|field| table.is_zst(field.ty) && key_name(interns, field.key).as_deref() == Some(key))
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
/// `{ TAG: n, ... }` to either:
/// - `[TAG, ...union_keys]` for [`IntTagShape::Uniform`] enums (padding absent payload keys with
///   V8-compatible placeholders and dropping pure ZST-only field keys), or
/// - `[TAG, ...variant_keys]` for [`IntTagShape::CompactPerVariant`] enums (keeping only that
///   variant's own non-ZST keys in canonical declaration order and dropping pure ZST field keys).
///
/// Never reorders side-effectful or aliased-read expressions.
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
    let Expr::Num(tag_num) = *tag_val else {
        return Expr::Object(entries);
    };
    if tag_key != TAG {
        return Expr::Object(entries);
    }
    let Some(shape) = int_tag_shape(table, interns, peeled_ty) else {
        return Expr::Object(entries);
    };
    match shape {
        IntTagShape::Uniform(union_keys) => {
            if entries.len() == 1 + union_keys.len()
                && entries[1..]
                    .iter()
                    .zip(&union_keys)
                    .all(|((k, _), uk)| k.as_str() == uk.as_str())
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
                let Some(pos) = union_keys.iter().position(|uk| uk.as_str() == k.as_str()) else {
                    if jsast::is_droppable(v)
                        && is_zst_enum_field_key(table, interns, peeled_ty, k.as_str())
                    {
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
            let mut by_key: BTreeMap<jsast::PropKey, Expr> = iter.collect();
            let mut padded = Vec::with_capacity(1 + union_keys.len());
            padded.push(tag_entry);
            for uk in union_keys {
                let val = by_key
                    .remove(uk.as_str())
                    .unwrap_or_else(|| uniform_int_tag_pad_expr(table, interns, peeled_ty, &uk));
                padded.push((jsast::PropKey::from_raw(uk), val));
            }
            Expr::Object(padded)
        }
        IntTagShape::CompactPerVariant { variants, .. } => {
            if !tag_num.is_finite() || tag_num < 0.0 || tag_num.fract() != 0.0 {
                return Expr::Object(entries);
            }
            let vi = tag_num as usize;
            let Some(v_layout) = variants.get(vi) else {
                return Expr::Object(entries);
            };
            if entries.len() == 1 + v_layout.keys.len()
                && entries[1..]
                    .iter()
                    .zip(&v_layout.keys)
                    .all(|((k, _), (vk, _))| k.as_str() == vk.as_str())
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
                let Some(pos) = v_layout
                    .keys
                    .iter()
                    .position(|(vk, _)| vk.as_str() == k.as_str())
                else {
                    if jsast::is_droppable(v)
                        && is_zst_variant_field_key(table, interns, peeled_ty, vi, k.as_str())
                    {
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
            let mut by_key: BTreeMap<jsast::PropKey, Expr> = iter.collect();
            let mut normalized = Vec::with_capacity(1 + v_layout.keys.len());
            normalized.push(tag_entry);
            for (vk, fty) in &v_layout.keys {
                let val = by_key
                    .remove(vk.as_str())
                    .unwrap_or_else(|| typed_placeholder_expr(table, *fty));
                normalized.push((jsast::PropKey::from_raw(vk.clone()), val));
            }
            Expr::Object(normalized)
        }
    }
}

/// The variant an all-zero enum value holds: the one whose direct tag is zero, or under a niche
/// the variant the bit pattern `0` names ([`niche_variant`]).
pub(super) fn zero_variant(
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
        .find(|index| VariantIdx(*index as u32) != niche.untagged_variant && present(*index))?;
    let end = (0..variants.len())
        .rev()
        .find(|index| VariantIdx(*index as u32) != niche.untagged_variant && present(*index))?;
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let mut out = Vec::new();
    for index in start..=end {
        if VariantIdx(index as u32) == niche.untagged_variant || !present(index) {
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
        .find(|index| VariantIdx(*index as u32) != niche.untagged_variant && present(*index))
    else {
        return niche.untagged_variant.as_u32();
    };
    let Some(end) = (0..variants.len())
        .rev()
        .find(|index| VariantIdx(*index as u32) != niche.untagged_variant && present(*index))
    else {
        return niche.untagged_variant.as_u32();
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
        if VariantIdx(variant as u32) != niche.untagged_variant && present(variant as usize) {
            return variant as u32;
        }
    }
    niche.untagged_variant.as_u32()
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
    let mut step_fields = StepFields::Fields(
        variants
            .get(niche.untagged_variant.as_usize())?
            .fields
            .as_slice(),
    );
    let mut ty = None;
    for step in &niche.niche_field {
        // Follow the unpeeled field chain (`niche_facts` records rustc's unpeeled field indices,
        // including transparent wrappers like `NonZero<T>`, single-inhabited-variant enums, array
        // elements, and `ty::Pat` single-field steps).
        let next_ty = match step_fields {
            StepFields::Single(base) => {
                if *step != FieldIdx(0) {
                    return None;
                }
                base
            }
            StepFields::Array(element, length) => {
                if u64::from(step.as_u32()) >= length {
                    return None;
                }
                element
            }
            StepFields::Fields(fields) => fields.get(step.as_usize())?.ty,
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
                            .get(inner_niche.untagged_variant)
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
            _ => StepFields::Fields(descriptor.js.positional_fields()),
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
        }) => niche_width_at(table, inner_variants.as_slice(), inner_niche, depth + 1),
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
mod tagged_int_bounded_tests {
    use super::*;
    use mires_object::jir::types::TaggedIntVariant;

    #[test]
    fn tagged_int_decode_and_encode_use_shifts_for_bounded_u32_and_fail_closed_for_full_u32() {
        let ti = TaggedIntRepr::try_new(&[
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
            TaggedIntVariant::payload(TaggedIntPayloadKind::U32, FieldIdx(0)).unwrap(),
        ])
        .unwrap();

        // Full 32-bit unbounded `U32` MUST fail closed to `x * 0.5 >>> 0`.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload(
                ti,
                VariantIdx(1),
                jsast::id("x")
            )),
            "x * 0.5 >>> 0"
        );
        // `max_payload <= 0x7FFF_FFFF` (SmiU32 at shift = 1) uses `x >>> 1` without float multiply.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload_bounded(
                ti,
                VariantIdx(1),
                jsast::id("x"),
                Some(0x7FFF_FFFF),
            )),
            "x >>> 1"
        );
        // `max_payload == 0x8000_0000` can overflow 32 bits when multiplied by 2 -> fail closed!
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload_bounded(
                ti,
                VariantIdx(1),
                jsast::id("x"),
                Some(0x8000_0000),
            )),
            "x * 0.5 >>> 0"
        );
        // Syntactically u32-bounded packed expressions (`x >>> 0`, `x & 0xffff`) use `>>> 1`.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload(
                ti,
                VariantIdx(1),
                jsast::binary(BinOp::UShr, jsast::id("x"), jsast::num(0.0)),
            )),
            "x >>> 0 >>> 1"
        );
        // Constant literal packed values fold directly to integer constants.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload(
                ti,
                VariantIdx(1),
                jsast::num(85.0),
            )),
            "42"
        );
        assert_eq!(
            jsast::expr_to_string(&tagged_int_decode_payload(
                ti,
                VariantIdx(1),
                jsast::num(f64::from(u32::MAX) * 2.0 + 1.0),
            )),
            "4294967295"
        );
        // Bounded encode (`max_payload <= 0x3FFF_FFFF` at shift=1) uses Smi `(p << 1) | 1`.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_encode_payload_bounded(
                ti,
                VariantIdx(1),
                jsast::id("p"),
                Some(0x3FFF_FFFF),
            )),
            "p << 1 | 1"
        );
        // `0x4000_0000 << 1` would be negative in JS -> fails closed to `p * 2 + 1`.
        assert_eq!(
            jsast::expr_to_string(&tagged_int_encode_payload_bounded(
                ti,
                VariantIdx(1),
                jsast::id("p"),
                Some(0x4000_0000),
            )),
            "p * 2 + 1"
        );
    }
}

#[cfg(test)]
mod int_tag_shape_sparsity_tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        EnumMeta, FieldDescriptor, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        TypeDescriptor,
    };
    use std::num::NonZeroU64;

    fn mk_u32(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(id)
            },
        }
    }

    fn mk_positional_int_tag_enum(
        interns: &mut Interns,
        id: TypeId,
        hash: u64,
        arities: &[usize],
        field_ty: TypeId,
    ) -> TypeDescriptor {
        let variants: Vec<VariantDescriptor> = arities
            .iter()
            .enumerate()
            .map(|(vi, &arity)| {
                let fields: Vec<FieldDescriptor> = (0..arity)
                    .map(|fi| FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str(&format!("_{fi}"))),
                        ty: field_ty,
                        offset: 4 + (fi * 4) as u64,
                    })
                    .collect();
                VariantDescriptor {
                    name: interns.intern_str(&format!("V{vi}")),
                    fields: IndexVec::from(fields),
                    logical_discr: vi as i128,
                }
            })
            .collect();
        interns
            .types
            .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(variants),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(20, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        }
    }

    #[test]
    fn large_sparse_positional_enum_uses_compact_while_small_and_dense_stay_uniform() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(1);
        interns.intern_type(mk_u32(u32_ty));

        // 16-variant sparse positional enum: 15 1-field variants + 1 4-field variant
        // (total 19 payload fields -> avg 1.19 < 2.0 = half of 4) => `CompactPerVariant`.
        let sparse_large = TypeId(10);
        let mut sparse_arities = vec![1; 15];
        sparse_arities.push(4);
        let d_sparse =
            mk_positional_int_tag_enum(&mut interns, sparse_large, 100, &sparse_arities, u32_ty);
        interns.intern_type(d_sparse);
        assert!(
            matches!(
                int_tag_shape(&interns.types, &interns, sparse_large),
                Some(IntTagShape::CompactPerVariant {
                    ref variants,
                    ref union_keys,
                }) if variants.len() == 16 && union_keys.len() == 4
            ),
            "16+ variant sparse positional enum must pick CompactPerVariant"
        );
        assert_eq!(
            uniform_int_tag_keys(&interns.types, &interns, sparse_large),
            None
        );

        // Small 8-variant positional enum (7 1-field + 1 4-field) keeps `Uniform`.
        let sparse_small = TypeId(11);
        let small_arities = [1, 1, 1, 1, 1, 1, 1, 4];
        let d_small =
            mk_positional_int_tag_enum(&mut interns, sparse_small, 101, &small_arities, u32_ty);
        interns.intern_type(d_small);
        assert_eq!(
            int_tag_shape(&interns.types, &interns, sparse_small),
            Some(IntTagShape::Uniform(vec![
                "_0".to_owned(),
                "_1".to_owned(),
                "_2".to_owned(),
                "_3".to_owned(),
            ])),
            "small (< 16 variants) positional enum must stay Uniform"
        );

        // Dense 16-variant positional enum (4 each of 1, 2, 3, 4 fields -> avg 2.5 >= 2.0)
        // keeps `Uniform`.
        let dense_large = TypeId(12);
        let dense_arities = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let d_dense =
            mk_positional_int_tag_enum(&mut interns, dense_large, 102, &dense_arities, u32_ty);
        interns.intern_type(d_dense);
        assert_eq!(
            int_tag_shape(&interns.types, &interns, dense_large),
            Some(IntTagShape::Uniform(vec![
                "_0".to_owned(),
                "_1".to_owned(),
                "_2".to_owned(),
                "_3".to_owned(),
            ])),
            "dense 16+ variant positional enum must stay Uniform"
        );
    }
}
