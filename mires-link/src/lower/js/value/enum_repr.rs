//! Enum tags, discriminants, niche decoding, and uniform `IntTag` shape helpers.

use std::collections::{BTreeMap, HashSet};

use mires_jsast::jsast::{self, BinOp, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldIdx, FieldKey, IntRepr, SpecializedEnumRepr, TypeId,
    TypeKind, TypeTable, VariantDescriptor, VariantIdx, WireEnumRepr,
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
/// [`SpecializedEnumRepr::NullNiche`], `$sn` for [`SpecializedEnumRepr::SentinelNiche`]).
pub fn niche_none_expr(table: &TypeTable, repr: EnumRepr) -> Option<Expr> {
    match repr {
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche { .. }) => Some(jsast::null()),
        EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche { .. }) => {
            sentinel_none_expr(table)
        }
        _ => None,
    }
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
            | SpecializedEnumRepr::SentinelNiche { none_variant, .. },
        ) => {
            if VariantIdx(variant) == none_variant {
                niche_none_expr(table, repr)?
            } else {
                return None;
            }
        }
        EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. }) => return None,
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
            | SpecializedEnumRepr::ErrBox { .. },
        ) => value,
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
    let variants = table.variants(peeled);
    let tag = tag_expr(repr, value);
    if matches!(
        repr,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { .. })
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
            SpecializedEnumRepr::NullNiche { .. } | SpecializedEnumRepr::SentinelNiche { .. },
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
        Some(EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
            fieldless: false,
        }))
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
