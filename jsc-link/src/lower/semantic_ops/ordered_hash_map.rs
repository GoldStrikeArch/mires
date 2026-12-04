//! Native JS lowering for ordered hash collections:
//! - `hashlink::linked_hash_map::LinkedHashMap<K, V, DefaultHashBuilder>` -> JS `Map` (`pk -> [orig_k, v]`)
//! - `indexmap::map::IndexMap<K, V, RandomState>` -> `{ m: new Map(), a: [] }` (`pk -> idx`, `a[idx] = [orig_k, v]`)
//! - `indexmap::set::IndexSet<T, RandomState>` -> `{ m: new Map(), a: [] }` (`pk -> idx`, `a[idx] = orig_k`)
//! - Borrowed and owning iterators (`Iter`, `Keys`, `Values`, `IntoIter`) using `{ a, i, e }`
//! - Disjoint-domain structural-`Eq` enum keys (`RepresentationCandidate::StructuralEqEnum`, e.g.
//!   `yaml_rust2::Yaml`) mapping primary primitive/string variants directly onto JS `Map`'s disjoint
//!   runtime domains, fieldless variants onto `null` + module-scope `Symbol()` constants, secondary
//!   primitive variants onto lazy side `Map`s (`m.$sN`), and complex/recursive variants onto a lazy
//!   side bucket (`m.$c`) scanning via the monomorphic Rust `<K as PartialEq>::eq` item.

use std::collections::BTreeSet;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{
    AllocatorIdentity, EnumRepr, FieldKey, NominalAbi, NominalForm, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt, SwitchCase, UnOp};
use crate::ptr;

use super::map::{
    check_usize_return, check_usize_ty, clone_native_str_expr, native_vec_string_field, none_expr,
    none_expr_for, option_layout, option_layout_for, size_hint_layout, some_expr, some_expr_for,
    value_drop_is_trivially_nonthrowing, BaselineStringLayout, CollectionRewrite,
    ExpectedOptionPayload, HASH_MAX_ITEMS_32,
};
use super::{
    is_shared_str, is_trivial_clone_primitive, slot_type, type_get, unsigned_bits, LowerCx,
    SemanticDecline, SignatureSlot,
};

/// Monomorphic Rust helper items and module-scope `Symbol()` bindings resolved by
/// `plan::native_types` for one committed `LinkedHashMap`, `IndexMap`, or `IndexSet` type.
#[derive(Clone, Debug, Default)]
pub(crate) struct OrderedMapHelpers {
    /// `<K as PartialEq>::eq(&K, &K) -> bool`, required when `K` is a `StructuralEqEnum` with
    /// complex/recursive variants.
    pub key_eq: Option<JsName>,
    /// `<K as Clone>::clone(&K) -> K`, required when `Clone` is reachable and `K` is not a direct
    /// copy primitive or native `String`.
    pub key_clone: Option<JsName>,
    /// `<V as Clone>::clone(&V) -> V`, required when `Clone` is reachable on a map and `V` is not
    /// a direct copy primitive or native `String`.
    pub val_clone: Option<JsName>,
    /// `DropGlue(K)`, required when dropping `K` is not trivially nonthrowing.
    pub key_drop: Option<JsName>,
    /// `DropGlue(V)`, required when dropping `V` is not trivially nonthrowing.
    pub val_drop: Option<JsName>,
    /// Module-scope `const <name> = Symbol();` names for fieldless variants of a `StructuralEqEnum`
    /// key beyond the first (`null`) variant.
    pub symbol_names: Vec<JsName>,
    /// Module-scope `const <name> = Symbol();` keys for lazy side `Map` properties on `map_expr`
    /// (immune to `Object.prototype` / `Map.prototype` string-property pollution).
    pub side_symbols: Vec<JsName>,
    /// Module-scope `const <name> = Symbol();` key for the lazy complex-key bucket array on
    /// `map_expr` (immune to `Object.prototype` / `Map.prototype` string-property pollution).
    pub complex_symbol: Option<JsName>,
}

/// Up-front key analysis returned to `plan::native_types` so it can resolve `K::eq` and allocate
/// module-scope `Symbol()` bindings before lowering individual bodies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OrderedKeyRequirements {
    pub needs_key_eq: bool,
    pub symbol_count: usize,
    pub side_symbol_count: usize,
    pub needs_complex_symbol: bool,
}

/// Supported operations on `hashlink::linked_hash_map::LinkedHashMap<K, V, DefaultHashBuilder>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LinkedMapOp {
    New,
    WithCapacity,
    Len,
    IsEmpty,
    Clear,
    Insert,
    Replace,
    Get,
    GetMut,
    GetKeyValue,
    ContainsKey,
    Remove,
    RemoveEntry,
    Front,
    Back,
    PopFront,
    PopBack,
    ToBack,
    Reserve,
    ShrinkToFit,
    Iter,
    Keys,
    Values,
    IntoIter,
    Clone,
    Drop,
}

/// Supported operations on `indexmap::map::IndexMap<K, V, RandomState>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IndexMapOp {
    New,
    WithCapacity,
    Len,
    IsEmpty,
    Clear,
    Insert,
    InsertFull,
    Get,
    GetMut,
    GetKeyValue,
    GetKeyValueMut,
    GetFull,
    GetFullMut,
    GetIndex,
    GetIndexMut,
    GetIndexOf,
    ContainsKey,
    SwapRemove,
    SwapRemoveEntry,
    SwapRemoveFull,
    SwapRemoveIndex,
    ShiftRemove,
    ShiftRemoveEntry,
    ShiftRemoveFull,
    ShiftRemoveIndex,
    Pop,
    First,
    FirstMut,
    Last,
    LastMut,
    Reserve,
    ShrinkToFit,
    ShrinkTo,
    Iter,
    Keys,
    Values,
    IntoIter,
    Clone,
    Drop,
}

/// Supported operations on `indexmap::set::IndexSet<T, RandomState>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum IndexSetOp {
    New,
    WithCapacity,
    Len,
    IsEmpty,
    Clear,
    Insert,
    InsertFull,
    Contains,
    Get,
    GetFull,
    GetIndex,
    GetIndexOf,
    SwapRemove,
    SwapRemoveFull,
    SwapRemoveIndex,
    ShiftRemove,
    ShiftRemoveFull,
    ShiftRemoveIndex,
    SwapTake,
    ShiftTake,
    Pop,
    First,
    Last,
    Reserve,
    ShrinkToFit,
    ShrinkTo,
    Iter,
    IntoIter,
    Clone,
    Drop,
}

/// Iterator family for `LinkedHashMap`, `IndexMap`, and `IndexSet`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OrderedIterKind {
    MapIter,
    MapKeys,
    MapValues,
    MapIntoIter,
    SetIter,
    SetIntoIter,
}

/// Supported trait methods on `LinkedHashMap` / `IndexMap` / `IndexSet` iterators.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OrderedIterOp {
    Next,
    NextBack,
    SizeHint,
    Len,
    Count,
    Nth,
    NthBack,
    Clone,
    Default,
    Drop,
}

// ---------------------------------------------------------------------------
// Disjoint-domain key planning
// ---------------------------------------------------------------------------

enum StringFieldLowering {
    NativeString,
    NativeVecString(String),
    BaselineString(BaselineStringLayout),
    DirectStr,
    FatStr,
}

enum EnumPrimLowering {
    Direct,
    String(StringFieldLowering),
}

enum VariantDomain {
    /// First fieldless variant -> JS `null`.
    Null,
    /// Subsequent fieldless variant -> unique module-scope `Symbol()` binding `symbol_names[idx]`.
    Symbol(usize),
    /// Primary single-field primitive/string variant mapped directly onto JS `Map`'s disjoint
    /// runtime domain (`string` / `bigint` / `number` / `boolean`).
    DirectPrim {
        field_name: Option<String>,
        prim: EnumPrimLowering,
    },
    /// Secondary single-field primitive/string variant mapped through a lazy side `Map` (`m.$sN`).
    SideMap {
        slot: usize,
        field_name: Option<String>,
        prim: EnumPrimLowering,
    },
    /// Complex/recursive/multi-field variant mapped through lazy side bucket `m.$c` via `K::eq`.
    Complex,
}

enum EnumKeyShape {
    Tagged {
        repr: EnumRepr,
        variants: Vec<(u32, VariantDomain)>,
    },
    Niche {
        none_expr: Expr,
        some_domain: VariantDomain,
    },
}

struct StructuralEnumKeyPlan {
    k_ty: TypeId,
    k_indirect: bool,
    shape: EnumKeyShape,
    side_slots: usize,
    has_complex: bool,
    symbol_count: usize,
}

enum OrderedKeyPlan {
    Primitive {
        /// True when `K` is `bool`, `char`, `<= 64`-bit int, or a fieldless `StructuralEqEnum`
        /// represented as a JS primitive (`Number` / `Tag { fieldless: true }` / `IntTag { fieldless: true }`).
        k_ty: TypeId,
    },
    StrRef {
        fat_str: bool,
    },
    OwnedString {
        k_ty: TypeId,
        lowering: StringFieldLowering,
    },
    StructuralEnum(StructuralEnumKeyPlan),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrimDomain {
    String,
    BigInt,
    Number,
    Bool,
}

fn classify_string_field_lowering(
    table: &TypeTable,
    interns: &Interns,
    field_desc: &TypeDescriptor,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    fat_str: bool,
) -> Option<StringFieldLowering> {
    if matches!(
        field_desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if table.get(table.peeled(pointee)).is_some_and(|p| p.kind == TypeKind::Str)
    ) {
        return Some(if fat_str {
            StringFieldLowering::FatStr
        } else {
            StringFieldLowering::DirectStr
        });
    }
    if field_desc.meta.candidate == RepresentationCandidate::String
        && field_desc.meta.allocator == AllocatorIdentity::Global
        && !field_desc.layout.has_own_drop
    {
        if native_string_enabled {
            return Some(StringFieldLowering::NativeString);
        }
        if native_vec_enabled {
            let vec_key = native_vec_string_field(table, interns, field_desc.id)?;
            return Some(StringFieldLowering::NativeVecString(vec_key));
        }
        let layout = BaselineStringLayout::of(table, interns, field_desc.id)?;
        return Some(StringFieldLowering::BaselineString(layout));
    }
    None
}

fn classify_enum_payload_prim(
    table: &TypeTable,
    interns: &Interns,
    field_ty: TypeId,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    fat_str: bool,
) -> Option<(PrimDomain, EnumPrimLowering)> {
    let raw_desc = table.get(field_ty)?;
    if raw_desc.js.crosses_transparent_union || !raw_desc.layout.sized || raw_desc.layout.zst {
        return None;
    }
    let peeled = table.peeled(field_ty);
    let desc = table.get(peeled)?;
    if !desc.layout.sized || desc.layout.zst {
        return None;
    }
    if let Some(str_lowering) = classify_string_field_lowering(
        table,
        interns,
        desc,
        native_string_enabled,
        native_vec_enabled,
        fat_str,
    ) {
        return Some((PrimDomain::String, EnumPrimLowering::String(str_lowering)));
    }
    match desc.kind {
        TypeKind::Bool => Some((PrimDomain::Bool, EnumPrimLowering::Direct)),
        TypeKind::Char => Some((PrimDomain::Number, EnumPrimLowering::Direct)),
        TypeKind::Integer { bits, .. } if bits <= 32 => {
            Some((PrimDomain::Number, EnumPrimLowering::Direct))
        }
        TypeKind::Integer { bits, .. } if bits == 64 || bits == 128 => {
            Some((PrimDomain::BigInt, EnumPrimLowering::Direct))
        }
        _ => None,
    }
}

fn build_structural_enum_plan(
    table: &TypeTable,
    interns: &Interns,
    k_desc: &TypeDescriptor,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    fat_str: bool,
) -> Result<StructuralEnumKeyPlan, SemanticDecline> {
    if k_desc.meta.candidate != RepresentationCandidate::StructuralEqEnum
        || !k_desc.layout.sized
        || k_desc.layout.zst
    {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &k_desc.kind
    else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    if variants.len() < 2 {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    let Some(repr) = k_desc.js.enum_repr else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };

    if let Some((none_variant, some_variant, some_field)) = repr.niche_variants() {
        let none_expr = crate::lower::js::value::niche_none_expr(table, repr)
            .ok_or(SemanticDecline::WrongArgumentType(1))?;
        let some_v = variants
            .get(some_variant as usize)
            .ok_or(SemanticDecline::WrongArgumentType(1))?;
        let non_zst: Vec<_> = some_v
            .fields
            .iter()
            .enumerate()
            .filter(|(_, f)| !table.is_zst(f.ty))
            .collect();
        let (some_domain, has_complex) =
            if non_zst.len() == 1 && non_zst[0].0 == some_field as usize {
                if let Some((_, prim)) = classify_enum_payload_prim(
                    table,
                    interns,
                    non_zst[0].1.ty,
                    native_string_enabled,
                    native_vec_enabled,
                    fat_str,
                ) {
                    (
                        VariantDomain::DirectPrim {
                            field_name: None,
                            prim,
                        },
                        false,
                    )
                } else {
                    (VariantDomain::Complex, true)
                }
            } else {
                (VariantDomain::Complex, true)
            };
        let _ = none_variant;
        return Ok(StructuralEnumKeyPlan {
            k_ty: k_desc.id,
            k_indirect: k_desc.js.is_indirect,
            shape: EnumKeyShape::Niche {
                none_expr,
                some_domain,
            },
            side_slots: 0,
            has_complex,
            symbol_count: 0,
        });
    }

    if !matches!(
        repr,
        EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false }
    ) {
        return Err(SemanticDecline::WrongArgumentType(1));
    }

    // Pre-pass: if multiple variants have a `String`/`&str` payload, prefer the one literally
    // named `"String"` or `"Str"` for the direct zero-allocation JS `string` domain (e.g.
    // `Yaml::String` over `Yaml::Real`).
    let preferred_str_variant = variants.iter().enumerate().find_map(|(idx, v)| {
        let v_name = interns.str(v.name)?;
        if !matches!(v_name, "String" | "Str") {
            return None;
        }
        let non_zst: Vec<_> = v.fields.iter().filter(|f| !table.is_zst(f.ty)).collect();
        if non_zst.len() != 1 {
            return None;
        }
        matches!(
            classify_enum_payload_prim(
                table,
                interns,
                non_zst[0].ty,
                native_string_enabled,
                native_vec_enabled,
                fat_str,
            ),
            Some((PrimDomain::String, _))
        )
        .then_some(idx)
    });

    let mut claimed_str = false;
    let mut claimed_bigint = false;
    let mut claimed_num = false;
    let mut claimed_bool = false;
    let mut claimed_null = false;
    let mut symbol_count = 0usize;
    let mut side_slots = 0usize;
    let mut has_complex = false;
    let mut planned = Vec::with_capacity(variants.len());

    for (idx, variant) in variants.iter().enumerate() {
        let non_zst: Vec<_> = variant
            .fields
            .iter()
            .filter(|f| !table.is_zst(f.ty))
            .collect();
        let domain = if non_zst.is_empty() {
            if !claimed_null {
                claimed_null = true;
                VariantDomain::Null
            } else {
                let sym = symbol_count;
                symbol_count += 1;
                VariantDomain::Symbol(sym)
            }
        } else if non_zst.len() == 1 {
            let field = non_zst[0];
            let field_name = match field.key {
                FieldKey::Name(id) => Some(
                    interns
                        .str(id)
                        .ok_or(SemanticDecline::UnknownLayout)?
                        .to_owned(),
                ),
                FieldKey::Index(i) => Some(format!("_{i}")),
                FieldKey::Transparent => None,
            };
            if let Some((dom, prim)) = classify_enum_payload_prim(
                table,
                interns,
                field.ty,
                native_string_enabled,
                native_vec_enabled,
                fat_str,
            ) {
                let take_direct = match dom {
                    PrimDomain::String => {
                        if let Some(pref) = preferred_str_variant {
                            idx == pref && !claimed_str
                        } else {
                            !claimed_str
                        }
                    }
                    PrimDomain::BigInt => !claimed_bigint,
                    PrimDomain::Number => !claimed_num,
                    PrimDomain::Bool => !claimed_bool,
                };
                if take_direct {
                    match dom {
                        PrimDomain::String => claimed_str = true,
                        PrimDomain::BigInt => claimed_bigint = true,
                        PrimDomain::Number => claimed_num = true,
                        PrimDomain::Bool => claimed_bool = true,
                    }
                    VariantDomain::DirectPrim { field_name, prim }
                } else {
                    let slot = side_slots;
                    side_slots += 1;
                    VariantDomain::SideMap {
                        slot,
                        field_name,
                        prim,
                    }
                }
            } else {
                has_complex = true;
                VariantDomain::Complex
            }
        } else {
            has_complex = true;
            VariantDomain::Complex
        };
        planned.push((idx as u32, domain));
    }

    Ok(StructuralEnumKeyPlan {
        k_ty: k_desc.id,
        k_indirect: k_desc.js.is_indirect,
        shape: EnumKeyShape::Tagged {
            repr,
            variants: planned,
        },
        side_slots,
        has_complex,
        symbol_count,
    })
}

fn plan_ordered_key(
    table: &TypeTable,
    interns: &Interns,
    k_desc: &TypeDescriptor,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    fat_str: bool,
) -> Result<OrderedKeyPlan, SemanticDecline> {
    if !k_desc.layout.sized || k_desc.layout.zst {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    match k_desc.kind {
        TypeKind::Bool | TypeKind::Char => Ok(OrderedKeyPlan::Primitive { k_ty: k_desc.id }),
        TypeKind::Integer { bits, .. } if bits <= 64 => {
            Ok(OrderedKeyPlan::Primitive { k_ty: k_desc.id })
        }
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if table
            .get(table.peeled(pointee))
            .is_some_and(|p| p.kind == TypeKind::Str) =>
        {
            Ok(OrderedKeyPlan::StrRef { fat_str })
        }
        _ if k_desc.meta.candidate == RepresentationCandidate::String
            && k_desc.meta.allocator == AllocatorIdentity::Global
            && !k_desc.layout.has_own_drop =>
        {
            let lowering = classify_string_field_lowering(
                table,
                interns,
                k_desc,
                native_string_enabled,
                native_vec_enabled,
                fat_str,
            )
            .ok_or(SemanticDecline::UnknownLayout)?;
            Ok(OrderedKeyPlan::OwnedString {
                k_ty: k_desc.id,
                lowering,
            })
        }
        _ if k_desc.meta.candidate == RepresentationCandidate::StructuralEqEnum => {
            if k_desc.js.is_primitive_enum {
                Ok(OrderedKeyPlan::Primitive { k_ty: k_desc.id })
            } else {
                Ok(OrderedKeyPlan::StructuralEnum(build_structural_enum_plan(
                    table,
                    interns,
                    k_desc,
                    native_string_enabled,
                    native_vec_enabled,
                    fat_str,
                )?))
            }
        }
        _ => Err(SemanticDecline::WrongArgumentType(1)),
    }
}

/// Computes `K::eq` and module-scope `Symbol()` requirements for key type `k_ty`.
pub(crate) fn analyze_ordered_key(
    table: &TypeTable,
    interns: &Interns,
    k_ty: TypeId,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    fat_str: bool,
) -> Result<OrderedKeyRequirements, SemanticDecline> {
    let k_desc = type_get(table, table.peeled(k_ty))?;
    match plan_ordered_key(
        table,
        interns,
        k_desc,
        native_string_enabled,
        native_vec_enabled,
        fat_str,
    )? {
        OrderedKeyPlan::StructuralEnum(plan) => Ok(OrderedKeyRequirements {
            needs_key_eq: plan.has_complex,
            symbol_count: plan.symbol_count,
            side_symbol_count: plan.side_slots,
            needs_complex_symbol: plan.has_complex,
        }),
        OrderedKeyPlan::Primitive { .. }
        | OrderedKeyPlan::StrRef { .. }
        | OrderedKeyPlan::OwnedString { .. } => Ok(OrderedKeyRequirements {
            needs_key_eq: false,
            symbol_count: 0,
            side_symbol_count: 0,
            needs_complex_symbol: false,
        }),
    }
}

/// True when cloning `ty` requires resolving the monomorphic `<ty as Clone>::clone` item
/// (not a direct JS copy primitive or universal native `{ s, cap }` `String`).
pub(crate) fn needs_monomorphic_clone_fn(
    table: &TypeTable,
    raw_ty: TypeId,
    native_string_enabled: bool,
    fat_str: bool,
) -> bool {
    let Some(desc) = table.get(table.peeled(raw_ty)) else {
        return true;
    };
    if !desc.js.is_indirect
        && (is_trivial_clone_primitive(desc) || (!fat_str && is_shared_str(table, desc.id)))
    {
        return false;
    }
    if desc.js.is_indirect
        && desc.meta.candidate == RepresentationCandidate::String
        && desc.meta.allocator == AllocatorIdentity::Global
        && native_string_enabled
        && !fat_str
    {
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// Key & value expression helpers
// ---------------------------------------------------------------------------

fn emit_string_extract(
    expr: Expr,
    lowering: &StringFieldLowering,
    helpers: &mut BTreeSet<&'static str>,
) -> Expr {
    match lowering {
        StringFieldLowering::NativeString => jsast::member(expr, "s"),
        StringFieldLowering::NativeVecString(vec_key) => {
            helpers.insert("bytes_str");
            let v = jsast::member(expr, vec_key.clone());
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(v.clone(), "buf"),
                    jsast::num(0),
                    jsast::member(v, "len"),
                ],
            )
        }
        StringFieldLowering::BaselineString(layout) => {
            helpers.insert("bytes_str");
            let p = layout.member(expr.clone(), &layout.ptr);
            let l = layout.member(expr, &layout.len);
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(p.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(p, rcgjs_object::ptr::OFF),
                    l,
                ],
            )
        }
        StringFieldLowering::DirectStr => expr,
        StringFieldLowering::FatStr => {
            helpers.insert("bytes_str");
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(expr.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(expr.clone(), rcgjs_object::ptr::OFF),
                    jsast::member(expr, rcgjs_object::ptr::LEN),
                ],
            )
        }
    }
}

fn emit_enum_prim(
    k_expr: Expr,
    field_name: &Option<String>,
    prim: &EnumPrimLowering,
    helpers: &mut BTreeSet<&'static str>,
) -> Expr {
    let field_val = match field_name {
        Some(name) => jsast::member(k_expr, name.clone()),
        None => k_expr,
    };
    match prim {
        EnumPrimLowering::Direct => field_val,
        EnumPrimLowering::String(s) => emit_string_extract(field_val, s, helpers),
    }
}

fn side_map_expr(
    map_expr: &Expr,
    slot: usize,
    ord_helpers: &OrderedMapHelpers,
    refs: &mut BTreeSet<JsName>,
) -> Result<Expr, SemanticDecline> {
    let sym = ord_helpers
        .side_symbols
        .get(slot)
        .ok_or(SemanticDecline::UnknownLayout)?;
    refs.insert(sym.clone());
    Ok(jsast::index(map_expr.clone(), jsast::id(sym.as_str())))
}

fn complex_bucket_expr(
    map_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    refs: &mut BTreeSet<JsName>,
) -> Result<Expr, SemanticDecline> {
    let sym = ord_helpers
        .complex_symbol
        .as_ref()
        .ok_or(SemanticDecline::UnknownLayout)?;
    refs.insert(sym.clone());
    Ok(jsast::index(map_expr.clone(), jsast::id(sym.as_str())))
}

/// Validates `&Q` lookup argument at `SignatureSlot::Argument(1)` and returns how to extract the
/// key value / reference expression from `$native1`.
enum LookupArgForm {
    /// `$native1` is `&str` directly (either JS string or fat slice under `fat_str`), matching
    /// `K = String` or `K = &str`.
    BorrowedStr { fat_str: bool },
    /// `$native1` is `{ $b, $o }` slot holding `&&str`, primitive `K`, or niche `StructuralEqEnum`.
    SlotDeref,
    /// `$native1` is thin reference directly holding `K` (`String` or indirect `StructuralEqEnum`).
    ThinRef,
}

fn validate_lookup_arg(
    cx: &LowerCx<'_>,
    k_plan: &OrderedKeyPlan,
) -> Result<LookupArgForm, SemanticDecline> {
    let arg_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = type_get(cx.table, arg_ty)?.kind
    else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let q_ty = cx.table.peeled(pointee);
    let q_desc = type_get(cx.table, q_ty)?;
    match k_plan {
        OrderedKeyPlan::Primitive { k_ty } => {
            if q_ty != *k_ty {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(LookupArgForm::SlotDeref)
        }
        OrderedKeyPlan::StrRef { fat_str } => {
            if q_desc.kind == TypeKind::Str {
                Ok(LookupArgForm::BorrowedStr { fat_str: *fat_str })
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if cx.table.get(cx.table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                Ok(LookupArgForm::SlotDeref)
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        OrderedKeyPlan::OwnedString { k_ty, .. } => {
            if q_desc.kind == TypeKind::Str {
                Ok(LookupArgForm::BorrowedStr {
                    fat_str: cx.fat_str,
                })
            } else if q_ty == *k_ty {
                Ok(LookupArgForm::ThinRef)
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        OrderedKeyPlan::StructuralEnum(plan) => {
            if q_ty != plan.k_ty {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if plan.k_indirect {
                Ok(LookupArgForm::ThinRef)
            } else {
                Ok(LookupArgForm::SlotDeref)
            }
        }
    }
}

/// Emits statements binding `$nmk` from a lookup `&Q` argument (`$native1`). If a structural enum
/// side-map or complex bucket misses, executes `on_miss` immediately (which must return).
#[allow(
    clippy::too_many_arguments,
    reason = "key lookup emission requires cx, plan, lookup form, map expr, helpers, miss block, and output sets"
)]
fn emit_lookup_key_stmts(
    cx: &LowerCx<'_>,
    k_plan: &OrderedKeyPlan,
    form: &LookupArgForm,
    map_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    on_miss: Vec<Stmt>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let arg = jsast::id("$native1");
    let slot_deref = || {
        jsast::index(
            jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
            jsast::member(arg.clone(), rcgjs_object::ptr::OFF),
        )
    };
    match (k_plan, form) {
        (OrderedKeyPlan::Primitive { .. }, LookupArgForm::SlotDeref) => {
            Ok(vec![jsast::const_("$nmk", slot_deref())])
        }
        (
            OrderedKeyPlan::StrRef { .. } | OrderedKeyPlan::OwnedString { .. },
            LookupArgForm::BorrowedStr { fat_str },
        ) => {
            let expr = if *fat_str {
                emit_string_extract(arg, &StringFieldLowering::FatStr, helpers)
            } else {
                arg
            };
            Ok(vec![jsast::const_("$nmk", expr)])
        }
        (OrderedKeyPlan::StrRef { fat_str }, LookupArgForm::SlotDeref) => {
            if *fat_str {
                Ok(vec![
                    jsast::const_("$nms", slot_deref()),
                    jsast::const_(
                        "$nmk",
                        emit_string_extract(
                            jsast::id("$nms"),
                            &StringFieldLowering::FatStr,
                            helpers,
                        ),
                    ),
                ])
            } else {
                Ok(vec![jsast::const_("$nmk", slot_deref())])
            }
        }
        (OrderedKeyPlan::OwnedString { lowering, .. }, LookupArgForm::ThinRef) => {
            Ok(vec![jsast::const_(
                "$nmk",
                emit_string_extract(arg, lowering, helpers),
            )])
        }
        (
            OrderedKeyPlan::StructuralEnum(plan),
            LookupArgForm::ThinRef | LookupArgForm::SlotDeref,
        ) => {
            let mut stmts = Vec::new();
            let (k_val, k_ref) = if matches!(form, LookupArgForm::SlotDeref) {
                stmts.push(jsast::const_("$nkv", slot_deref()));
                (jsast::id("$nkv"), arg)
            } else {
                (arg.clone(), arg)
            };
            emit_enum_lookup_key(
                cx,
                plan,
                map_expr,
                &k_val,
                &k_ref,
                ord_helpers,
                on_miss,
                helpers,
                refs,
                &mut stmts,
            )?;
            Ok(stmts)
        }
        _ => Err(SemanticDecline::WrongArgumentType(1)),
    }
}

/// Emits statements binding `$nmk` for an owned key `k_expr` during insertion/upsert. Allocates
/// lazy side-map / complex-bucket entries when absent so subsequent `map.get($nmk)` finds existing
/// keys or inserts fresh ones.
#[allow(
    clippy::too_many_arguments,
    reason = "upsert key emission requires cx, plan, map/key exprs, helpers, and output sets"
)]
fn emit_upsert_key_stmts(
    cx: &LowerCx<'_>,
    k_plan: &OrderedKeyPlan,
    map_expr: &Expr,
    k_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    match k_plan {
        OrderedKeyPlan::Primitive { .. } => Ok(vec![jsast::const_("$nmk", k_expr.clone())]),
        OrderedKeyPlan::StrRef { fat_str } => {
            let expr = if *fat_str {
                emit_string_extract(k_expr.clone(), &StringFieldLowering::FatStr, helpers)
            } else {
                k_expr.clone()
            };
            Ok(vec![jsast::const_("$nmk", expr)])
        }
        OrderedKeyPlan::OwnedString { lowering, .. } => Ok(vec![jsast::const_(
            "$nmk",
            emit_string_extract(k_expr.clone(), lowering, helpers),
        )]),
        OrderedKeyPlan::StructuralEnum(plan) => {
            let mut stmts = Vec::new();
            emit_enum_upsert_key(
                cx,
                plan,
                map_expr,
                k_expr,
                ord_helpers,
                helpers,
                refs,
                &mut stmts,
            )?;
            Ok(stmts)
        }
    }
}

/// Emits statements binding `out_var` to the JS `Map` key corresponding to an ALREADY-STORED
/// `orig_k_expr` (used for `IndexMap`/`IndexSet` reindexing and `pop`). Never calls `K::eq` — for
/// complex variants, matches stored key reference identity (`===`) in `map_expr.$c`.
#[allow(
    clippy::too_many_arguments,
    reason = "stored key token recovery threads context, key plan, map/key exprs, helpers, and output sets"
)]
fn emit_stored_key_token_stmts(
    cx: &LowerCx<'_>,
    k_plan: &OrderedKeyPlan,
    map_expr: &Expr,
    orig_k_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    out_var: &str,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    match k_plan {
        OrderedKeyPlan::Primitive { .. } => Ok(vec![jsast::const_(out_var, orig_k_expr.clone())]),
        OrderedKeyPlan::StrRef { fat_str } => {
            let expr = if *fat_str {
                emit_string_extract(orig_k_expr.clone(), &StringFieldLowering::FatStr, helpers)
            } else {
                orig_k_expr.clone()
            };
            Ok(vec![jsast::const_(out_var, expr)])
        }
        OrderedKeyPlan::OwnedString { lowering, .. } => Ok(vec![jsast::const_(
            out_var,
            emit_string_extract(orig_k_expr.clone(), lowering, helpers),
        )]),
        OrderedKeyPlan::StructuralEnum(plan) => {
            let mut stmts = vec![jsast::let_uninit(out_var)];
            let emit_domain_stored = |domain: &VariantDomain,
                                      helpers: &mut BTreeSet<&'static str>,
                                      refs: &mut BTreeSet<JsName>|
             -> Result<Vec<Stmt>, SemanticDecline> {
                Ok(match domain {
                    VariantDomain::Null => {
                        vec![jsast::assign_stmt(jsast::id(out_var), jsast::null())]
                    }
                    VariantDomain::Symbol(sym_idx) => {
                        let sym_name = ord_helpers
                            .symbol_names
                            .get(*sym_idx)
                            .ok_or(SemanticDecline::UnknownLayout)?;
                        refs.insert(sym_name.clone());
                        vec![jsast::assign_stmt(
                            jsast::id(out_var),
                            jsast::id(sym_name.as_str()),
                        )]
                    }
                    VariantDomain::DirectPrim { field_name, prim } => {
                        let p = emit_enum_prim(orig_k_expr.clone(), field_name, prim, helpers);
                        vec![jsast::assign_stmt(jsast::id(out_var), p)]
                    }
                    VariantDomain::SideMap {
                        slot,
                        field_name,
                        prim,
                    } => {
                        let p = emit_enum_prim(orig_k_expr.clone(), field_name, prim, helpers);
                        let sm_expr = side_map_expr(map_expr, *slot, ord_helpers, refs)?;
                        vec![jsast::assign_stmt(
                            jsast::id(out_var),
                            jsast::method_call(sm_expr, "get", vec![p]),
                        )]
                    }
                    VariantDomain::Complex => {
                        let cb_expr = complex_bucket_expr(map_expr, ord_helpers, refs)?;
                        vec![Stmt::Block(vec![
                            jsast::const_("$cb", cb_expr),
                            jsast::let_("$ci", jsast::num(0)),
                            jsast::while_(
                                jsast::binary(
                                    BinOp::Lt,
                                    jsast::id("$ci"),
                                    jsast::member(jsast::id("$cb"), "length"),
                                ),
                                vec![
                                    jsast::if_(
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::index(
                                                jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                                                jsast::num(1),
                                            ),
                                            orig_k_expr.clone(),
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                jsast::id(out_var),
                                                jsast::index(
                                                    jsast::index(
                                                        jsast::id("$cb"),
                                                        jsast::id("$ci"),
                                                    ),
                                                    jsast::num(0),
                                                ),
                                            ),
                                            Stmt::Break(None),
                                        ],
                                    ),
                                    jsast::expr_stmt(jsast::compound_assign(
                                        CompoundOp::Add,
                                        jsast::id("$ci"),
                                        jsast::num(1),
                                    )),
                                ],
                            ),
                        ])]
                    }
                })
            };

            match &plan.shape {
                EnumKeyShape::Niche {
                    none_expr,
                    some_domain,
                } => {
                    let some_body = emit_domain_stored(some_domain, helpers, refs)?;
                    stmts.push(jsast::if_else(
                        jsast::binary(BinOp::StrictEq, orig_k_expr.clone(), none_expr.clone()),
                        vec![jsast::assign_stmt(jsast::id(out_var), jsast::null())],
                        some_body,
                    ));
                }
                EnumKeyShape::Tagged { repr, variants } => {
                    let disc = crate::lower::js::value::tag_expr(*repr, orig_k_expr.clone());
                    let mut cases = Vec::new();
                    let mut has_complex_case = false;
                    for (v_idx, domain) in variants {
                        if matches!(domain, VariantDomain::Complex) {
                            has_complex_case = true;
                            continue;
                        }
                        let tag = crate::lower::js::value::variant_tag(
                            cx.table, cx.interns, plan.k_ty, *v_idx,
                        )
                        .ok_or(SemanticDecline::UnknownLayout)?;
                        let mut body = emit_domain_stored(domain, helpers, refs)?;
                        body.push(Stmt::Break(None));
                        cases.push(jsast::case(vec![tag], body));
                    }
                    if has_complex_case {
                        let mut body = emit_domain_stored(&VariantDomain::Complex, helpers, refs)?;
                        body.push(Stmt::Break(None));
                        cases.push(jsast::default_case(body));
                    }
                    stmts.push(jsast::switch(disc, cases));
                }
            }
            Ok(stmts)
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "enum lookup codegen threads context, key plan, map/key exprs, miss path, helpers, and output sets"
)]
fn emit_enum_lookup_key(
    cx: &LowerCx<'_>,
    plan: &StructuralEnumKeyPlan,
    map_expr: &Expr,
    k_val: &Expr,
    k_ref: &Expr,
    ord_helpers: &OrderedMapHelpers,
    on_miss: Vec<Stmt>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
    out: &mut Vec<Stmt>,
) -> Result<(), SemanticDecline> {
    out.push(jsast::let_uninit("$nmk"));
    let emit_domain = |domain: &VariantDomain,
                       helpers: &mut BTreeSet<&'static str>,
                       refs: &mut BTreeSet<JsName>|
     -> Result<Vec<Stmt>, SemanticDecline> {
        Ok(match domain {
            VariantDomain::Null => vec![jsast::assign_stmt(jsast::id("$nmk"), jsast::null())],
            VariantDomain::Symbol(sym_idx) => {
                let sym_name = ord_helpers
                    .symbol_names
                    .get(*sym_idx)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                refs.insert(sym_name.clone());
                vec![jsast::assign_stmt(
                    jsast::id("$nmk"),
                    jsast::id(sym_name.as_str()),
                )]
            }
            VariantDomain::DirectPrim { field_name, prim } => {
                let p = emit_enum_prim(k_val.clone(), field_name, prim, helpers);
                vec![jsast::assign_stmt(jsast::id("$nmk"), p)]
            }
            VariantDomain::SideMap {
                slot,
                field_name,
                prim,
            } => {
                let p = emit_enum_prim(k_val.clone(), field_name, prim, helpers);
                let sm_expr = side_map_expr(map_expr, *slot, ord_helpers, refs)?;
                vec![Stmt::Block(vec![
                    jsast::const_("$sm", sm_expr),
                    jsast::if_(jsast::not(jsast::id("$sm")), on_miss.clone()),
                    jsast::assign_stmt(
                        jsast::id("$nmk"),
                        jsast::method_call(jsast::id("$sm"), "get", vec![p]),
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$nmk"), jsast::undefined()),
                        on_miss.clone(),
                    ),
                ])]
            }
            VariantDomain::Complex => {
                let eq_fn = ord_helpers
                    .key_eq
                    .as_ref()
                    .ok_or(SemanticDecline::WrongArgumentType(1))?;
                refs.insert(eq_fn.clone());
                let cb_expr = complex_bucket_expr(map_expr, ord_helpers, refs)?;
                let stored_k = jsast::index(
                    jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                    jsast::num(1),
                );
                let stored_k_ref = if plan.k_indirect {
                    stored_k
                } else {
                    ptr::slot(
                        jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                        jsast::num(1),
                    )
                };
                vec![Stmt::Block(vec![
                    jsast::const_("$cb", cb_expr),
                    jsast::if_(jsast::not(jsast::id("$cb")), on_miss.clone()),
                    jsast::let_("$ci", jsast::num(0)),
                    jsast::while_(
                        jsast::binary(
                            BinOp::Lt,
                            jsast::id("$ci"),
                            jsast::member(jsast::id("$cb"), "length"),
                        ),
                        vec![
                            jsast::if_(
                                jsast::call(
                                    jsast::id(eq_fn.as_str()),
                                    vec![k_ref.clone(), stored_k_ref],
                                ),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::id("$nmk"),
                                        jsast::index(
                                            jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                                            jsast::num(0),
                                        ),
                                    ),
                                    Stmt::Break(None),
                                ],
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::id("$ci"),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$nmk"), jsast::undefined()),
                        on_miss.clone(),
                    ),
                ])]
            }
        })
    };

    match &plan.shape {
        EnumKeyShape::Niche {
            none_expr,
            some_domain,
        } => {
            let some_body = emit_domain(some_domain, helpers, refs)?;
            out.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, k_val.clone(), none_expr.clone()),
                vec![jsast::assign_stmt(jsast::id("$nmk"), jsast::null())],
                some_body,
            ));
        }
        EnumKeyShape::Tagged { repr, variants } => {
            let disc = crate::lower::js::value::tag_expr(*repr, k_val.clone());
            let mut cases: Vec<SwitchCase> = Vec::new();
            let mut has_complex_case = false;
            for (v_idx, domain) in variants {
                if matches!(domain, VariantDomain::Complex) {
                    has_complex_case = true;
                    continue;
                }
                let tag =
                    crate::lower::js::value::variant_tag(cx.table, cx.interns, plan.k_ty, *v_idx)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                let mut body = emit_domain(domain, helpers, refs)?;
                body.push(Stmt::Break(None));
                cases.push(jsast::case(vec![tag], body));
            }
            if has_complex_case {
                let mut body = emit_domain(&VariantDomain::Complex, helpers, refs)?;
                body.push(Stmt::Break(None));
                cases.push(jsast::default_case(body));
            }
            out.push(jsast::switch(disc, cases));
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "enum upsert codegen threads context, key plan, map/key exprs, helpers, and output sets"
)]
fn emit_enum_upsert_key(
    cx: &LowerCx<'_>,
    plan: &StructuralEnumKeyPlan,
    map_expr: &Expr,
    k_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
    out: &mut Vec<Stmt>,
) -> Result<(), SemanticDecline> {
    out.push(jsast::let_uninit("$nmk"));
    let emit_domain = |domain: &VariantDomain,
                       helpers: &mut BTreeSet<&'static str>,
                       refs: &mut BTreeSet<JsName>|
     -> Result<Vec<Stmt>, SemanticDecline> {
        Ok(match domain {
            VariantDomain::Null => vec![jsast::assign_stmt(jsast::id("$nmk"), jsast::null())],
            VariantDomain::Symbol(sym_idx) => {
                let sym_name = ord_helpers
                    .symbol_names
                    .get(*sym_idx)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                refs.insert(sym_name.clone());
                vec![jsast::assign_stmt(
                    jsast::id("$nmk"),
                    jsast::id(sym_name.as_str()),
                )]
            }
            VariantDomain::DirectPrim { field_name, prim } => {
                let p = emit_enum_prim(k_expr.clone(), field_name, prim, helpers);
                vec![jsast::assign_stmt(jsast::id("$nmk"), p)]
            }
            VariantDomain::SideMap {
                slot,
                field_name,
                prim,
            } => {
                let sm_expr = side_map_expr(map_expr, *slot, ord_helpers, refs)?;
                let p = emit_enum_prim(k_expr.clone(), field_name, prim, helpers);
                vec![Stmt::Block(vec![
                    jsast::const_("$sp", p),
                    jsast::let_("$sm", sm_expr.clone()),
                    jsast::if_(
                        jsast::not(jsast::id("$sm")),
                        vec![jsast::assign_stmt(
                            jsast::id("$sm"),
                            jsast::assign(sm_expr, jsast::new(jsast::id("Map"), vec![])),
                        )],
                    ),
                    jsast::assign_stmt(
                        jsast::id("$nmk"),
                        jsast::method_call(jsast::id("$sm"), "get", vec![jsast::id("$sp")]),
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$nmk"), jsast::undefined()),
                        vec![
                            jsast::assign_stmt(jsast::id("$nmk"), jsast::object(vec![])),
                            jsast::expr_stmt(jsast::method_call(
                                jsast::id("$sm"),
                                "set",
                                vec![jsast::id("$sp"), jsast::id("$nmk")],
                            )),
                        ],
                    ),
                ])]
            }
            VariantDomain::Complex => {
                let eq_fn = ord_helpers
                    .key_eq
                    .as_ref()
                    .ok_or(SemanticDecline::WrongArgumentType(1))?;
                refs.insert(eq_fn.clone());
                let cb_expr = complex_bucket_expr(map_expr, ord_helpers, refs)?;
                let k_arg = if plan.k_indirect {
                    k_expr.clone()
                } else {
                    ptr::slot(jsast::array(vec![k_expr.clone()]), jsast::num(0))
                };
                let stored_k_ref = if plan.k_indirect {
                    jsast::index(
                        jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                        jsast::num(1),
                    )
                } else {
                    ptr::slot(
                        jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                        jsast::num(1),
                    )
                };
                vec![Stmt::Block(vec![
                    jsast::let_("$cb", cb_expr.clone()),
                    jsast::if_(
                        jsast::id("$cb"),
                        vec![
                            jsast::let_("$ci", jsast::num(0)),
                            jsast::while_(
                                jsast::binary(
                                    BinOp::Lt,
                                    jsast::id("$ci"),
                                    jsast::member(jsast::id("$cb"), "length"),
                                ),
                                vec![
                                    jsast::if_(
                                        jsast::call(
                                            jsast::id(eq_fn.as_str()),
                                            vec![k_arg, stored_k_ref],
                                        ),
                                        vec![
                                            jsast::assign_stmt(
                                                jsast::id("$nmk"),
                                                jsast::index(
                                                    jsast::index(
                                                        jsast::id("$cb"),
                                                        jsast::id("$ci"),
                                                    ),
                                                    jsast::num(0),
                                                ),
                                            ),
                                            Stmt::Break(None),
                                        ],
                                    ),
                                    jsast::expr_stmt(jsast::compound_assign(
                                        CompoundOp::Add,
                                        jsast::id("$ci"),
                                        jsast::num(1),
                                    )),
                                ],
                            ),
                        ],
                    ),
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$nmk"), jsast::undefined()),
                        vec![
                            jsast::if_(
                                jsast::not(jsast::id("$cb")),
                                vec![jsast::assign_stmt(
                                    jsast::id("$cb"),
                                    jsast::assign(cb_expr, jsast::array(vec![])),
                                )],
                            ),
                            jsast::assign_stmt(jsast::id("$nmk"), jsast::object(vec![])),
                            jsast::expr_stmt(jsast::method_call(
                                jsast::id("$cb"),
                                "push",
                                vec![jsast::array(vec![jsast::id("$nmk"), k_expr.clone()])],
                            )),
                        ],
                    ),
                ])]
            }
        })
    };

    match &plan.shape {
        EnumKeyShape::Niche {
            none_expr,
            some_domain,
        } => {
            let some_body = emit_domain(some_domain, helpers, refs)?;
            out.push(jsast::if_else(
                jsast::binary(BinOp::StrictEq, k_expr.clone(), none_expr.clone()),
                vec![jsast::assign_stmt(jsast::id("$nmk"), jsast::null())],
                some_body,
            ));
        }
        EnumKeyShape::Tagged { repr, variants } => {
            let disc = crate::lower::js::value::tag_expr(*repr, k_expr.clone());
            let mut cases: Vec<SwitchCase> = Vec::new();
            let mut has_complex_case = false;
            for (v_idx, domain) in variants {
                if matches!(domain, VariantDomain::Complex) {
                    has_complex_case = true;
                    continue;
                }
                let tag =
                    crate::lower::js::value::variant_tag(cx.table, cx.interns, plan.k_ty, *v_idx)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                let mut body = emit_domain(domain, helpers, refs)?;
                body.push(Stmt::Break(None));
                cases.push(jsast::case(vec![tag], body));
            }
            if has_complex_case {
                let mut body = emit_domain(&VariantDomain::Complex, helpers, refs)?;
                body.push(Stmt::Break(None));
                cases.push(jsast::default_case(body));
            }
            out.push(jsast::switch(disc, cases));
        }
    }
    Ok(())
}

/// Emits statements removing `token_expr` / `orig_k_expr` from lazy side maps (`$sN` / `$c`)
/// after deleting `token_expr` from the main JS `Map`.
#[allow(
    clippy::too_many_arguments,
    reason = "side-entry deletion threads context, key plan, map/key/token exprs, helpers, and output sets"
)]
fn emit_delete_side_entry_stmts(
    cx: &LowerCx<'_>,
    k_plan: &OrderedKeyPlan,
    map_expr: &Expr,
    orig_k_expr: &Expr,
    token_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let OrderedKeyPlan::StructuralEnum(plan) = k_plan else {
        return Ok(Vec::new());
    };
    if plan.side_slots == 0 && !plan.has_complex {
        return Ok(Vec::new());
    }
    let complex_delete = |refs: &mut BTreeSet<JsName>| -> Result<Stmt, SemanticDecline> {
        let cb_expr = complex_bucket_expr(map_expr, ord_helpers, refs)?;
        Ok(Stmt::Block(vec![
            jsast::const_("$cb", cb_expr),
            jsast::if_(
                jsast::id("$cb"),
                vec![
                    jsast::let_("$ci", jsast::num(0)),
                    jsast::while_(
                        jsast::binary(
                            BinOp::Lt,
                            jsast::id("$ci"),
                            jsast::member(jsast::id("$cb"), "length"),
                        ),
                        vec![
                            jsast::if_(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    jsast::index(
                                        jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                                        jsast::num(0),
                                    ),
                                    token_expr.clone(),
                                ),
                                vec![
                                    jsast::const_(
                                        "$cl",
                                        jsast::method_call(jsast::id("$cb"), "pop", vec![]),
                                    ),
                                    jsast::if_(
                                        jsast::binary(
                                            BinOp::Lt,
                                            jsast::id("$ci"),
                                            jsast::member(jsast::id("$cb"), "length"),
                                        ),
                                        vec![jsast::assign_stmt(
                                            jsast::index(jsast::id("$cb"), jsast::id("$ci")),
                                            jsast::id("$cl"),
                                        )],
                                    ),
                                    Stmt::Break(None),
                                ],
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::id("$ci"),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ],
            ),
        ]))
    };

    match &plan.shape {
        EnumKeyShape::Niche {
            none_expr,
            some_domain,
        } => {
            if matches!(some_domain, VariantDomain::Complex) {
                Ok(vec![jsast::if_(
                    jsast::binary(BinOp::StrictNe, orig_k_expr.clone(), none_expr.clone()),
                    vec![complex_delete(refs)?],
                )])
            } else {
                Ok(Vec::new())
            }
        }
        EnumKeyShape::Tagged { repr, variants } => {
            let disc = crate::lower::js::value::tag_expr(*repr, orig_k_expr.clone());
            let mut cases = Vec::new();
            let mut complex_tags = Vec::new();
            for (v_idx, domain) in variants {
                match domain {
                    VariantDomain::SideMap {
                        slot,
                        field_name,
                        prim,
                    } => {
                        let tag = crate::lower::js::value::variant_tag(
                            cx.table, cx.interns, plan.k_ty, *v_idx,
                        )
                        .ok_or(SemanticDecline::UnknownLayout)?;
                        let p = emit_enum_prim(orig_k_expr.clone(), field_name, prim, helpers);
                        let sm_expr = side_map_expr(map_expr, *slot, ord_helpers, refs)?;
                        cases.push(jsast::case(
                            vec![tag],
                            vec![
                                Stmt::Block(vec![
                                    jsast::const_("$sm", sm_expr),
                                    jsast::if_(
                                        jsast::id("$sm"),
                                        vec![jsast::expr_stmt(jsast::method_call(
                                            jsast::id("$sm"),
                                            "delete",
                                            vec![p],
                                        ))],
                                    ),
                                ]),
                                Stmt::Break(None),
                            ],
                        ));
                    }
                    VariantDomain::Complex => {
                        let tag = crate::lower::js::value::variant_tag(
                            cx.table, cx.interns, plan.k_ty, *v_idx,
                        )
                        .ok_or(SemanticDecline::UnknownLayout)?;
                        complex_tags.push(tag);
                    }
                    _ => {}
                }
            }
            if !complex_tags.is_empty() {
                cases.push(jsast::case(
                    complex_tags,
                    vec![complex_delete(refs)?, Stmt::Break(None)],
                ));
            }
            if cases.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![jsast::switch(disc, cases)])
            }
        }
    }
}

/// Clears any lazy symbol-keyed side maps / complex bucket attached to `map_expr`.
fn emit_clear_side_maps_stmts(
    k_plan: &OrderedKeyPlan,
    map_expr: &Expr,
    ord_helpers: &OrderedMapHelpers,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let OrderedKeyPlan::StructuralEnum(plan) = k_plan else {
        return Ok(Vec::new());
    };
    let mut stmts = Vec::new();
    for slot in 0..plan.side_slots {
        let m = side_map_expr(map_expr, slot, ord_helpers, refs)?;
        stmts.push(jsast::if_(
            m.clone(),
            vec![jsast::expr_stmt(jsast::method_call(m, "clear", vec![]))],
        ));
    }
    if plan.has_complex {
        let cb = complex_bucket_expr(map_expr, ord_helpers, refs)?;
        stmts.push(jsast::if_(
            cb.clone(),
            vec![jsast::assign_stmt(
                jsast::member(cb, "length"),
                jsast::num(0),
            )],
        ));
    }
    Ok(stmts)
}

/// Drops `key_expr` with `kg`; when `val_drop` is present, protects an unreturned owned value
/// `old_val_expr` from leaking if `kg` panics.
#[allow(
    clippy::too_many_arguments,
    reason = "unwind-safe key drop needs key/value descriptors, glue names, and output sets"
)]
fn drop_key_protecting_val_stmt(
    key_expr: Expr,
    k_desc: &TypeDescriptor,
    kg: &JsName,
    old_val_expr: Expr,
    v_desc: &TypeDescriptor,
    val_drop: Option<&JsName>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Stmt {
    let key_drop = drop_owned_stmt(key_expr, k_desc, kg, refs);
    let Some(vg) = val_drop else {
        return key_drop;
    };
    helpers.insert("js_abort");
    Stmt::TryCatch {
        body: vec![key_drop],
        binding: "$kde".to_owned(),
        handler: vec![
            Stmt::TryCatch {
                body: vec![drop_owned_stmt(old_val_expr, v_desc, vg, refs)],
                binding: "$kde2".to_owned(),
                handler: vec![jsast::expr_stmt(jsast::rt_call(
                    "js_abort",
                    vec![jsast::string("panic in a destructor during cleanup")],
                ))],
            },
            jsast::throw(jsast::id("$kde")),
        ],
    }
}

/// Wraps `stmts` (a clone-loop `upsert` + store into the fresh map/set) so a panic inside `K::eq`
/// on a complex `StructuralEqEnum` key drops freshly cloned `$ck` (and optional `$cv`) before
/// rethrowing to the outer clone cleanup handler.
#[allow(
    clippy::too_many_arguments,
    reason = "clone upsert cleanup needs key plan, descriptors, helpers, and output sets"
)]
fn wrap_clone_upsert_cleanup(
    k_plan: &OrderedKeyPlan,
    stmts: Vec<Stmt>,
    k_desc: &TypeDescriptor,
    v_desc: Option<&TypeDescriptor>,
    ord_helpers: &OrderedMapHelpers,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Vec<Stmt> {
    let has_complex = matches!(k_plan, OrderedKeyPlan::StructuralEnum(p) if p.has_complex);
    let has_val_drop = v_desc.is_some() && ord_helpers.val_drop.is_some();
    if !has_complex || (ord_helpers.key_drop.is_none() && !has_val_drop) {
        return stmts;
    }
    helpers.insert("js_abort");
    let mut handler = Vec::new();
    if let (Some(vd), Some(vg)) = (v_desc, &ord_helpers.val_drop) {
        handler.push(Stmt::TryCatch {
            body: vec![drop_owned_stmt(jsast::id("$cv"), vd, vg, refs)],
            binding: "$ucev".to_owned(),
            handler: vec![jsast::expr_stmt(jsast::rt_call(
                "js_abort",
                vec![jsast::string("panic in a destructor during cleanup")],
            ))],
        });
    }
    if let Some(kg) = &ord_helpers.key_drop {
        handler.push(Stmt::TryCatch {
            body: vec![drop_owned_stmt(jsast::id("$ck"), k_desc, kg, refs)],
            binding: "$ucek".to_owned(),
            handler: vec![jsast::expr_stmt(jsast::rt_call(
                "js_abort",
                vec![jsast::string("panic in a destructor during cleanup")],
            ))],
        });
    }
    handler.push(jsast::throw(jsast::id("$uce")));
    vec![Stmt::TryCatch {
        body: stmts,
        binding: "$uce".to_owned(),
        handler,
    }]
}

fn entry_key_ref(entry: Expr, k_desc: &TypeDescriptor) -> Expr {
    if k_desc.js.is_indirect {
        jsast::index(entry, jsast::num(0))
    } else {
        ptr::slot(entry, jsast::num(0))
    }
}

fn entry_val_ref(entry: Expr, v_desc: &TypeDescriptor) -> Expr {
    if v_desc.js.is_indirect {
        jsast::index(entry, jsast::num(1))
    } else {
        ptr::slot(entry, jsast::num(1))
    }
}

fn set_elem_ref(arr: Expr, idx: Expr, k_desc: &TypeDescriptor) -> Expr {
    if k_desc.js.is_indirect {
        jsast::index(arr, idx)
    } else {
        ptr::slot(arr, idx)
    }
}

fn drop_owned_stmt(
    val_expr: Expr,
    desc: &TypeDescriptor,
    glue: &JsName,
    refs: &mut BTreeSet<JsName>,
) -> Stmt {
    refs.insert(glue.clone());
    let arg = if desc.js.is_indirect {
        val_expr
    } else {
        ptr::slot(jsast::array(vec![val_expr]), jsast::num(0))
    };
    jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![arg]))
}

/// Panic-safe drop loop over a JS array `arr_ident` of map entries (`[k, v]`) or set elements (`k`)
/// in index range `[start_ident .. end_expr)` (or reverse for `IntoIter`).
#[allow(
    clippy::too_many_arguments,
    reason = "drop loop handles map entries vs set elements, key/val glues, direction, and panic abort"
)]
fn emit_array_drop_loop(
    arr_expr: Expr,
    start_expr: Expr,
    end_expr: Expr,
    reverse: bool,
    is_set: bool,
    k_desc: &TypeDescriptor,
    v_desc: Option<&TypeDescriptor>,
    key_drop: Option<&JsName>,
    val_drop: Option<&JsName>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Vec<Stmt> {
    if key_drop.is_none() && val_drop.is_none() {
        return Vec::new();
    }
    helpers.insert("js_abort");
    if let Some(g) = key_drop {
        refs.insert(g.clone());
    }
    if let Some(g) = val_drop {
        refs.insert(g.clone());
    }
    let mut stmts = vec![
        jsast::const_("$nda", arr_expr),
        jsast::let_("$ndi", start_expr),
        jsast::let_("$nde", end_expr),
    ];
    let make_loop = || {
        let mut body = Vec::new();
        if reverse {
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::id("$nde"),
                jsast::num(1),
            )));
            body.push(jsast::const_(
                "$ndv",
                jsast::index(jsast::id("$nda"), jsast::id("$nde")),
            ));
        } else {
            body.push(jsast::const_(
                "$ndv",
                jsast::index(jsast::id("$nda"), jsast::id("$ndi")),
            ));
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::id("$ndi"),
                jsast::num(1),
            )));
        }
        if is_set {
            if let Some(kg) = key_drop {
                let k_arg = if k_desc.js.is_indirect {
                    jsast::id("$ndv")
                } else {
                    ptr::slot(jsast::array(vec![jsast::id("$ndv")]), jsast::num(0))
                };
                body.push(jsast::expr_stmt(jsast::call(
                    jsast::id(kg.as_str()),
                    vec![k_arg],
                )));
            }
        } else {
            match (key_drop, val_drop) {
                (Some(kg), Some(vg)) => {
                    let vd = v_desc.expect("map drop has value descriptor");
                    let k_arg = entry_key_ref(jsast::id("$ndv"), k_desc);
                    let v_arg = entry_val_ref(jsast::id("$ndv"), vd);
                    body.push(Stmt::TryCatch {
                        body: vec![jsast::expr_stmt(jsast::call(
                            jsast::id(kg.as_str()),
                            vec![k_arg],
                        ))],
                        binding: "$ndk".to_owned(),
                        handler: vec![
                            Stmt::TryCatch {
                                body: vec![jsast::expr_stmt(jsast::call(
                                    jsast::id(vg.as_str()),
                                    vec![v_arg.clone()],
                                ))],
                                binding: "$ndk2".to_owned(),
                                handler: vec![jsast::expr_stmt(jsast::rt_call(
                                    "js_abort",
                                    vec![jsast::string("panic in a destructor during cleanup")],
                                ))],
                            },
                            jsast::throw(jsast::id("$ndk")),
                        ],
                    });
                    body.push(jsast::expr_stmt(jsast::call(
                        jsast::id(vg.as_str()),
                        vec![v_arg],
                    )));
                }
                (Some(kg), None) => {
                    let k_arg = entry_key_ref(jsast::id("$ndv"), k_desc);
                    body.push(jsast::expr_stmt(jsast::call(
                        jsast::id(kg.as_str()),
                        vec![k_arg],
                    )));
                }
                (None, Some(vg)) => {
                    let vd = v_desc.expect("map drop has value descriptor");
                    let v_arg = entry_val_ref(jsast::id("$ndv"), vd);
                    body.push(jsast::expr_stmt(jsast::call(
                        jsast::id(vg.as_str()),
                        vec![v_arg],
                    )));
                }
                (None, None) => {}
            }
        }
        jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("$ndi"), jsast::id("$nde")),
            body,
        )
    };
    stmts.push(Stmt::TryCatch {
        body: vec![make_loop()],
        binding: "$nme".to_owned(),
        handler: vec![
            Stmt::TryCatch {
                body: vec![make_loop()],
                binding: "$nme2".to_owned(),
                handler: vec![jsast::expr_stmt(jsast::rt_call(
                    "js_abort",
                    vec![jsast::string("panic in a destructor during cleanup")],
                ))],
            },
            jsast::throw(jsast::id("$nme")),
        ],
    });
    stmts
}

fn emit_clone_value_expr(
    cx: &LowerCx<'_>,
    desc: &TypeDescriptor,
    val_expr: Expr,
    ref_expr: Expr,
    clone_fn: Option<&JsName>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Expr, SemanticDecline> {
    if !desc.js.is_indirect
        && (is_trivial_clone_primitive(desc) || (!cx.fat_str && is_shared_str(cx.table, desc.id)))
    {
        return Ok(val_expr);
    }
    if desc.js.is_indirect
        && desc.meta.candidate == RepresentationCandidate::String
        && desc.meta.allocator == AllocatorIdentity::Global
        && cx.native_string_enabled
        && !cx.fat_str
    {
        return Ok(clone_native_str_expr(val_expr));
    }
    let Some(name) = clone_fn else {
        return Err(SemanticDecline::WrongArgumentType(0));
    };
    refs.insert(name.clone());
    Ok(jsast::call(jsast::id(name.as_str()), vec![ref_expr]))
}

fn validate_abi_params(cx: &LowerCx<'_>, expected: u16) -> Result<(), SemanticDecline> {
    if cx.sig.abi.spread.is_some() {
        return Err(SemanticDecline::SpreadAbi);
    }
    if cx.sig.abi.caller_location {
        return Err(SemanticDecline::CallerLocationAbi);
    }
    let actual = cx.sig.abi.parameters;
    if actual != expected {
        return Err(SemanticDecline::ParameterCount { expected, actual });
    }
    if cx.sig.arguments.len() != expected as usize {
        return Err(SemanticDecline::SignatureArgumentCount {
            expected,
            actual: cx.sig.arguments.len() as u16,
        });
    }
    Ok(())
}

fn check_collection_meta(
    table: &TypeTable,
    map_ty: TypeId,
    expected_cand: RepresentationCandidate,
    expected_args: usize,
) -> Result<(&TypeDescriptor, &[TypeId]), SemanticDecline> {
    let desc = type_get(table, table.peeled(map_ty))?;
    if desc.meta.candidate != expected_cand
        || desc.meta.allocator != AllocatorIdentity::Global
        || desc.meta.abi != NominalAbi::Rust
        || desc.meta.boundary != PinnedBoundary::None
        || !desc.layout.sized
        || desc.layout.zst
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    if args.len() != expected_args {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    Ok((desc, args.as_slice()))
}

fn check_val_desc(table: &TypeTable, raw_v_ty: TypeId) -> Result<&TypeDescriptor, SemanticDecline> {
    let v_desc = type_get(table, table.peeled(raw_v_ty))?;
    if !v_desc.layout.sized || v_desc.layout.zst {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size.is_none() || v_desc.layout.align.is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    Ok(v_desc)
}

fn check_drop_glue_availability(
    cx: &LowerCx<'_>,
    raw_k_ty: TypeId,
    raw_v_ty: Option<TypeId>,
    ord_helpers: &OrderedMapHelpers,
) -> Result<(), SemanticDecline> {
    if !value_drop_is_trivially_nonthrowing(cx.table, cx.interns, raw_k_ty)
        && ord_helpers.key_drop.is_none()
    {
        return Err(SemanticDecline::ElementDropRequired);
    }
    if let Some(vt) = raw_v_ty {
        if !value_drop_is_trivially_nonthrowing(cx.table, cx.interns, vt)
            && ord_helpers.val_drop.is_none()
        {
            return Err(SemanticDecline::ElementDropRequired);
        }
    }
    Ok(())
}

fn check_iter_return_kv(
    cx: &LowerCx<'_>,
    k_id: TypeId,
    v_id: Option<TypeId>,
) -> Result<(), SemanticDecline> {
    let res = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    if !res.layout.sized || res.layout.zst || res.meta.candidate != RepresentationCandidate::MapIter
    {
        return Err(SemanticDecline::WrongReturnType);
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &res.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if args.first().map(|&t| cx.table.peeled(t)) != Some(k_id) {
        return Err(SemanticDecline::WrongReturnType);
    }
    if let Some(vid) = v_id {
        if args.get(1).map(|&t| cx.table.peeled(t)) != Some(vid) {
            return Err(SemanticDecline::WrongReturnType);
        }
    }
    Ok(())
}

fn check_usize_option_tuple_return(
    cx: &LowerCx<'_>,
    v_id: TypeId,
) -> Result<(TypeId, u32, u32, String), SemanticDecline> {
    let ret = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    let TypeKind::Tuple(elems) = &ret.kind else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if elems.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    check_usize_ty(cx.table, elems[0])?;
    let opt_ty = cx.table.peeled(elems[1]);
    let (none_idx, some_idx, some_field) =
        option_layout_for(cx, opt_ty, ExpectedOptionPayload::Value(v_id))?;
    Ok((opt_ty, none_idx, some_idx, some_field))
}

fn check_usize_bool_tuple_return(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let ret = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    let TypeKind::Tuple(elems) = &ret.kind else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if elems.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    check_usize_ty(cx.table, elems[0])?;
    if type_get(cx.table, cx.table.peeled(elems[1]))?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

fn extract_usize_ty_from_opt_tuple(cx: &LowerCx<'_>) -> Result<TypeId, SemanticDecline> {
    let ret = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &ret.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    for v in variants {
        if let [field] = v.fields.as_slice() {
            if let TypeKind::Tuple(elems) = &type_get(cx.table, cx.table.peeled(field.ty))?.kind {
                if let Some(&first) = elems.first() {
                    let peeled = cx.table.peeled(first);
                    check_usize_ty(cx.table, peeled)?;
                    return Ok(peeled);
                }
            }
        }
    }
    Err(SemanticDecline::WrongReturnType)
}

fn check_recv_ref(cx: &LowerCx<'_>, expected_mut: Option<bool>) -> Result<TypeId, SemanticDecline> {
    let arg0 = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    let desc = type_get(cx.table, cx.table.peeled(arg0))?;
    match (expected_mut, &desc.kind) {
        (Some(m), TypeKind::Reference { pointee, mutable }) if *mutable == m => Ok(*pointee),
        (None, TypeKind::Adt { .. }) => Ok(arg0),
        _ => Err(SemanticDecline::WrongReferenceKind(
            SignatureSlot::Argument(0),
        )),
    }
}

fn check_drop_recv(cx: &LowerCx<'_>) -> Result<TypeId, SemanticDecline> {
    let arg0 = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    let pointee = match type_get(cx.table, cx.table.peeled(arg0))?.kind {
        TypeKind::Reference {
            pointee,
            mutable: true,
        } => pointee,
        TypeKind::Adt { .. } => arg0,
        _ => {
            return Err(SemanticDecline::WrongReferenceKind(
                SignatureSlot::Argument(0),
            ));
        }
    };
    if let BodySemantic::DropGlue(dropped) = cx.semantic {
        if cx.table.peeled(pointee) != cx.table.peeled(dropped) {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
    }
    Ok(pointee)
}

// ---------------------------------------------------------------------------
// 1. hashlink::LinkedHashMap<K, V, DefaultHashBuilder>
// ---------------------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table covering all LinkedHashMap methods cleanly"
)]
pub(crate) fn rewrite_linked_map(
    cx: &LowerCx<'_>,
    op: LinkedMapOp,
    ord_helpers: &OrderedMapHelpers,
) -> Result<CollectionRewrite, SemanticDecline> {
    let expected_params = match op {
        LinkedMapOp::New => 0,
        LinkedMapOp::WithCapacity
        | LinkedMapOp::Len
        | LinkedMapOp::IsEmpty
        | LinkedMapOp::Clear
        | LinkedMapOp::Front
        | LinkedMapOp::Back
        | LinkedMapOp::PopFront
        | LinkedMapOp::PopBack
        | LinkedMapOp::ShrinkToFit
        | LinkedMapOp::Iter
        | LinkedMapOp::Keys
        | LinkedMapOp::Values
        | LinkedMapOp::IntoIter
        | LinkedMapOp::Clone
        | LinkedMapOp::Drop => 1,
        LinkedMapOp::Get
        | LinkedMapOp::GetMut
        | LinkedMapOp::GetKeyValue
        | LinkedMapOp::ContainsKey
        | LinkedMapOp::Remove
        | LinkedMapOp::RemoveEntry
        | LinkedMapOp::ToBack
        | LinkedMapOp::Reserve => 2,
        LinkedMapOp::Insert | LinkedMapOp::Replace => 3,
    };
    validate_abi_params(cx, expected_params)?;

    let map_ty = match op {
        LinkedMapOp::New | LinkedMapOp::WithCapacity => {
            if matches!(
                type_get(cx.table, cx.table.peeled(cx.sig.result))?.kind,
                TypeKind::Reference { .. }
            ) {
                return Err(SemanticDecline::WrongReferenceKind(SignatureSlot::Result));
            }
            cx.sig.result
        }
        LinkedMapOp::IntoIter => check_recv_ref(cx, None)?,
        LinkedMapOp::Drop => check_drop_recv(cx)?,
        LinkedMapOp::Len
        | LinkedMapOp::IsEmpty
        | LinkedMapOp::Get
        | LinkedMapOp::GetKeyValue
        | LinkedMapOp::ContainsKey
        | LinkedMapOp::Front
        | LinkedMapOp::Back
        | LinkedMapOp::Iter
        | LinkedMapOp::Keys
        | LinkedMapOp::Values
        | LinkedMapOp::Clone => check_recv_ref(cx, Some(false))?,
        LinkedMapOp::Clear
        | LinkedMapOp::Insert
        | LinkedMapOp::Replace
        | LinkedMapOp::GetMut
        | LinkedMapOp::Remove
        | LinkedMapOp::RemoveEntry
        | LinkedMapOp::PopFront
        | LinkedMapOp::PopBack
        | LinkedMapOp::ToBack
        | LinkedMapOp::Reserve
        | LinkedMapOp::ShrinkToFit => check_recv_ref(cx, Some(true))?,
    };

    let (map_desc, args) =
        check_collection_meta(cx.table, map_ty, RepresentationCandidate::LinkedHashMap, 3)?;
    let raw_k_ty = args[0];
    let raw_v_ty = args[1];
    let k_desc = type_get(cx.table, cx.table.peeled(raw_k_ty))?;
    let v_desc = check_val_desc(cx.table, raw_v_ty)?;
    check_drop_glue_availability(cx, raw_k_ty, Some(raw_v_ty), ord_helpers)?;
    let k_plan = plan_ordered_key(
        cx.table,
        cx.interns,
        k_desc,
        cx.native_string_enabled,
        cx.native_vec_enabled,
        cx.fat_str,
    )?;

    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let map_expr = jsast::id("$native0");

    let statements = match op {
        LinkedMapOp::New => vec![jsast::ret(jsast::new(jsast::id("Map"), vec![]))],
        LinkedMapOp::WithCapacity => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret(jsast::new(jsast::id("Map"), vec![])),
            ]
        }
        LinkedMapOp::Len => {
            check_usize_return(cx)?;
            vec![jsast::ret(jsast::member(map_expr, "size"))]
        }
        LinkedMapOp::IsEmpty => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(map_expr, "size"),
                jsast::num(0),
            ))]
        }
        LinkedMapOp::ShrinkToFit => {
            super::legality_unit_return(cx)?;
            vec![jsast::ret_void()]
        }
        LinkedMapOp::Reserve => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(map_expr, "size"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret_void(),
            ]
        }
        LinkedMapOp::Clear => {
            super::legality_unit_return(cx)?;
            let mut stmts = Vec::new();
            let needs_drop = ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some();
            if needs_drop {
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret_void()],
                ));
                stmts.push(jsast::const_(
                    "$nma",
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(map_expr.clone(), "values", vec![])],
                    ),
                ));
            }
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr.clone(),
                "clear",
                vec![],
            )));
            stmts.extend(emit_clear_side_maps_stmts(
                &k_plan,
                &map_expr,
                ord_helpers,
                &mut refs,
            )?);
            if needs_drop {
                stmts.extend(emit_array_drop_loop(
                    jsast::id("$nma"),
                    jsast::num(0),
                    jsast::member(jsast::id("$nma"), "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            }
            stmts.push(jsast::ret_void());
            stmts
        }
        LinkedMapOp::Drop => {
            super::legality_unit_return(cx)?;
            if ord_helpers.key_drop.is_none() && ord_helpers.val_drop.is_none() {
                vec![jsast::ret_void()]
            } else {
                let mut stmts = vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(map_expr.clone(), "size"),
                            jsast::num(0),
                        ),
                        vec![jsast::ret_void()],
                    ),
                    jsast::const_(
                        "$nma",
                        jsast::method_call(
                            jsast::id("Array"),
                            "from",
                            vec![jsast::method_call(map_expr, "values", vec![])],
                        ),
                    ),
                ];
                stmts.extend(emit_array_drop_loop(
                    jsast::id("$nma"),
                    jsast::num(0),
                    jsast::member(jsast::id("$nma"), "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
                stmts.push(jsast::ret_void());
                stmts
            }
        }
        LinkedMapOp::Insert | LinkedMapOp::Replace => {
            let k_arg_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
            let v_arg_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
            if k_arg_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if v_arg_ty != v_desc.id {
                return Err(SemanticDecline::WrongArgumentType(2));
            }
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
            let mut stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &map_expr,
                &jsast::id("$native1"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$nme",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nme"), jsast::undefined()),
                vec![
                    jsast::expr_stmt(jsast::method_call(
                        map_expr.clone(),
                        "set",
                        vec![
                            jsast::id("$nmk"),
                            jsast::array(vec![jsast::id("$native1"), jsast::id("$native2")]),
                        ],
                    )),
                    jsast::ret(none_expr(cx, none_idx)?),
                ],
            ));
            if op == LinkedMapOp::Insert {
                // `LinkedHashMap::insert` moves an existing entry to the back while keeping the
                // original stored key `$nme[0]`.
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr.clone(),
                    "delete",
                    vec![jsast::id("$nmk")],
                )));
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), jsast::id("$nme")],
                )));
            }
            stmts.push(jsast::const_(
                "$nmo",
                jsast::index(jsast::id("$nme"), jsast::num(1)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::index(jsast::id("$nme"), jsast::num(1)),
                jsast::id("$native2"),
            ));
            if let Some(kg) = &ord_helpers.key_drop {
                stmts.push(drop_key_protecting_val_stmt(
                    jsast::id("$native1"),
                    k_desc,
                    kg,
                    jsast::id("$nmo"),
                    v_desc,
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            }
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$nmo"),
            )?));
            stmts
        }
        LinkedMapOp::ContainsKey => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let form = validate_lookup_arg(cx, &k_plan)?;
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &map_expr,
                ord_helpers,
                vec![jsast::ret(jsast::boolean(false))],
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::ret(jsast::method_call(
                map_expr,
                "has",
                vec![jsast::id("$nmk")],
            )));
            stmts
        }
        LinkedMapOp::Get | LinkedMapOp::GetMut | LinkedMapOp::ToBack => {
            let mutable = matches!(op, LinkedMapOp::GetMut | LinkedMapOp::ToBack);
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: v_desc.id,
                    mutable,
                },
            )?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &map_expr,
                ord_helpers,
                miss.clone(),
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$nme",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nme"), jsast::undefined()),
                miss,
            ));
            if op == LinkedMapOp::ToBack {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr.clone(),
                    "delete",
                    vec![jsast::id("$nmk")],
                )));
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), jsast::id("$nme")],
                )));
            }
            let payload = entry_val_ref(jsast::id("$nme"), v_desc);
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        LinkedMapOp::GetKeyValue => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &map_expr,
                ord_helpers,
                miss.clone(),
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$nme",
                jsast::method_call(map_expr, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nme"), jsast::undefined()),
                miss,
            ));
            let payload = jsast::array(vec![
                entry_key_ref(jsast::id("$nme"), k_desc),
                entry_val_ref(jsast::id("$nme"), v_desc),
            ]);
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        LinkedMapOp::Remove | LinkedMapOp::RemoveEntry => {
            let expected = if op == LinkedMapOp::Remove {
                ExpectedOptionPayload::Value(v_desc.id)
            } else {
                ExpectedOptionPayload::ValuePair {
                    first: k_desc.id,
                    second: v_desc.id,
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &map_expr,
                ord_helpers,
                miss.clone(),
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$nme",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nme"), jsast::undefined()),
                miss,
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr.clone(),
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &map_expr,
                &jsast::index(jsast::id("$nme"), jsast::num(0)),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            let payload = if op == LinkedMapOp::Remove {
                if let Some(kg) = &ord_helpers.key_drop {
                    stmts.push(drop_key_protecting_val_stmt(
                        jsast::index(jsast::id("$nme"), jsast::num(0)),
                        k_desc,
                        kg,
                        jsast::index(jsast::id("$nme"), jsast::num(1)),
                        v_desc,
                        ord_helpers.val_drop.as_ref(),
                        &mut helpers,
                        &mut refs,
                    ));
                }
                jsast::index(jsast::id("$nme"), jsast::num(1))
            } else {
                jsast::id("$nme")
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        LinkedMapOp::Front => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let payload = jsast::array(vec![
                entry_key_ref(jsast::id("$nme"), k_desc),
                entry_val_ref(jsast::id("$nme"), v_desc),
            ]);
            vec![
                jsast::const_(
                    "$ns",
                    jsast::method_call(
                        jsast::method_call(map_expr, "values", vec![]),
                        "next",
                        vec![],
                    ),
                ),
                jsast::if_(
                    jsast::member(jsast::id("$ns"), "done"),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$nme", jsast::member(jsast::id("$ns"), "value")),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        LinkedMapOp::Back => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let payload = jsast::array(vec![
                entry_key_ref(jsast::id("$nme"), k_desc),
                entry_val_ref(jsast::id("$nme"), v_desc),
            ]);
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$ni", jsast::method_call(map_expr, "values", vec![])),
                jsast::let_uninit("$ns"),
                jsast::let_uninit("$nme"),
                jsast::while_(
                    jsast::not(jsast::member(
                        jsast::assign(
                            jsast::id("$ns"),
                            jsast::method_call(jsast::id("$ni"), "next", vec![]),
                        ),
                        "done",
                    )),
                    vec![jsast::assign_stmt(
                        jsast::id("$nme"),
                        jsast::member(jsast::id("$ns"), "value"),
                    )],
                ),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        LinkedMapOp::PopFront => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::ValuePair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let mut stmts = vec![
                jsast::const_(
                    "$ns",
                    jsast::method_call(
                        jsast::method_call(map_expr.clone(), "entries", vec![]),
                        "next",
                        vec![],
                    ),
                ),
                jsast::if_(
                    jsast::member(jsast::id("$ns"), "done"),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$np", jsast::member(jsast::id("$ns"), "value")),
                jsast::const_("$nmk", jsast::index(jsast::id("$np"), jsast::num(0))),
                jsast::const_("$nme", jsast::index(jsast::id("$np"), jsast::num(1))),
                jsast::expr_stmt(jsast::method_call(
                    map_expr.clone(),
                    "delete",
                    vec![jsast::id("$nmk")],
                )),
            ];
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &map_expr,
                &jsast::index(jsast::id("$nme"), jsast::num(0)),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$nme"),
            )?));
            stmts
        }
        LinkedMapOp::PopBack => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::ValuePair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let mut stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(map_expr.clone(), "size"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_(
                    "$ni",
                    jsast::method_call(map_expr.clone(), "entries", vec![]),
                ),
                jsast::let_uninit("$ns"),
                jsast::let_uninit("$np"),
                jsast::while_(
                    jsast::not(jsast::member(
                        jsast::assign(
                            jsast::id("$ns"),
                            jsast::method_call(jsast::id("$ni"), "next", vec![]),
                        ),
                        "done",
                    )),
                    vec![jsast::assign_stmt(
                        jsast::id("$np"),
                        jsast::member(jsast::id("$ns"), "value"),
                    )],
                ),
                jsast::const_("$nmk", jsast::index(jsast::id("$np"), jsast::num(0))),
                jsast::const_("$nme", jsast::index(jsast::id("$np"), jsast::num(1))),
                jsast::expr_stmt(jsast::method_call(
                    map_expr.clone(),
                    "delete",
                    vec![jsast::id("$nmk")],
                )),
            ];
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &map_expr,
                &jsast::index(jsast::id("$nme"), jsast::num(0)),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$nme"),
            )?));
            stmts
        }
        LinkedMapOp::Iter | LinkedMapOp::Keys | LinkedMapOp::Values | LinkedMapOp::IntoIter => {
            check_iter_return_kv(cx, k_desc.id, Some(v_desc.id))?;
            vec![
                jsast::const_(
                    "$na",
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(map_expr, "values", vec![])],
                    ),
                ),
                jsast::ret(jsast::object_of(vec![
                    ("a", jsast::id("$na")),
                    ("i", jsast::num(0)),
                    ("e", jsast::member(jsast::id("$na"), "length")),
                ])),
            ]
        }
        LinkedMapOp::Clone => {
            if cx.table.peeled(cx.sig.result) != map_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            let cloned_k = emit_clone_value_expr(
                cx,
                k_desc,
                jsast::index(jsast::id("$ne"), jsast::num(0)),
                entry_key_ref(jsast::id("$ne"), k_desc),
                ord_helpers.key_clone.as_ref(),
                &mut refs,
            )?;
            let cloned_v = emit_clone_value_expr(
                cx,
                v_desc,
                jsast::index(jsast::id("$ne"), jsast::num(1)),
                entry_val_ref(jsast::id("$ne"), v_desc),
                ord_helpers.val_clone.as_ref(),
                &mut refs,
            )?;
            let mut body = vec![
                jsast::const_("$ne", jsast::member(jsast::id("$ns"), "value")),
                jsast::const_("$ck", cloned_k),
            ];
            let val_stmt = if let Some(kg) = &ord_helpers.key_drop {
                Stmt::TryCatch {
                    body: vec![jsast::assign_stmt(jsast::id("$cv"), cloned_v)],
                    binding: "$nce".to_owned(),
                    handler: vec![
                        Stmt::TryCatch {
                            body: vec![drop_owned_stmt(jsast::id("$ck"), k_desc, kg, &mut refs)],
                            binding: "$nce2".to_owned(),
                            handler: vec![jsast::expr_stmt(jsast::rt_call(
                                "js_abort",
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        },
                        jsast::throw(jsast::id("$nce")),
                    ],
                }
            } else {
                jsast::assign_stmt(jsast::id("$cv"), cloned_v)
            };
            body.push(jsast::let_uninit("$cv"));
            body.push(val_stmt);
            let mut upsert_stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &jsast::id("$nm"),
                &jsast::id("$ck"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            upsert_stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$nm"),
                "set",
                vec![
                    jsast::id("$nmk"),
                    jsast::array(vec![jsast::id("$ck"), jsast::id("$cv")]),
                ],
            )));
            body.extend(wrap_clone_upsert_cleanup(
                &k_plan,
                upsert_stmts,
                k_desc,
                Some(v_desc),
                ord_helpers,
                &mut helpers,
                &mut refs,
            ));
            let clone_loop = jsast::while_(
                jsast::not(jsast::member(
                    jsast::assign(
                        jsast::id("$ns"),
                        jsast::method_call(jsast::id("$ni"), "next", vec![]),
                    ),
                    "done",
                )),
                body,
            );
            let mut stmts = vec![
                jsast::const_("$nm", jsast::new(jsast::id("Map"), vec![])),
                jsast::const_("$ni", jsast::method_call(map_expr, "values", vec![])),
                jsast::let_uninit("$ns"),
            ];
            if ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some() {
                helpers.insert("js_abort");
                let mut cleanup = vec![jsast::const_(
                    "$nca",
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(jsast::id("$nm"), "values", vec![])],
                    ),
                )];
                cleanup.extend(emit_array_drop_loop(
                    jsast::id("$nca"),
                    jsast::num(0),
                    jsast::member(jsast::id("$nca"), "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
                cleanup.push(jsast::throw(jsast::id("$ncx")));
                stmts.push(Stmt::TryCatch {
                    body: vec![clone_loop],
                    binding: "$ncx".to_owned(),
                    handler: cleanup,
                });
            } else {
                stmts.push(clone_loop);
            }
            stmts.push(jsast::ret(jsast::id("$nm")));
            stmts
        }
    };

    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

// ---------------------------------------------------------------------------
// 2. indexmap::IndexMap<K, V, RandomState>
// ---------------------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table covering all IndexMap methods cleanly"
)]
pub(crate) fn rewrite_index_map(
    cx: &LowerCx<'_>,
    op: IndexMapOp,
    ord_helpers: &OrderedMapHelpers,
) -> Result<CollectionRewrite, SemanticDecline> {
    let expected_params = match op {
        IndexMapOp::New => 0,
        IndexMapOp::WithCapacity
        | IndexMapOp::Len
        | IndexMapOp::IsEmpty
        | IndexMapOp::Clear
        | IndexMapOp::Pop
        | IndexMapOp::First
        | IndexMapOp::FirstMut
        | IndexMapOp::Last
        | IndexMapOp::LastMut
        | IndexMapOp::ShrinkToFit
        | IndexMapOp::Iter
        | IndexMapOp::Keys
        | IndexMapOp::Values
        | IndexMapOp::IntoIter
        | IndexMapOp::Clone
        | IndexMapOp::Drop => 1,
        IndexMapOp::Get
        | IndexMapOp::GetMut
        | IndexMapOp::GetKeyValue
        | IndexMapOp::GetKeyValueMut
        | IndexMapOp::GetFull
        | IndexMapOp::GetFullMut
        | IndexMapOp::GetIndex
        | IndexMapOp::GetIndexMut
        | IndexMapOp::GetIndexOf
        | IndexMapOp::ContainsKey
        | IndexMapOp::SwapRemove
        | IndexMapOp::SwapRemoveEntry
        | IndexMapOp::SwapRemoveFull
        | IndexMapOp::SwapRemoveIndex
        | IndexMapOp::ShiftRemove
        | IndexMapOp::ShiftRemoveEntry
        | IndexMapOp::ShiftRemoveFull
        | IndexMapOp::ShiftRemoveIndex
        | IndexMapOp::Reserve
        | IndexMapOp::ShrinkTo => 2,
        IndexMapOp::Insert | IndexMapOp::InsertFull => 3,
    };
    validate_abi_params(cx, expected_params)?;

    let map_ty = match op {
        IndexMapOp::New | IndexMapOp::WithCapacity => {
            if matches!(
                type_get(cx.table, cx.table.peeled(cx.sig.result))?.kind,
                TypeKind::Reference { .. }
            ) {
                return Err(SemanticDecline::WrongReferenceKind(SignatureSlot::Result));
            }
            cx.sig.result
        }
        IndexMapOp::IntoIter => check_recv_ref(cx, None)?,
        IndexMapOp::Drop => check_drop_recv(cx)?,
        IndexMapOp::Len
        | IndexMapOp::IsEmpty
        | IndexMapOp::Get
        | IndexMapOp::GetKeyValue
        | IndexMapOp::GetFull
        | IndexMapOp::GetIndex
        | IndexMapOp::GetIndexOf
        | IndexMapOp::ContainsKey
        | IndexMapOp::First
        | IndexMapOp::Last
        | IndexMapOp::Iter
        | IndexMapOp::Keys
        | IndexMapOp::Values
        | IndexMapOp::Clone => check_recv_ref(cx, Some(false))?,
        IndexMapOp::Clear
        | IndexMapOp::Insert
        | IndexMapOp::InsertFull
        | IndexMapOp::GetMut
        | IndexMapOp::GetKeyValueMut
        | IndexMapOp::GetFullMut
        | IndexMapOp::GetIndexMut
        | IndexMapOp::SwapRemove
        | IndexMapOp::SwapRemoveEntry
        | IndexMapOp::SwapRemoveFull
        | IndexMapOp::SwapRemoveIndex
        | IndexMapOp::ShiftRemove
        | IndexMapOp::ShiftRemoveEntry
        | IndexMapOp::ShiftRemoveFull
        | IndexMapOp::ShiftRemoveIndex
        | IndexMapOp::Pop
        | IndexMapOp::FirstMut
        | IndexMapOp::LastMut
        | IndexMapOp::Reserve
        | IndexMapOp::ShrinkToFit
        | IndexMapOp::ShrinkTo => check_recv_ref(cx, Some(true))?,
    };

    let (map_desc, args) =
        check_collection_meta(cx.table, map_ty, RepresentationCandidate::IndexMap, 3)?;
    let raw_k_ty = args[0];
    let raw_v_ty = args[1];
    let k_desc = type_get(cx.table, cx.table.peeled(raw_k_ty))?;
    let v_desc = check_val_desc(cx.table, raw_v_ty)?;
    check_drop_glue_availability(cx, raw_k_ty, Some(raw_v_ty), ord_helpers)?;
    let k_plan = plan_ordered_key(
        cx.table,
        cx.interns,
        k_desc,
        cx.native_string_enabled,
        cx.native_vec_enabled,
        cx.fat_str,
    )?;

    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let m_expr = jsast::member(jsast::id("$native0"), "m");
    let a_expr = jsast::member(jsast::id("$native0"), "a");

    let statements = match op {
        IndexMapOp::New => vec![jsast::ret(jsast::object_of(vec![
            ("m", jsast::new(jsast::id("Map"), vec![])),
            ("a", jsast::array(vec![])),
        ]))],
        IndexMapOp::WithCapacity => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret(jsast::object_of(vec![
                    ("m", jsast::new(jsast::id("Map"), vec![])),
                    ("a", jsast::array(vec![])),
                ])),
            ]
        }
        IndexMapOp::Len => {
            check_usize_return(cx)?;
            vec![jsast::ret(jsast::member(a_expr, "length"))]
        }
        IndexMapOp::IsEmpty => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(a_expr, "length"),
                jsast::num(0),
            ))]
        }
        IndexMapOp::ShrinkToFit => {
            super::legality_unit_return(cx)?;
            vec![jsast::ret_void()]
        }
        IndexMapOp::ShrinkTo => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            vec![jsast::ret_void()]
        }
        IndexMapOp::Reserve => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(a_expr, "length"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret_void(),
            ]
        }
        IndexMapOp::Clear => {
            super::legality_unit_return(cx)?;
            let mut stmts = Vec::new();
            let needs_drop = ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some();
            if needs_drop {
                stmts.push(jsast::const_("$nma", a_expr.clone()));
                stmts.push(jsast::assign_stmt(a_expr, jsast::array(vec![])));
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    m_expr.clone(),
                    "clear",
                    vec![],
                )));
                stmts.extend(emit_clear_side_maps_stmts(
                    &k_plan,
                    &m_expr,
                    ord_helpers,
                    &mut refs,
                )?);
                stmts.extend(emit_array_drop_loop(
                    jsast::id("$nma"),
                    jsast::num(0),
                    jsast::member(jsast::id("$nma"), "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            } else {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    m_expr.clone(),
                    "clear",
                    vec![],
                )));
                stmts.extend(emit_clear_side_maps_stmts(
                    &k_plan,
                    &m_expr,
                    ord_helpers,
                    &mut refs,
                )?);
                stmts.push(jsast::assign_stmt(
                    jsast::member(a_expr, "length"),
                    jsast::num(0),
                ));
            }
            stmts.push(jsast::ret_void());
            stmts
        }
        IndexMapOp::Drop => {
            super::legality_unit_return(cx)?;
            if ord_helpers.key_drop.is_none() && ord_helpers.val_drop.is_none() {
                vec![jsast::ret_void()]
            } else {
                let mut stmts = emit_array_drop_loop(
                    a_expr.clone(),
                    jsast::num(0),
                    jsast::member(a_expr, "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                );
                stmts.push(jsast::ret_void());
                stmts
            }
        }
        IndexMapOp::Insert | IndexMapOp::InsertFull => {
            let k_arg_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
            let v_arg_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
            if k_arg_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if v_arg_ty != v_desc.id {
                return Err(SemanticDecline::WrongArgumentType(2));
            }
            let (opt_ty, none_idx, some_idx, some_field) = if op == IndexMapOp::InsertFull {
                check_usize_option_tuple_return(cx, v_desc.id)?
            } else {
                let (n, s, f) = option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
                (cx.sig.result, n, s, f)
            };
            let ret_absent = if op == IndexMapOp::InsertFull {
                jsast::array(vec![jsast::id("$ni"), none_expr_for(cx, opt_ty, none_idx)?])
            } else {
                none_expr_for(cx, opt_ty, none_idx)?
            };
            let ret_present = if op == IndexMapOp::InsertFull {
                jsast::array(vec![
                    jsast::id("$ni"),
                    some_expr_for(cx, opt_ty, some_idx, some_field, jsast::id("$nmo"))?,
                ])
            } else {
                some_expr_for(cx, opt_ty, some_idx, some_field, jsast::id("$nmo"))?
            };
            let mut stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::id("$native1"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::let_(
                "$ni",
                jsast::method_call(m_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                vec![
                    jsast::assign_stmt(jsast::id("$ni"), jsast::member(a_expr.clone(), "length")),
                    jsast::expr_stmt(jsast::method_call(
                        a_expr.clone(),
                        "push",
                        vec![jsast::array(vec![
                            jsast::id("$native1"),
                            jsast::id("$native2"),
                        ])],
                    )),
                    jsast::expr_stmt(jsast::method_call(
                        m_expr,
                        "set",
                        vec![jsast::id("$nmk"), jsast::id("$ni")],
                    )),
                    jsast::ret(ret_absent),
                ],
            ));
            // In-place value replacement preserving index `$ni` and original key `$ne[0]`.
            stmts.push(jsast::const_("$ne", jsast::index(a_expr, jsast::id("$ni"))));
            stmts.push(jsast::const_(
                "$nmo",
                jsast::index(jsast::id("$ne"), jsast::num(1)),
            ));
            stmts.push(jsast::assign_stmt(
                jsast::index(jsast::id("$ne"), jsast::num(1)),
                jsast::id("$native2"),
            ));
            if let Some(kg) = &ord_helpers.key_drop {
                stmts.push(drop_key_protecting_val_stmt(
                    jsast::id("$native1"),
                    k_desc,
                    kg,
                    jsast::id("$nmo"),
                    v_desc,
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            }
            stmts.push(jsast::ret(ret_present));
            stmts
        }
        IndexMapOp::ContainsKey => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let form = validate_lookup_arg(cx, &k_plan)?;
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                vec![jsast::ret(jsast::boolean(false))],
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::ret(jsast::method_call(
                m_expr,
                "has",
                vec![jsast::id("$nmk")],
            )));
            stmts
        }
        IndexMapOp::GetIndexOf => {
            let usize_ty = extract_usize_ty_from_opt_scalar(cx)?;
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(usize_ty))?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                miss,
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$ni",
                jsast::method_call(m_expr, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, jsast::id("$ni"))?,
            )));
            stmts
        }
        IndexMapOp::Get
        | IndexMapOp::GetMut
        | IndexMapOp::GetKeyValue
        | IndexMapOp::GetKeyValueMut
        | IndexMapOp::GetFull
        | IndexMapOp::GetFullMut => {
            let expected = match op {
                IndexMapOp::Get => ExpectedOptionPayload::Ref {
                    pointee: v_desc.id,
                    mutable: false,
                },
                IndexMapOp::GetMut => ExpectedOptionPayload::Ref {
                    pointee: v_desc.id,
                    mutable: true,
                },
                IndexMapOp::GetKeyValue => ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
                IndexMapOp::GetKeyValueMut => ExpectedOptionPayload::RefMutPair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
                IndexMapOp::GetFull => ExpectedOptionPayload::IndexRefPair {
                    index: extract_usize_ty_from_opt_tuple(cx)?,
                    first: k_desc.id,
                    second: v_desc.id,
                },
                IndexMapOp::GetFullMut => ExpectedOptionPayload::IndexRefMutPair {
                    index: extract_usize_ty_from_opt_tuple(cx)?,
                    first: k_desc.id,
                    second: v_desc.id,
                },
                _ => unreachable!(),
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                miss.clone(),
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$ni",
                jsast::method_call(m_expr, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                miss,
            ));
            stmts.push(jsast::const_("$ne", jsast::index(a_expr, jsast::id("$ni"))));
            let payload = match op {
                IndexMapOp::Get | IndexMapOp::GetMut => entry_val_ref(jsast::id("$ne"), v_desc),
                IndexMapOp::GetKeyValue | IndexMapOp::GetKeyValueMut => jsast::array(vec![
                    entry_key_ref(jsast::id("$ne"), k_desc),
                    entry_val_ref(jsast::id("$ne"), v_desc),
                ]),
                IndexMapOp::GetFull | IndexMapOp::GetFullMut => jsast::array(vec![
                    jsast::id("$ni"),
                    entry_key_ref(jsast::id("$ne"), k_desc),
                    entry_val_ref(jsast::id("$ne"), v_desc),
                ]),
                _ => unreachable!(),
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        IndexMapOp::GetIndex | IndexMapOp::GetIndexMut => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            let expected = if op == IndexMapOp::GetIndex {
                ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                }
            } else {
                ExpectedOptionPayload::RefMutPair {
                    first: k_desc.id,
                    second: v_desc.id,
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let payload = jsast::array(vec![
                entry_key_ref(jsast::id("$ne"), k_desc),
                entry_val_ref(jsast::id("$ne"), v_desc),
            ]);
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::id("$native1"),
                        jsast::member(a_expr.clone(), "length"),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$ne", jsast::index(a_expr, jsast::id("$native1"))),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        IndexMapOp::First | IndexMapOp::FirstMut | IndexMapOp::Last | IndexMapOp::LastMut => {
            let expected = if matches!(op, IndexMapOp::First | IndexMapOp::Last) {
                ExpectedOptionPayload::RefPair {
                    first: k_desc.id,
                    second: v_desc.id,
                }
            } else {
                ExpectedOptionPayload::RefMutPair {
                    first: k_desc.id,
                    second: v_desc.id,
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let idx_expr = if matches!(op, IndexMapOp::First | IndexMapOp::FirstMut) {
                jsast::num(0)
            } else {
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(a_expr.clone(), "length"),
                    jsast::num(1),
                )
            };
            let payload = jsast::array(vec![
                entry_key_ref(jsast::id("$ne"), k_desc),
                entry_val_ref(jsast::id("$ne"), v_desc),
            ]);
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_expr.clone(), "length"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$ne", jsast::index(a_expr, idx_expr)),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        IndexMapOp::Pop => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::ValuePair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
            )?;
            let mut stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_expr.clone(), "length"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$ne", jsast::method_call(a_expr, "pop", vec![])),
            ];
            stmts.extend(emit_stored_key_token_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::index(jsast::id("$ne"), jsast::num(0)),
                ord_helpers,
                "$nmk",
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::expr_stmt(jsast::method_call(
                m_expr.clone(),
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::index(jsast::id("$ne"), jsast::num(0)),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$ne"),
            )?));
            stmts
        }
        IndexMapOp::SwapRemove
        | IndexMapOp::SwapRemoveEntry
        | IndexMapOp::SwapRemoveFull
        | IndexMapOp::SwapRemoveIndex
        | IndexMapOp::ShiftRemove
        | IndexMapOp::ShiftRemoveEntry
        | IndexMapOp::ShiftRemoveFull
        | IndexMapOp::ShiftRemoveIndex => {
            let is_shift = matches!(
                op,
                IndexMapOp::ShiftRemove
                    | IndexMapOp::ShiftRemoveEntry
                    | IndexMapOp::ShiftRemoveFull
                    | IndexMapOp::ShiftRemoveIndex
            );
            let by_index = matches!(
                op,
                IndexMapOp::SwapRemoveIndex | IndexMapOp::ShiftRemoveIndex
            );
            let expected = match op {
                IndexMapOp::SwapRemove | IndexMapOp::ShiftRemove => {
                    ExpectedOptionPayload::Value(v_desc.id)
                }
                IndexMapOp::SwapRemoveEntry
                | IndexMapOp::ShiftRemoveEntry
                | IndexMapOp::SwapRemoveIndex
                | IndexMapOp::ShiftRemoveIndex => ExpectedOptionPayload::ValuePair {
                    first: k_desc.id,
                    second: v_desc.id,
                },
                IndexMapOp::SwapRemoveFull | IndexMapOp::ShiftRemoveFull => {
                    ExpectedOptionPayload::IndexValuePair {
                        index: extract_usize_ty_from_opt_tuple(cx)?,
                        first: k_desc.id,
                        second: v_desc.id,
                    }
                }
                _ => unreachable!(),
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = Vec::new();
            if by_index {
                check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
                stmts.push(jsast::const_("$na", a_expr));
                stmts.push(jsast::const_("$ni", jsast::id("$native1")));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::id("$ni"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    miss,
                ));
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                ));
                stmts.extend(emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::index(jsast::id("$ne"), jsast::num(0)),
                    ord_helpers,
                    "$nmk",
                    &mut helpers,
                    &mut refs,
                )?);
            } else {
                let form = validate_lookup_arg(cx, &k_plan)?;
                stmts.extend(emit_lookup_key_stmts(
                    cx,
                    &k_plan,
                    &form,
                    &m_expr,
                    ord_helpers,
                    miss.clone(),
                    &mut helpers,
                    &mut refs,
                )?);
                stmts.push(jsast::const_(
                    "$ni",
                    jsast::method_call(m_expr.clone(), "get", vec![jsast::id("$nmk")]),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                    miss,
                ));
                stmts.push(jsast::const_("$na", a_expr));
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                ));
            }
            stmts.push(jsast::expr_stmt(jsast::method_call(
                m_expr.clone(),
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::index(jsast::id("$ne"), jsast::num(0)),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            if is_shift {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    jsast::id("$na"),
                    "splice",
                    vec![jsast::id("$ni"), jsast::num(1)],
                )));
                let mut reindex_body = emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::index(
                        jsast::index(jsast::id("$na"), jsast::id("$nj")),
                        jsast::num(0),
                    ),
                    ord_helpers,
                    "$nrk",
                    &mut helpers,
                    &mut refs,
                )?;
                reindex_body.push(jsast::expr_stmt(jsast::method_call(
                    m_expr,
                    "set",
                    vec![jsast::id("$nrk"), jsast::id("$nj")],
                )));
                reindex_body.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::id("$nj"),
                    jsast::num(1),
                )));
                stmts.push(jsast::let_("$nj", jsast::id("$ni")));
                stmts.push(jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$nj"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    reindex_body,
                ));
            } else {
                stmts.push(jsast::const_(
                    "$nl",
                    jsast::method_call(jsast::id("$na"), "pop", vec![]),
                ));
                let mut swap_body = vec![jsast::assign_stmt(
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                    jsast::id("$nl"),
                )];
                swap_body.extend(emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::index(jsast::id("$nl"), jsast::num(0)),
                    ord_helpers,
                    "$nrk",
                    &mut helpers,
                    &mut refs,
                )?);
                swap_body.push(jsast::expr_stmt(jsast::method_call(
                    m_expr,
                    "set",
                    vec![jsast::id("$nrk"), jsast::id("$ni")],
                )));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$ni"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    swap_body,
                ));
            }
            let payload = match op {
                IndexMapOp::SwapRemove | IndexMapOp::ShiftRemove => {
                    if let Some(kg) = &ord_helpers.key_drop {
                        stmts.push(drop_key_protecting_val_stmt(
                            jsast::index(jsast::id("$ne"), jsast::num(0)),
                            k_desc,
                            kg,
                            jsast::index(jsast::id("$ne"), jsast::num(1)),
                            v_desc,
                            ord_helpers.val_drop.as_ref(),
                            &mut helpers,
                            &mut refs,
                        ));
                    }
                    jsast::index(jsast::id("$ne"), jsast::num(1))
                }
                IndexMapOp::SwapRemoveEntry
                | IndexMapOp::ShiftRemoveEntry
                | IndexMapOp::SwapRemoveIndex
                | IndexMapOp::ShiftRemoveIndex => jsast::id("$ne"),
                IndexMapOp::SwapRemoveFull | IndexMapOp::ShiftRemoveFull => jsast::array(vec![
                    jsast::id("$ni"),
                    jsast::index(jsast::id("$ne"), jsast::num(0)),
                    jsast::index(jsast::id("$ne"), jsast::num(1)),
                ]),
                _ => unreachable!(),
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        IndexMapOp::Iter | IndexMapOp::Keys | IndexMapOp::Values | IndexMapOp::IntoIter => {
            check_iter_return_kv(cx, k_desc.id, Some(v_desc.id))?;
            vec![
                jsast::const_("$na", a_expr),
                jsast::ret(jsast::object_of(vec![
                    ("a", jsast::id("$na")),
                    ("i", jsast::num(0)),
                    ("e", jsast::member(jsast::id("$na"), "length")),
                ])),
            ]
        }
        IndexMapOp::Clone => {
            if cx.table.peeled(cx.sig.result) != map_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            let cloned_k = emit_clone_value_expr(
                cx,
                k_desc,
                jsast::index(jsast::id("$ne"), jsast::num(0)),
                entry_key_ref(jsast::id("$ne"), k_desc),
                ord_helpers.key_clone.as_ref(),
                &mut refs,
            )?;
            let cloned_v = emit_clone_value_expr(
                cx,
                v_desc,
                jsast::index(jsast::id("$ne"), jsast::num(1)),
                entry_val_ref(jsast::id("$ne"), v_desc),
                ord_helpers.val_clone.as_ref(),
                &mut refs,
            )?;
            let mut body = vec![
                jsast::const_("$ne", jsast::index(jsast::id("$src"), jsast::id("$nj"))),
                jsast::const_("$ck", cloned_k),
                jsast::let_uninit("$cv"),
            ];
            let val_stmt = if let Some(kg) = &ord_helpers.key_drop {
                Stmt::TryCatch {
                    body: vec![jsast::assign_stmt(jsast::id("$cv"), cloned_v)],
                    binding: "$nce".to_owned(),
                    handler: vec![
                        Stmt::TryCatch {
                            body: vec![drop_owned_stmt(jsast::id("$ck"), k_desc, kg, &mut refs)],
                            binding: "$nce2".to_owned(),
                            handler: vec![jsast::expr_stmt(jsast::rt_call(
                                "js_abort",
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        },
                        jsast::throw(jsast::id("$nce")),
                    ],
                }
            } else {
                jsast::assign_stmt(jsast::id("$cv"), cloned_v)
            };
            body.push(val_stmt);
            let mut upsert_stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &jsast::id("$nm"),
                &jsast::id("$ck"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            upsert_stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$nm"),
                "set",
                vec![jsast::id("$nmk"), jsast::member(jsast::id("$na"), "length")],
            )));
            upsert_stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$na"),
                "push",
                vec![jsast::array(vec![jsast::id("$ck"), jsast::id("$cv")])],
            )));
            body.extend(wrap_clone_upsert_cleanup(
                &k_plan,
                upsert_stmts,
                k_desc,
                Some(v_desc),
                ord_helpers,
                &mut helpers,
                &mut refs,
            ));
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::id("$nj"),
                jsast::num(1),
            )));
            let clone_loop = jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("$nj"),
                    jsast::member(jsast::id("$src"), "length"),
                ),
                body,
            );
            let mut stmts = vec![
                jsast::const_("$nm", jsast::new(jsast::id("Map"), vec![])),
                jsast::const_("$na", jsast::array(vec![])),
                jsast::const_("$src", a_expr),
                jsast::let_("$nj", jsast::num(0)),
            ];
            if ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some() {
                helpers.insert("js_abort");
                let mut cleanup = emit_array_drop_loop(
                    jsast::id("$na"),
                    jsast::num(0),
                    jsast::member(jsast::id("$na"), "length"),
                    false,
                    false,
                    k_desc,
                    Some(v_desc),
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                );
                cleanup.push(jsast::throw(jsast::id("$ncx")));
                stmts.push(Stmt::TryCatch {
                    body: vec![clone_loop],
                    binding: "$ncx".to_owned(),
                    handler: cleanup,
                });
            } else {
                stmts.push(clone_loop);
            }
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::id("$nm")),
                ("a", jsast::id("$na")),
            ])));
            stmts
        }
    };

    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

// ---------------------------------------------------------------------------
// 3. indexmap::IndexSet<T, RandomState>
// ---------------------------------------------------------------------------

fn extract_usize_ty_from_opt_scalar(cx: &LowerCx<'_>) -> Result<TypeId, SemanticDecline> {
    let ret = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &ret.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    for v in variants {
        if let [field] = v.fields.as_slice() {
            let peeled = cx.table.peeled(field.ty);
            check_usize_ty(cx.table, peeled)?;
            return Ok(peeled);
        }
    }
    Err(SemanticDecline::WrongReturnType)
}

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table covering all IndexSet methods cleanly"
)]
pub(crate) fn rewrite_index_set(
    cx: &LowerCx<'_>,
    op: IndexSetOp,
    ord_helpers: &OrderedMapHelpers,
) -> Result<CollectionRewrite, SemanticDecline> {
    let expected_params = match op {
        IndexSetOp::New => 0,
        IndexSetOp::WithCapacity
        | IndexSetOp::Len
        | IndexSetOp::IsEmpty
        | IndexSetOp::Clear
        | IndexSetOp::Pop
        | IndexSetOp::First
        | IndexSetOp::Last
        | IndexSetOp::ShrinkToFit
        | IndexSetOp::Iter
        | IndexSetOp::IntoIter
        | IndexSetOp::Clone
        | IndexSetOp::Drop => 1,
        IndexSetOp::Insert
        | IndexSetOp::InsertFull
        | IndexSetOp::Contains
        | IndexSetOp::Get
        | IndexSetOp::GetFull
        | IndexSetOp::GetIndex
        | IndexSetOp::GetIndexOf
        | IndexSetOp::SwapRemove
        | IndexSetOp::SwapRemoveFull
        | IndexSetOp::SwapRemoveIndex
        | IndexSetOp::ShiftRemove
        | IndexSetOp::ShiftRemoveFull
        | IndexSetOp::ShiftRemoveIndex
        | IndexSetOp::SwapTake
        | IndexSetOp::ShiftTake
        | IndexSetOp::Reserve
        | IndexSetOp::ShrinkTo => 2,
    };
    validate_abi_params(cx, expected_params)?;

    let set_ty = match op {
        IndexSetOp::New | IndexSetOp::WithCapacity => {
            if matches!(
                type_get(cx.table, cx.table.peeled(cx.sig.result))?.kind,
                TypeKind::Reference { .. }
            ) {
                return Err(SemanticDecline::WrongReferenceKind(SignatureSlot::Result));
            }
            cx.sig.result
        }
        IndexSetOp::IntoIter => check_recv_ref(cx, None)?,
        IndexSetOp::Drop => check_drop_recv(cx)?,
        IndexSetOp::Len
        | IndexSetOp::IsEmpty
        | IndexSetOp::Contains
        | IndexSetOp::Get
        | IndexSetOp::GetFull
        | IndexSetOp::GetIndex
        | IndexSetOp::GetIndexOf
        | IndexSetOp::First
        | IndexSetOp::Last
        | IndexSetOp::Iter
        | IndexSetOp::Clone => check_recv_ref(cx, Some(false))?,
        IndexSetOp::Clear
        | IndexSetOp::Insert
        | IndexSetOp::InsertFull
        | IndexSetOp::SwapRemove
        | IndexSetOp::SwapRemoveFull
        | IndexSetOp::SwapRemoveIndex
        | IndexSetOp::ShiftRemove
        | IndexSetOp::ShiftRemoveFull
        | IndexSetOp::ShiftRemoveIndex
        | IndexSetOp::SwapTake
        | IndexSetOp::ShiftTake
        | IndexSetOp::Pop
        | IndexSetOp::Reserve
        | IndexSetOp::ShrinkToFit
        | IndexSetOp::ShrinkTo => check_recv_ref(cx, Some(true))?,
    };

    let (set_desc, args) =
        check_collection_meta(cx.table, set_ty, RepresentationCandidate::IndexSet, 2)?;
    let raw_k_ty = args[0];
    let k_desc = type_get(cx.table, cx.table.peeled(raw_k_ty))?;
    check_drop_glue_availability(cx, raw_k_ty, None, ord_helpers)?;
    let k_plan = plan_ordered_key(
        cx.table,
        cx.interns,
        k_desc,
        cx.native_string_enabled,
        cx.native_vec_enabled,
        cx.fat_str,
    )?;

    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let m_expr = jsast::member(jsast::id("$native0"), "m");
    let a_expr = jsast::member(jsast::id("$native0"), "a");

    let statements = match op {
        IndexSetOp::New => vec![jsast::ret(jsast::object_of(vec![
            ("m", jsast::new(jsast::id("Map"), vec![])),
            ("a", jsast::array(vec![])),
        ]))],
        IndexSetOp::WithCapacity => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret(jsast::object_of(vec![
                    ("m", jsast::new(jsast::id("Map"), vec![])),
                    ("a", jsast::array(vec![])),
                ])),
            ]
        }
        IndexSetOp::Len => {
            check_usize_return(cx)?;
            vec![jsast::ret(jsast::member(a_expr, "length"))]
        }
        IndexSetOp::IsEmpty => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(a_expr, "length"),
                jsast::num(0),
            ))]
        }
        IndexSetOp::ShrinkToFit => {
            super::legality_unit_return(cx)?;
            vec![jsast::ret_void()]
        }
        IndexSetOp::ShrinkTo => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            vec![jsast::ret_void()]
        }
        IndexSetOp::Reserve => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            helpers.insert("js_abort");
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(a_expr, "length"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret_void(),
            ]
        }
        IndexSetOp::Clear => {
            super::legality_unit_return(cx)?;
            let mut stmts = Vec::new();
            if ord_helpers.key_drop.is_some() {
                stmts.push(jsast::const_("$nma", a_expr.clone()));
                stmts.push(jsast::assign_stmt(a_expr, jsast::array(vec![])));
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    m_expr.clone(),
                    "clear",
                    vec![],
                )));
                stmts.extend(emit_clear_side_maps_stmts(
                    &k_plan,
                    &m_expr,
                    ord_helpers,
                    &mut refs,
                )?);
                stmts.extend(emit_array_drop_loop(
                    jsast::id("$nma"),
                    jsast::num(0),
                    jsast::member(jsast::id("$nma"), "length"),
                    false,
                    true,
                    k_desc,
                    None,
                    ord_helpers.key_drop.as_ref(),
                    None,
                    &mut helpers,
                    &mut refs,
                ));
            } else {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    m_expr.clone(),
                    "clear",
                    vec![],
                )));
                stmts.extend(emit_clear_side_maps_stmts(
                    &k_plan,
                    &m_expr,
                    ord_helpers,
                    &mut refs,
                )?);
                stmts.push(jsast::assign_stmt(
                    jsast::member(a_expr, "length"),
                    jsast::num(0),
                ));
            }
            stmts.push(jsast::ret_void());
            stmts
        }
        IndexSetOp::Drop => {
            super::legality_unit_return(cx)?;
            if ord_helpers.key_drop.is_none() {
                vec![jsast::ret_void()]
            } else {
                let mut stmts = emit_array_drop_loop(
                    a_expr.clone(),
                    jsast::num(0),
                    jsast::member(a_expr, "length"),
                    false,
                    true,
                    k_desc,
                    None,
                    ord_helpers.key_drop.as_ref(),
                    None,
                    &mut helpers,
                    &mut refs,
                );
                stmts.push(jsast::ret_void());
                stmts
            }
        }
        IndexSetOp::Insert | IndexSetOp::InsertFull => {
            let k_arg_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
            if k_arg_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if op == IndexSetOp::InsertFull {
                check_usize_bool_tuple_return(cx)?;
            } else if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let ret_absent = if op == IndexSetOp::InsertFull {
                jsast::array(vec![jsast::id("$ni"), jsast::boolean(true)])
            } else {
                jsast::boolean(true)
            };
            let ret_present = if op == IndexSetOp::InsertFull {
                jsast::array(vec![jsast::id("$ni"), jsast::boolean(false)])
            } else {
                jsast::boolean(false)
            };
            let mut stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::id("$native1"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::let_(
                "$ni",
                jsast::method_call(m_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                vec![
                    jsast::assign_stmt(jsast::id("$ni"), jsast::member(a_expr.clone(), "length")),
                    jsast::expr_stmt(jsast::method_call(
                        a_expr,
                        "push",
                        vec![jsast::id("$native1")],
                    )),
                    jsast::expr_stmt(jsast::method_call(
                        m_expr,
                        "set",
                        vec![jsast::id("$nmk"), jsast::id("$ni")],
                    )),
                    jsast::ret(ret_absent),
                ],
            ));
            if let Some(kg) = &ord_helpers.key_drop {
                stmts.push(drop_owned_stmt(
                    jsast::id("$native1"),
                    k_desc,
                    kg,
                    &mut refs,
                ));
            }
            stmts.push(jsast::ret(ret_present));
            stmts
        }
        IndexSetOp::Contains => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let form = validate_lookup_arg(cx, &k_plan)?;
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                vec![jsast::ret(jsast::boolean(false))],
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::ret(jsast::method_call(
                m_expr,
                "has",
                vec![jsast::id("$nmk")],
            )));
            stmts
        }
        IndexSetOp::GetIndexOf => {
            let usize_ty = extract_usize_ty_from_opt_scalar(cx)?;
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(usize_ty))?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                miss,
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$ni",
                jsast::method_call(m_expr, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, jsast::id("$ni"))?,
            )));
            stmts
        }
        IndexSetOp::Get | IndexSetOp::GetFull => {
            let expected = if op == IndexSetOp::Get {
                ExpectedOptionPayload::Ref {
                    pointee: k_desc.id,
                    mutable: false,
                }
            } else {
                ExpectedOptionPayload::IndexRef {
                    index: extract_usize_ty_from_opt_tuple(cx)?,
                    elem: k_desc.id,
                }
            };
            let (none_idx, some_idx, some_field) = option_layout(cx, expected)?;
            let form = validate_lookup_arg(cx, &k_plan)?;
            let miss = vec![jsast::ret(none_expr(cx, none_idx)?)];
            let mut stmts = emit_lookup_key_stmts(
                cx,
                &k_plan,
                &form,
                &m_expr,
                ord_helpers,
                miss.clone(),
                &mut helpers,
                &mut refs,
            )?;
            stmts.push(jsast::const_(
                "$ni",
                jsast::method_call(m_expr, "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                miss,
            ));
            let k_ref = set_elem_ref(a_expr, jsast::id("$ni"), k_desc);
            let payload = if op == IndexSetOp::Get {
                k_ref
            } else {
                jsast::array(vec![jsast::id("$ni"), k_ref])
            };
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        IndexSetOp::GetIndex => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: k_desc.id,
                    mutable: false,
                },
            )?;
            let payload = set_elem_ref(a_expr.clone(), jsast::id("$native1"), k_desc);
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::id("$native1"),
                        jsast::member(a_expr, "length"),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        IndexSetOp::First | IndexSetOp::Last => {
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: k_desc.id,
                    mutable: false,
                },
            )?;
            let idx_expr = if op == IndexSetOp::First {
                jsast::num(0)
            } else {
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(a_expr.clone(), "length"),
                    jsast::num(1),
                )
            };
            let payload = set_elem_ref(a_expr.clone(), idx_expr, k_desc);
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_expr, "length"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
            ]
        }
        IndexSetOp::Pop => {
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(k_desc.id))?;
            let mut stmts = vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_expr.clone(), "length"),
                        jsast::num(0),
                    ),
                    vec![jsast::ret(none_expr(cx, none_idx)?)],
                ),
                jsast::const_("$ne", jsast::method_call(a_expr, "pop", vec![])),
            ];
            stmts.extend(emit_stored_key_token_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::id("$ne"),
                ord_helpers,
                "$nmk",
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::expr_stmt(jsast::method_call(
                m_expr.clone(),
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::id("$ne"),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            stmts.push(jsast::ret(some_expr(
                cx,
                some_idx,
                some_field,
                jsast::id("$ne"),
            )?));
            stmts
        }
        IndexSetOp::SwapRemove
        | IndexSetOp::SwapRemoveFull
        | IndexSetOp::SwapRemoveIndex
        | IndexSetOp::ShiftRemove
        | IndexSetOp::ShiftRemoveFull
        | IndexSetOp::ShiftRemoveIndex
        | IndexSetOp::SwapTake
        | IndexSetOp::ShiftTake => {
            let is_shift = matches!(
                op,
                IndexSetOp::ShiftRemove
                    | IndexSetOp::ShiftRemoveFull
                    | IndexSetOp::ShiftRemoveIndex
                    | IndexSetOp::ShiftTake
            );
            let by_index = matches!(
                op,
                IndexSetOp::SwapRemoveIndex | IndexSetOp::ShiftRemoveIndex
            );
            let returns_bool = matches!(op, IndexSetOp::SwapRemove | IndexSetOp::ShiftRemove);
            let (miss_ret, opt_layout) = if returns_bool {
                if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                    return Err(SemanticDecline::WrongReturnType);
                }
                (vec![jsast::ret(jsast::boolean(false))], None)
            } else {
                let expected = match op {
                    IndexSetOp::SwapTake
                    | IndexSetOp::ShiftTake
                    | IndexSetOp::SwapRemoveIndex
                    | IndexSetOp::ShiftRemoveIndex => ExpectedOptionPayload::Value(k_desc.id),
                    IndexSetOp::SwapRemoveFull | IndexSetOp::ShiftRemoveFull => {
                        ExpectedOptionPayload::IndexValue {
                            index: extract_usize_ty_from_opt_tuple(cx)?,
                            elem: k_desc.id,
                        }
                    }
                    _ => unreachable!(),
                };
                let layout = option_layout(cx, expected)?;
                (vec![jsast::ret(none_expr(cx, layout.0)?)], Some(layout))
            };
            let mut stmts = Vec::new();
            if by_index {
                check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
                stmts.push(jsast::const_("$na", a_expr));
                stmts.push(jsast::const_("$ni", jsast::id("$native1")));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Ge,
                        jsast::id("$ni"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    miss_ret,
                ));
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                ));
                stmts.extend(emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::id("$ne"),
                    ord_helpers,
                    "$nmk",
                    &mut helpers,
                    &mut refs,
                )?);
            } else {
                let form = validate_lookup_arg(cx, &k_plan)?;
                stmts.extend(emit_lookup_key_stmts(
                    cx,
                    &k_plan,
                    &form,
                    &m_expr,
                    ord_helpers,
                    miss_ret.clone(),
                    &mut helpers,
                    &mut refs,
                )?);
                stmts.push(jsast::const_(
                    "$ni",
                    jsast::method_call(m_expr.clone(), "get", vec![jsast::id("$nmk")]),
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$ni"), jsast::undefined()),
                    miss_ret,
                ));
                stmts.push(jsast::const_("$na", a_expr));
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                ));
            }
            stmts.push(jsast::expr_stmt(jsast::method_call(
                m_expr.clone(),
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.extend(emit_delete_side_entry_stmts(
                cx,
                &k_plan,
                &m_expr,
                &jsast::id("$ne"),
                &jsast::id("$nmk"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?);
            if is_shift {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    jsast::id("$na"),
                    "splice",
                    vec![jsast::id("$ni"), jsast::num(1)],
                )));
                let mut reindex_body = emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::index(jsast::id("$na"), jsast::id("$nj")),
                    ord_helpers,
                    "$nrk",
                    &mut helpers,
                    &mut refs,
                )?;
                reindex_body.push(jsast::expr_stmt(jsast::method_call(
                    m_expr,
                    "set",
                    vec![jsast::id("$nrk"), jsast::id("$nj")],
                )));
                reindex_body.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::id("$nj"),
                    jsast::num(1),
                )));
                stmts.push(jsast::let_("$nj", jsast::id("$ni")));
                stmts.push(jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$nj"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    reindex_body,
                ));
            } else {
                stmts.push(jsast::const_(
                    "$nl",
                    jsast::method_call(jsast::id("$na"), "pop", vec![]),
                ));
                let mut swap_body = vec![jsast::assign_stmt(
                    jsast::index(jsast::id("$na"), jsast::id("$ni")),
                    jsast::id("$nl"),
                )];
                swap_body.extend(emit_stored_key_token_stmts(
                    cx,
                    &k_plan,
                    &m_expr,
                    &jsast::id("$nl"),
                    ord_helpers,
                    "$nrk",
                    &mut helpers,
                    &mut refs,
                )?);
                swap_body.push(jsast::expr_stmt(jsast::method_call(
                    m_expr,
                    "set",
                    vec![jsast::id("$nrk"), jsast::id("$ni")],
                )));
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id("$ni"),
                        jsast::member(jsast::id("$na"), "length"),
                    ),
                    swap_body,
                ));
            }
            if returns_bool {
                if let Some(kg) = &ord_helpers.key_drop {
                    stmts.push(drop_owned_stmt(jsast::id("$ne"), k_desc, kg, &mut refs));
                }
                stmts.push(jsast::ret(jsast::boolean(true)));
            } else {
                let (_, some_idx, some_field) = opt_layout.expect("option layout");
                let payload = match op {
                    IndexSetOp::SwapRemoveFull | IndexSetOp::ShiftRemoveFull => {
                        jsast::array(vec![jsast::id("$ni"), jsast::id("$ne")])
                    }
                    _ => jsast::id("$ne"),
                };
                stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            }
            stmts
        }
        IndexSetOp::Iter | IndexSetOp::IntoIter => {
            check_iter_return_kv(cx, k_desc.id, None)?;
            vec![
                jsast::const_("$na", a_expr),
                jsast::ret(jsast::object_of(vec![
                    ("a", jsast::id("$na")),
                    ("i", jsast::num(0)),
                    ("e", jsast::member(jsast::id("$na"), "length")),
                ])),
            ]
        }
        IndexSetOp::Clone => {
            if cx.table.peeled(cx.sig.result) != set_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            let cloned_k = emit_clone_value_expr(
                cx,
                k_desc,
                jsast::index(jsast::id("$src"), jsast::id("$nj")),
                set_elem_ref(jsast::id("$src"), jsast::id("$nj"), k_desc),
                ord_helpers.key_clone.as_ref(),
                &mut refs,
            )?;
            let mut body = vec![jsast::const_("$ck", cloned_k)];
            let mut upsert_stmts = emit_upsert_key_stmts(
                cx,
                &k_plan,
                &jsast::id("$nm"),
                &jsast::id("$ck"),
                ord_helpers,
                &mut helpers,
                &mut refs,
            )?;
            upsert_stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$nm"),
                "set",
                vec![jsast::id("$nmk"), jsast::member(jsast::id("$na"), "length")],
            )));
            upsert_stmts.push(jsast::expr_stmt(jsast::method_call(
                jsast::id("$na"),
                "push",
                vec![jsast::id("$ck")],
            )));
            body.extend(wrap_clone_upsert_cleanup(
                &k_plan,
                upsert_stmts,
                k_desc,
                None,
                ord_helpers,
                &mut helpers,
                &mut refs,
            ));
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::id("$nj"),
                jsast::num(1),
            )));
            let clone_loop = jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::id("$nj"),
                    jsast::member(jsast::id("$src"), "length"),
                ),
                body,
            );
            let mut stmts = vec![
                jsast::const_("$nm", jsast::new(jsast::id("Map"), vec![])),
                jsast::const_("$na", jsast::array(vec![])),
                jsast::const_("$src", a_expr),
                jsast::let_("$nj", jsast::num(0)),
            ];
            if ord_helpers.key_drop.is_some() {
                helpers.insert("js_abort");
                let mut cleanup = emit_array_drop_loop(
                    jsast::id("$na"),
                    jsast::num(0),
                    jsast::member(jsast::id("$na"), "length"),
                    false,
                    true,
                    k_desc,
                    None,
                    ord_helpers.key_drop.as_ref(),
                    None,
                    &mut helpers,
                    &mut refs,
                );
                cleanup.push(jsast::throw(jsast::id("$ncx")));
                stmts.push(Stmt::TryCatch {
                    body: vec![clone_loop],
                    binding: "$ncx".to_owned(),
                    handler: cleanup,
                });
            } else {
                stmts.push(clone_loop);
            }
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("m", jsast::id("$nm")),
                ("a", jsast::id("$na")),
            ])));
            stmts
        }
    };

    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

// ---------------------------------------------------------------------------
// 4. Shared `{ a, i, e }` Iterator Lowering for LinkedHashMap, IndexMap, IndexSet
// ---------------------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table covering all iterator trait methods for map/set iterators"
)]
pub(crate) fn rewrite_ordered_iter(
    cx: &LowerCx<'_>,
    iter_kind: OrderedIterKind,
    op: OrderedIterOp,
    map_ty: TypeId,
    ord_helpers: &OrderedMapHelpers,
) -> Result<CollectionRewrite, SemanticDecline> {
    let expected_params = match op {
        OrderedIterOp::Default => 0,
        OrderedIterOp::Next
        | OrderedIterOp::NextBack
        | OrderedIterOp::SizeHint
        | OrderedIterOp::Len
        | OrderedIterOp::Count
        | OrderedIterOp::Clone
        | OrderedIterOp::Drop => 1,
        OrderedIterOp::Nth | OrderedIterOp::NthBack => 2,
    };
    validate_abi_params(cx, expected_params)?;

    let is_set = matches!(
        iter_kind,
        OrderedIterKind::SetIter | OrderedIterKind::SetIntoIter
    );
    let is_owning = matches!(
        iter_kind,
        OrderedIterKind::MapIntoIter | OrderedIterKind::SetIntoIter
    );

    let iter_ty = match op {
        OrderedIterOp::Default => cx.sig.result,
        OrderedIterOp::Count => check_recv_ref(cx, None)?,
        OrderedIterOp::Drop => check_drop_recv(cx)?,
        OrderedIterOp::SizeHint | OrderedIterOp::Len | OrderedIterOp::Clone => {
            check_recv_ref(cx, Some(false))?
        }
        OrderedIterOp::Next
        | OrderedIterOp::NextBack
        | OrderedIterOp::Nth
        | OrderedIterOp::NthBack => check_recv_ref(cx, Some(true))?,
    };
    let iter_desc = type_get(cx.table, cx.table.peeled(iter_ty))?;
    if !iter_desc.layout.sized
        || iter_desc.layout.zst
        || iter_desc.meta.candidate != RepresentationCandidate::MapIter
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }

    let map_desc = type_get(cx.table, cx.table.peeled(map_ty))?;
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let raw_k_ty = *args.first().ok_or(SemanticDecline::UnknownElementLayout)?;
    let k_desc = type_get(cx.table, cx.table.peeled(raw_k_ty))?;
    let (raw_v_ty, v_desc) = if is_set {
        (None, None)
    } else {
        let vt = *args.get(1).ok_or(SemanticDecline::UnknownElementLayout)?;
        (Some(vt), Some(check_val_desc(cx.table, vt)?))
    };
    check_drop_glue_availability(cx, raw_k_ty, raw_v_ty, ord_helpers)?;

    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let recv = jsast::id("$native0");

    let item_payload_expected = || -> ExpectedOptionPayload {
        match iter_kind {
            OrderedIterKind::MapIter => ExpectedOptionPayload::RefPair {
                first: k_desc.id,
                second: v_desc.expect("map iter value").id,
            },
            OrderedIterKind::MapKeys | OrderedIterKind::SetIter => ExpectedOptionPayload::Ref {
                pointee: k_desc.id,
                mutable: false,
            },
            OrderedIterKind::MapValues => ExpectedOptionPayload::Ref {
                pointee: v_desc.expect("map values").id,
                mutable: false,
            },
            OrderedIterKind::MapIntoIter => ExpectedOptionPayload::ValuePair {
                first: k_desc.id,
                second: v_desc.expect("map into_iter").id,
            },
            OrderedIterKind::SetIntoIter => ExpectedOptionPayload::Value(k_desc.id),
        }
    };

    let build_item_expr = |idx_expr: Expr| -> Expr {
        let arr = jsast::member(recv.clone(), "a");
        match iter_kind {
            OrderedIterKind::MapIter => jsast::array(vec![
                entry_key_ref(jsast::id("$ne"), k_desc),
                entry_val_ref(jsast::id("$ne"), v_desc.expect("map iter")),
            ]),
            OrderedIterKind::MapKeys => entry_key_ref(jsast::id("$ne"), k_desc),
            OrderedIterKind::MapValues => {
                entry_val_ref(jsast::id("$ne"), v_desc.expect("map values"))
            }
            OrderedIterKind::MapIntoIter | OrderedIterKind::SetIntoIter => jsast::id("$ne"),
            OrderedIterKind::SetIter => set_elem_ref(arr, idx_expr, k_desc),
        }
    };

    let statements = match op {
        OrderedIterOp::Next | OrderedIterOp::NextBack => {
            let reverse = op == OrderedIterOp::NextBack;
            let (none_idx, some_idx, some_field) = option_layout(cx, item_payload_expected())?;
            let mut stmts = vec![jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(recv.clone(), "i"),
                    jsast::member(recv.clone(), "e"),
                ),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            )];
            if reverse {
                stmts.push(jsast::const_(
                    "$ni",
                    jsast::binary(BinOp::Sub, jsast::member(recv.clone(), "e"), jsast::num(1)),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "e"),
                    jsast::id("$ni"),
                ));
            } else {
                stmts.push(jsast::const_("$ni", jsast::member(recv.clone(), "i")));
                stmts.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "i"),
                    jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                ));
            }
            if iter_kind != OrderedIterKind::SetIter {
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::member(recv.clone(), "a"), jsast::id("$ni")),
                ));
            }
            let payload = build_item_expr(jsast::id("$ni"));
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        OrderedIterOp::Nth | OrderedIterOp::NthBack => {
            let reverse = op == OrderedIterOp::NthBack;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            let (none_idx, some_idx, some_field) = option_layout(cx, item_payload_expected())?;
            let needs_drop =
                is_owning && (ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some());
            let mut stmts = vec![
                jsast::const_(
                    "$rem",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(recv.clone(), "e"),
                        jsast::member(recv.clone(), "i"),
                    ),
                ),
                jsast::const_("$skip", jsast::id("$native1")),
            ];
            let mut oob_body = Vec::new();
            if needs_drop {
                oob_body.push(jsast::const_("$ds", jsast::member(recv.clone(), "i")));
                oob_body.push(jsast::const_("$de", jsast::member(recv.clone(), "e")));
                oob_body.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "i"),
                    jsast::id("$de"),
                ));
                oob_body.extend(emit_array_drop_loop(
                    jsast::member(recv.clone(), "a"),
                    jsast::id("$ds"),
                    jsast::id("$de"),
                    reverse,
                    is_set,
                    k_desc,
                    v_desc,
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            } else {
                oob_body.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "i"),
                    jsast::member(recv.clone(), "e"),
                ));
            }
            oob_body.push(jsast::ret(none_expr(cx, none_idx)?));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Ge, jsast::id("$skip"), jsast::id("$rem")),
                oob_body,
            ));

            if reverse {
                stmts.push(jsast::const_("$de", jsast::member(recv.clone(), "e")));
                stmts.push(jsast::const_(
                    "$ni",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::binary(BinOp::Sub, jsast::id("$de"), jsast::id("$skip")),
                        jsast::num(1),
                    ),
                ));
                if needs_drop {
                    // Exclude only the skipped tail `($ni + 1..$de)` before running drops so
                    // element `$ni` remains owned by the iterator if a skipped drop panics.
                    stmts.push(jsast::assign_stmt(
                        jsast::member(recv.clone(), "e"),
                        jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                    ));
                    stmts.push(jsast::if_(
                        jsast::binary(BinOp::Gt, jsast::id("$skip"), jsast::num(0)),
                        emit_array_drop_loop(
                            jsast::member(recv.clone(), "a"),
                            jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                            jsast::id("$de"),
                            true,
                            is_set,
                            k_desc,
                            v_desc,
                            ord_helpers.key_drop.as_ref(),
                            ord_helpers.val_drop.as_ref(),
                            &mut helpers,
                            &mut refs,
                        ),
                    ));
                }
                stmts.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "e"),
                    jsast::id("$ni"),
                ));
            } else {
                stmts.push(jsast::const_("$ds", jsast::member(recv.clone(), "i")));
                stmts.push(jsast::const_(
                    "$ni",
                    jsast::binary(BinOp::Add, jsast::id("$ds"), jsast::id("$skip")),
                ));
                if needs_drop {
                    // Advance past only the skipped prefix `[$ds..$ni)` before running drops so
                    // element `$ni` remains owned by the iterator if a skipped drop panics.
                    stmts.push(jsast::assign_stmt(
                        jsast::member(recv.clone(), "i"),
                        jsast::id("$ni"),
                    ));
                    stmts.push(jsast::if_(
                        jsast::binary(BinOp::Gt, jsast::id("$skip"), jsast::num(0)),
                        emit_array_drop_loop(
                            jsast::member(recv.clone(), "a"),
                            jsast::id("$ds"),
                            jsast::id("$ni"),
                            false,
                            is_set,
                            k_desc,
                            v_desc,
                            ord_helpers.key_drop.as_ref(),
                            ord_helpers.val_drop.as_ref(),
                            &mut helpers,
                            &mut refs,
                        ),
                    ));
                }
                stmts.push(jsast::assign_stmt(
                    jsast::member(recv.clone(), "i"),
                    jsast::binary(BinOp::Add, jsast::id("$ni"), jsast::num(1)),
                ));
            }
            if iter_kind != OrderedIterKind::SetIter {
                stmts.push(jsast::const_(
                    "$ne",
                    jsast::index(jsast::member(recv.clone(), "a"), jsast::id("$ni")),
                ));
            }
            let payload = build_item_expr(jsast::id("$ni"));
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            stmts
        }
        OrderedIterOp::SizeHint => {
            let (hi_ty, some_idx, some_field) = size_hint_layout(cx)?;
            let hi_some = some_expr_for(cx, hi_ty, some_idx, some_field, jsast::id("$nl"))?;
            vec![
                jsast::const_(
                    "$nl",
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(recv.clone(), "e"),
                        jsast::member(recv, "i"),
                    ),
                ),
                jsast::ret(jsast::array(vec![jsast::id("$nl"), hi_some])),
            ]
        }
        OrderedIterOp::Len => {
            check_usize_return(cx)?;
            vec![jsast::ret(jsast::binary(
                BinOp::Sub,
                jsast::member(recv.clone(), "e"),
                jsast::member(recv, "i"),
            ))]
        }
        OrderedIterOp::Count => {
            check_usize_return(cx)?;
            let mut stmts = vec![jsast::const_(
                "$nl",
                jsast::binary(
                    BinOp::Sub,
                    jsast::member(recv.clone(), "e"),
                    jsast::member(recv.clone(), "i"),
                ),
            )];
            if is_owning && (ord_helpers.key_drop.is_some() || ord_helpers.val_drop.is_some()) {
                stmts.extend(emit_array_drop_loop(
                    jsast::member(recv.clone(), "a"),
                    jsast::member(recv.clone(), "i"),
                    jsast::member(recv, "e"),
                    false,
                    is_set,
                    k_desc,
                    v_desc,
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                ));
            }
            stmts.push(jsast::ret(jsast::id("$nl")));
            stmts
        }
        OrderedIterOp::Clone => {
            if is_owning {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
            if cx.table.peeled(cx.sig.result) != iter_desc.id {
                return Err(SemanticDecline::WrongReturnType);
            }
            vec![jsast::ret(jsast::object_of(vec![
                ("a", jsast::member(recv.clone(), "a")),
                ("i", jsast::member(recv.clone(), "i")),
                ("e", jsast::member(recv, "e")),
            ]))]
        }
        OrderedIterOp::Default => vec![jsast::ret(jsast::object_of(vec![
            ("a", jsast::array(vec![])),
            ("i", jsast::num(0)),
            ("e", jsast::num(0)),
        ]))],
        OrderedIterOp::Drop => {
            super::legality_unit_return(cx)?;
            if !is_owning || (ord_helpers.key_drop.is_none() && ord_helpers.val_drop.is_none()) {
                vec![jsast::ret_void()]
            } else {
                let mut stmts = emit_array_drop_loop(
                    jsast::member(recv.clone(), "a"),
                    jsast::member(recv.clone(), "i"),
                    jsast::member(recv, "e"),
                    true,
                    is_set,
                    k_desc,
                    v_desc,
                    ord_helpers.key_drop.as_ref(),
                    ord_helpers.val_drop.as_ref(),
                    &mut helpers,
                    &mut refs,
                );
                stmts.push(jsast::ret_void());
                stmts
            }
        }
    };

    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

/// Checks whether `desc` is a 32-bit unsigned integer type (`usize`).
#[allow(dead_code, reason = "helper used by unit tests")]
pub(crate) fn is_valid_usize_bits(desc: &TypeDescriptor) -> bool {
    unsigned_bits(desc).is_ok_and(|b| b > 0 && b <= 32)
}

#[allow(dead_code, reason = "keeps UnOp import clean for future unary ops")]
const _USE_UNOP: Option<UnOp> = None;

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, Signature};
    use rcgjs_object::jir::types::{
        FieldDescriptor, IntFacts, IntRepr, JsFacts, LayoutFacts, PointerForm, TypeMeta,
        VariantDescriptor,
    };
    use test_node::Node;

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    fn mk_ref(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
        let is_indirect = interns.types.get(pointee).is_some_and(|d| d.js.is_indirect);
        let mut r = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
        r.js.pointer_form = Some(if is_indirect {
            PointerForm::Thin
        } else {
            PointerForm::Slot
        });
        interns.types.insert(r);
        TypeId(id)
    }

    fn mk_option(interns: &mut Interns, id: u128, payload: TypeId, repr: EnumRepr) -> TypeId {
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let f0 = interns.intern_str("_0");
        let is_indirect = matches!(repr, EnumRepr::Tag { fieldless: false });
        let mut opt = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                form: NominalForm::Enum,
                args: vec![payload],
                variants: vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: payload,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            8,
            is_indirect,
        );
        opt.js.enum_repr = Some(repr);
        interns.types.insert(opt);
        TypeId(id)
    }

    fn mk_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(arguments.len()).unwrap(),
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn emit_fn(name: &str, rw: CollectionRewrite) -> String {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    }

    fn mk_native_string(interns: &mut Interns, id: u128) -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        d.meta.candidate = RepresentationCandidate::String;
        d.meta.allocator = AllocatorIdentity::Global;
        d.layout.needs_drop = true;
        interns.types.insert(d);
        TypeId(id)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test fixture constructs a 9-variant Yaml-like enum descriptor"
    )]
    fn mk_yaml_like_enum(
        interns: &mut Interns,
        id: u128,
        str_ty: TypeId,
        i64_ty: TypeId,
        bool_ty: TypeId,
        usize_ty: TypeId,
        vec_ty: TypeId,
        candidate: RepresentationCandidate,
    ) -> TypeId {
        let f0 = interns.intern_str("_0");
        let v = |interns: &mut Interns, name: &str, field_ty: Option<TypeId>, discr: i128| {
            let vname = interns.intern_str(name);
            VariantDescriptor {
                name: vname,
                fields: field_ty
                    .map(|ty| {
                        vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty,
                            offset: 0,
                        }]
                    })
                    .unwrap_or_default(),
                logical_discr: discr,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }
        };
        let variants = vec![
            v(interns, "Real", Some(str_ty), 0),
            v(interns, "Integer", Some(i64_ty), 1),
            v(interns, "String", Some(str_ty), 2),
            v(interns, "Boolean", Some(bool_ty), 3),
            v(interns, "Array", Some(vec_ty), 4),
            v(interns, "Alias", Some(usize_ty), 5),
            v(interns, "Null", None, 6),
            v(interns, "BadValue", None, 7),
        ];
        let mut desc = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                form: NominalForm::Enum,
                args: Vec::new(),
                variants,
                niche: None,
            },
            24,
            true,
        );
        desc.meta.candidate = candidate;
        desc.js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        interns.types.insert(desc);
        TypeId(id)
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end Node.js verification of LinkedHashMap with disjoint-domain StructuralEqEnum keys"
    )]
    fn linked_hash_map_structural_enum_key_order_and_cleanup_in_node() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let i64_ty = TypeId(4);
        let u32_ty = TypeId(5);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: true,
                bits: 64,
            },
            8,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let str_ty = mk_native_string(&mut interns, 10);
        let mut vec_desc = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty],
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        vec_desc.meta.candidate = RepresentationCandidate::Vec;
        vec_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(vec_desc);
        let vec_ty = TypeId(11);

        let yaml_ty = mk_yaml_like_enum(
            &mut interns,
            20,
            str_ty,
            i64_ty,
            bool_ty,
            usize_ty,
            vec_ty,
            RepresentationCandidate::StructuralEqEnum,
        );
        let yaml_ref = mk_ref(&mut interns, 21, yaml_ty, false);
        let u32_ref = mk_ref(&mut interns, 22, u32_ty, false);
        let u32_mut_ref = mk_ref(&mut interns, 23, u32_ty, true);

        let mut map_desc = mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 30,
                },
                form: NominalForm::Struct,
                args: vec![yaml_ty, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            32,
            true,
        );
        map_desc.meta.candidate = RepresentationCandidate::LinkedHashMap;
        map_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(map_desc);
        let map_ty = TypeId(30);
        let map_ref = mk_ref(&mut interns, 31, map_ty, false);
        let map_mut_ref = mk_ref(&mut interns, 32, map_ty, true);

        let mut iter_desc = mk_desc(
            35,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 35,
                },
                form: NominalForm::Struct,
                args: vec![yaml_ty, u32_ty],
                variants: Vec::new(),
                niche: None,
            },
            16,
            true,
        );
        iter_desc.meta.candidate = RepresentationCandidate::MapIter;
        interns.types.insert(iter_desc);
        let iter_ty = TypeId(35);
        let iter_mut_ref = mk_ref(&mut interns, 36, iter_ty, true);

        let kv_ref = TypeId(40);
        interns.types.insert(mk_desc(
            40,
            TypeKind::Tuple(vec![yaml_ref, u32_ref]),
            8,
            true,
        ));
        let kv_val = TypeId(41);
        interns.types.insert(mk_desc(
            41,
            TypeKind::Tuple(vec![yaml_ty, u32_ty]),
            28,
            true,
        ));

        let opt_u32 = mk_option(&mut interns, 50, u32_ty, EnumRepr::Tag { fieldless: false });
        let opt_u32_ref = mk_option(
            &mut interns,
            51,
            u32_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let opt_u32_mut_ref = mk_option(
            &mut interns,
            52,
            u32_mut_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let opt_kv_ref = mk_option(
            &mut interns,
            53,
            kv_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let opt_kv_val = mk_option(
            &mut interns,
            54,
            kv_val,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );

        let req = analyze_ordered_key(&interns.types, &interns, yaml_ty, true, true, false)
            .expect("StructuralEqEnum key must be accepted");
        assert!(req.needs_key_eq, "Array variant requires K::eq");
        assert_eq!(req.symbol_count, 1, "Null->null, BadValue->$ym0");
        assert_eq!(req.side_symbol_count, 1, "Real side-map symbol");
        assert!(req.needs_complex_symbol, "Array complex-bucket symbol");

        let helpers = OrderedMapHelpers {
            key_eq: Some(JsName::new("yaml_eq".to_owned())),
            key_clone: Some(JsName::new("yaml_clone".to_owned())),
            val_clone: None,
            key_drop: None,
            val_drop: None,
            symbol_names: vec![JsName::new("$ym0".to_owned())],
            side_symbols: vec![JsName::new("$ym1".to_owned())],
            complex_symbol: Some(JsName::new("$ym2".to_owned())),
        };

        let rw = |op: LinkedMapOp, sig: Signature| {
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: true,
                fat_str: false,
            };
            rewrite_linked_map(&cx, op, &helpers).expect("rewrite_linked_map")
        };
        let rw_it = |op: OrderedIterOp, sig: Signature| {
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: true,
                fat_str: false,
            };
            rewrite_ordered_iter(&cx, OrderedIterKind::MapIter, op, map_ty, &helpers)
                .expect("rewrite_ordered_iter")
        };

        let fns = [
            emit_fn("lm_new", rw(LinkedMapOp::New, mk_sig(vec![], map_ty))),
            emit_fn(
                "lm_insert",
                rw(
                    LinkedMapOp::Insert,
                    mk_sig(vec![map_mut_ref, yaml_ty, u32_ty], opt_u32),
                ),
            ),
            emit_fn(
                "lm_replace",
                rw(
                    LinkedMapOp::Replace,
                    mk_sig(vec![map_mut_ref, yaml_ty, u32_ty], opt_u32),
                ),
            ),
            emit_fn(
                "lm_get",
                rw(
                    LinkedMapOp::Get,
                    mk_sig(vec![map_ref, yaml_ref], opt_u32_ref),
                ),
            ),
            emit_fn(
                "lm_get_mut",
                rw(
                    LinkedMapOp::GetMut,
                    mk_sig(vec![map_mut_ref, yaml_ref], opt_u32_mut_ref),
                ),
            ),
            emit_fn(
                "lm_remove",
                rw(
                    LinkedMapOp::Remove,
                    mk_sig(vec![map_mut_ref, yaml_ref], opt_u32),
                ),
            ),
            emit_fn(
                "lm_front",
                rw(LinkedMapOp::Front, mk_sig(vec![map_ref], opt_kv_ref)),
            ),
            emit_fn(
                "lm_back",
                rw(LinkedMapOp::Back, mk_sig(vec![map_ref], opt_kv_ref)),
            ),
            emit_fn(
                "lm_pop_front",
                rw(LinkedMapOp::PopFront, mk_sig(vec![map_mut_ref], opt_kv_val)),
            ),
            emit_fn(
                "lm_pop_back",
                rw(LinkedMapOp::PopBack, mk_sig(vec![map_mut_ref], opt_kv_val)),
            ),
            emit_fn(
                "lm_to_back",
                rw(
                    LinkedMapOp::ToBack,
                    mk_sig(vec![map_mut_ref, yaml_ref], opt_u32_mut_ref),
                ),
            ),
            emit_fn(
                "lm_clear",
                rw(LinkedMapOp::Clear, mk_sig(vec![map_mut_ref], unit)),
            ),
            emit_fn(
                "lm_clone",
                rw(LinkedMapOp::Clone, mk_sig(vec![map_ref], map_ty)),
            ),
            emit_fn(
                "lm_iter",
                rw(LinkedMapOp::Iter, mk_sig(vec![map_ref], iter_ty)),
            ),
            emit_fn(
                "lm_next",
                rw_it(OrderedIterOp::Next, mk_sig(vec![iter_mut_ref], opt_kv_ref)),
            ),
            emit_fn(
                "lm_next_back",
                rw_it(
                    OrderedIterOp::NextBack,
                    mk_sig(vec![iter_mut_ref], opt_kv_ref),
                ),
            ),
        ]
        .join("\n");

        let script = format!(
            r#"
const assert = require("assert");
Object.prototype.$s0 = 123;
Object.prototype.$c = 456;
Map.prototype.$s0 = 789;
Map.prototype.$c = 999;
const $ym0 = Symbol();
const $ym1 = Symbol();
const $ym2 = Symbol();
function yaml_eq(a, b) {{
    if (a.TAG !== b.TAG) return false;
    switch (a.TAG) {{
        case "Real": case "String": return a._0.s === b._0.s;
        case "Integer": case "Boolean": case "Alias": return a._0 === b._0;
        case "Array":
            return a._0.len === b._0.len && a._0.buf.slice(0, a._0.len).every((x, i) => x === b._0.buf[i]);
        default: return true;
    }}
}}
function yaml_clone(a) {{
    switch (a.TAG) {{
        case "Real": case "String": return {{ TAG: a.TAG, _0: {{ s: a._0.s, cap: a._0.s.length }} }};
        case "Integer": case "Boolean": case "Alias": return {{ TAG: a.TAG, _0: a._0 }};
        case "Array": return {{ TAG: "Array", _0: {{ buf: a._0.buf.slice(0, a._0.len), len: a._0.len }} }};
        default: return {{ TAG: a.TAG }};
    }}
}}
const yStr = s => ({{ TAG: "String", _0: {{ s, cap: s.length }} }});
const yReal = s => ({{ TAG: "Real", _0: {{ s, cap: s.length }} }});
const yInt = n => ({{ TAG: "Integer", _0: BigInt(n) }});
const yAlias = n => ({{ TAG: "Alias", _0: n }});
const yBool = b => ({{ TAG: "Boolean", _0: b }});
const yArr = xs => ({{ TAG: "Array", _0: {{ buf: xs.slice(), len: xs.length }} }});
const yNull = () => ({{ TAG: "Null" }});
const yBad = () => ({{ TAG: "BadValue" }});
{fns}

const m = lm_new();
const origStrKey = yStr("1");
const origRealKey = yReal("1");
const origArrKey = yArr([1, 2]);
assert.deepEqual(lm_insert(m, origStrKey, 10), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, origRealKey, 20), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, yInt(1), 30), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, yAlias(1), 40), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, yBool(true), 50), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, yNull(), 60), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, yBad(), 70), {{ TAG: "None" }});
assert.deepEqual(lm_insert(m, origArrKey, 80), {{ TAG: "None" }});
assert.equal(m.size, 8);

// Disjoint-domain lookups
assert.equal(lm_get(m, yStr("1")).$b[lm_get(m, yStr("1")).$o], 10);
assert.equal(lm_get(m, yReal("1")).$b[lm_get(m, yReal("1")).$o], 20);
assert.equal(lm_get(m, yInt(1)).$b[lm_get(m, yInt(1)).$o], 30);
assert.equal(lm_get(m, yAlias(1)).$b[lm_get(m, yAlias(1)).$o], 40);
assert.equal(lm_get(m, yBool(true)).$b[lm_get(m, yBool(true)).$o], 50);
assert.equal(lm_get(m, yNull()).$b[lm_get(m, yNull()).$o], 60);
assert.equal(lm_get(m, yBad()).$b[lm_get(m, yBad()).$o], 70);
assert.equal(lm_get(m, yArr([1, 2])).$b[lm_get(m, yArr([1, 2])).$o], 80);
assert.equal(lm_get(m, yArr([1, 3])), null);

// insert on existing key MUST move to back AND preserve old key object!
const dupStrKey = yStr("1");
assert.deepEqual(lm_insert(m, dupStrKey, 11), {{ TAG: "Some", _0: 10 }});
const backAfterInsert = lm_back(m);
assert.strictEqual(backAfterInsert[0], origStrKey); // old key preserved!
assert.equal(backAfterInsert[1].$b[backAfterInsert[1].$o], 11);
assert.strictEqual(lm_front(m)[0], origRealKey); // Real("1") is now front!

// replace on existing key MUST update IN PLACE (do NOT move to back!) and preserve old key!
const dupRealKey = yReal("1");
assert.deepEqual(lm_replace(m, dupRealKey, 21), {{ TAG: "Some", _0: 20 }});
assert.strictEqual(lm_front(m)[0], origRealKey); // STILL at front, old key preserved!
assert.equal(lm_front(m)[1].$b[lm_front(m)[1].$o], 21);

// to_back moves entry to back and returns mutable ref
const tb = lm_to_back(m, yReal("1"));
tb.$b[tb.$o] = 22;
assert.strictEqual(lm_back(m)[0], origRealKey);
assert.equal(lm_back(m)[1].$b[lm_back(m)[1].$o], 22);

// Clone independence (symbol-keyed side map $ym1 and complex bucket $ym2 must be independent)
const m2 = lm_clone(m);
assert.equal(m2.size, 8);
assert.deepEqual(lm_remove(m2, yArr([1, 2])), {{ TAG: "Some", _0: 80 }});
assert.equal(m2[$ym2].length, 0);
assert.equal(lm_get(m, yArr([1, 2])).$b[lm_get(m, yArr([1, 2])).$o], 80); // original intact!
assert.deepEqual(lm_remove(m2, yReal("1")), {{ TAG: "Some", _0: 22 }});
assert.equal(m2[$ym1].size, 0);
assert.equal(lm_get(m, yReal("1")).$b[lm_get(m, yReal("1")).$o], 22); // original intact!

// pop_back cleans up $ym1; pop_front works; clear cleans up $ym1 and $ym2
const pb = lm_pop_back(m);
assert.strictEqual(pb[0], origRealKey);
assert.equal(pb[1], 22);
assert.equal(m[$ym1].size, 0);
assert.equal(lm_get(m, yReal("1")), null);

// Iterator forward + backward order check
const it = lm_iter(m);
const first = lm_next(it);
const last = lm_next_back(it);
assert.equal(first[0].TAG, "Integer");
assert.strictEqual(last[0], origStrKey);

// Clear cleans side structures and allows clean reuse
lm_clear(m);
assert.equal(m.size, 0);
assert.equal(m[$ym1].size, 0);
assert.equal(m[$ym2].length, 0);
assert.equal(Object.prototype.$s0, 123);
assert.equal(Object.prototype.$c, 456);
assert.equal(lm_get(m, yArr([1, 2])), null);
assert.deepEqual(lm_insert(m, yArr([1, 2]), 99), {{ TAG: "None" }});
assert.equal(lm_get(m, yArr([1, 2])).$b[lm_get(m, yArr([1, 2])).$o], 99);
assert.deepEqual(lm_insert(m, yReal("1"), 100), {{ TAG: "None" }});
assert.equal(lm_get(m, yReal("1")).$b[lm_get(m, yReal("1")).$o], 100);

console.log("LINKED_HASH_MAP_ENUM_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "LINKED_HASH_MAP_ENUM_NODE_OK"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end Node.js verification of IndexMap and IndexSet swap_remove, shift_remove, and indexing"
    )]
    fn index_map_and_set_swap_shift_and_indexing_in_node() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let u32_ty = TypeId(4);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let str_ty = mk_native_string(&mut interns, 10);
        let str_ref = mk_ref(&mut interns, 11, str_ty, false);
        let u32_ref = mk_ref(&mut interns, 12, u32_ty, false);
        let u32_mut_ref = mk_ref(&mut interns, 13, u32_ty, true);

        let mut imap_desc = mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 20,
                },
                form: NominalForm::Struct,
                args: vec![str_ty, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        imap_desc.meta.candidate = RepresentationCandidate::IndexMap;
        imap_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(imap_desc);
        let imap_ty = TypeId(20);
        let imap_ref = mk_ref(&mut interns, 21, imap_ty, false);
        let imap_mut_ref = mk_ref(&mut interns, 22, imap_ty, true);

        let mut iset_desc = mk_desc(
            25,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 25,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        iset_desc.meta.candidate = RepresentationCandidate::IndexSet;
        iset_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(iset_desc);
        let iset_ty = TypeId(25);
        let iset_ref = mk_ref(&mut interns, 26, iset_ty, false);
        let iset_mut_ref = mk_ref(&mut interns, 27, iset_ty, true);

        let opt_u32 = mk_option(&mut interns, 40, u32_ty, EnumRepr::Tag { fieldless: false });
        let opt_u32_ref = mk_option(
            &mut interns,
            41,
            u32_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let opt_usize = mk_option(
            &mut interns,
            42,
            usize_ty,
            EnumRepr::Tag { fieldless: false },
        );
        let kv_ref = TypeId(43);
        interns.types.insert(mk_desc(
            43,
            TypeKind::Tuple(vec![str_ref, u32_ref]),
            8,
            true,
        ));
        let opt_kv_ref = mk_option(
            &mut interns,
            44,
            kv_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let kv_mut_ref = TypeId(45);
        interns.types.insert(mk_desc(
            45,
            TypeKind::Tuple(vec![str_ref, u32_mut_ref]),
            8,
            true,
        ));
        let opt_kv_mut_ref = mk_option(
            &mut interns,
            46,
            kv_mut_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let ins_full_res = TypeId(47);
        interns.types.insert(mk_desc(
            47,
            TypeKind::Tuple(vec![usize_ty, opt_u32]),
            12,
            true,
        ));
        let set_ins_full_res = TypeId(48);
        interns.types.insert(mk_desc(
            48,
            TypeKind::Tuple(vec![usize_ty, bool_ty]),
            8,
            true,
        ));

        let helpers = OrderedMapHelpers::default();
        let rw_m = |op: IndexMapOp, sig: Signature| {
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: true,
                fat_str: false,
            };
            rewrite_index_map(&cx, op, &helpers).expect("rewrite_index_map")
        };
        let rw_s = |op: IndexSetOp, sig: Signature| {
            let cx = LowerCx {
                semantic: BodySemantic::Ordinary,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: true,
                native_vec_enabled: true,
                fat_str: false,
            };
            rewrite_index_set(&cx, op, &helpers).expect("rewrite_index_set")
        };

        let fns = [
            emit_fn("im_new", rw_m(IndexMapOp::New, mk_sig(vec![], imap_ty))),
            emit_fn(
                "im_insert",
                rw_m(
                    IndexMapOp::Insert,
                    mk_sig(vec![imap_mut_ref, str_ty, u32_ty], opt_u32),
                ),
            ),
            emit_fn(
                "im_insert_full",
                rw_m(
                    IndexMapOp::InsertFull,
                    mk_sig(vec![imap_mut_ref, str_ty, u32_ty], ins_full_res),
                ),
            ),
            emit_fn(
                "im_get",
                rw_m(
                    IndexMapOp::Get,
                    mk_sig(vec![imap_ref, str_ref], opt_u32_ref),
                ),
            ),
            emit_fn(
                "im_get_index",
                rw_m(
                    IndexMapOp::GetIndex,
                    mk_sig(vec![imap_ref, usize_ty], opt_kv_ref),
                ),
            ),
            emit_fn(
                "im_get_index_mut",
                rw_m(
                    IndexMapOp::GetIndexMut,
                    mk_sig(vec![imap_mut_ref, usize_ty], opt_kv_mut_ref),
                ),
            ),
            emit_fn(
                "im_get_index_of",
                rw_m(
                    IndexMapOp::GetIndexOf,
                    mk_sig(vec![imap_ref, str_ref], opt_usize),
                ),
            ),
            emit_fn(
                "im_swap_remove",
                rw_m(
                    IndexMapOp::SwapRemove,
                    mk_sig(vec![imap_mut_ref, str_ref], opt_u32),
                ),
            ),
            emit_fn(
                "im_shift_remove",
                rw_m(
                    IndexMapOp::ShiftRemove,
                    mk_sig(vec![imap_mut_ref, str_ref], opt_u32),
                ),
            ),
            emit_fn("is_new", rw_s(IndexSetOp::New, mk_sig(vec![], iset_ty))),
            emit_fn(
                "is_insert",
                rw_s(
                    IndexSetOp::Insert,
                    mk_sig(vec![iset_mut_ref, u32_ty], bool_ty),
                ),
            ),
            emit_fn(
                "is_insert_full",
                rw_s(
                    IndexSetOp::InsertFull,
                    mk_sig(vec![iset_mut_ref, u32_ty], set_ins_full_res),
                ),
            ),
            emit_fn(
                "is_get_index",
                rw_s(
                    IndexSetOp::GetIndex,
                    mk_sig(vec![iset_ref, usize_ty], opt_u32_ref),
                ),
            ),
            emit_fn(
                "is_swap_remove",
                rw_s(
                    IndexSetOp::SwapRemove,
                    mk_sig(vec![iset_mut_ref, u32_ref], bool_ty),
                ),
            ),
            emit_fn(
                "is_shift_remove",
                rw_s(
                    IndexSetOp::ShiftRemove,
                    mk_sig(vec![iset_mut_ref, u32_ref], bool_ty),
                ),
            ),
            emit_fn(
                "is_swap_take",
                rw_s(
                    IndexSetOp::SwapTake,
                    mk_sig(vec![iset_mut_ref, u32_ref], opt_u32),
                ),
            ),
        ]
        .join("\n");

        let script = format!(
            r#"
const assert = require("assert");
const S = s => ({{ s, cap: s.length }});
{fns}

// 1. IndexMap: in-place update preserving index & old key, swap_remove vs shift_remove
const m = im_new();
const kA = S("a"), kB = S("b"), kC = S("c"), kD = S("d");
assert.deepEqual(im_insert(m, kA, 1), {{ TAG: "None" }});
assert.deepEqual(im_insert(m, kB, 2), {{ TAG: "None" }});
assert.deepEqual(im_insert(m, kC, 3), {{ TAG: "None" }});
assert.deepEqual(im_insert(m, kD, 4), {{ TAG: "None" }});

// Existing insert updates in place at index 1 and keeps kB object identity!
assert.deepEqual(im_insert_full(m, S("b"), 20), [1, {{ TAG: "Some", _0: 2 }}]);
assert.strictEqual(im_get_index(m, 1)[0], kB);
assert.equal(im_get_index(m, 1)[1].$b[im_get_index(m, 1)[1].$o], 20);

// Mutate via get_index_mut
const gim = im_get_index_mut(m, 2);
gim[1].$b[gim[1].$o] = 30;
assert.equal(im_get(m, S("c")).$b[im_get(m, S("c")).$o], 30);

// swap_remove("b") at index 1 swaps last ("d") into index 1 -> ["a", "d", "c"]!
assert.deepEqual(im_swap_remove(m, S("b")), {{ TAG: "Some", _0: 20 }});
assert.deepEqual(im_get_index_of(m, S("d")), {{ TAG: "Some", _0: 1 }});
assert.deepEqual(im_get_index_of(m, S("c")), {{ TAG: "Some", _0: 2 }});
assert.equal(im_get_index(m, 1)[0].s, "d");
assert.equal(im_get_index(m, 3), null);

// shift_remove("a") at index 0 shifts trailing elements -> ["d", "c"]!
assert.deepEqual(im_shift_remove(m, S("a")), {{ TAG: "Some", _0: 1 }});
assert.deepEqual(im_get_index_of(m, S("d")), {{ TAG: "Some", _0: 0 }});
assert.deepEqual(im_get_index_of(m, S("c")), {{ TAG: "Some", _0: 1 }});
assert.equal(im_get_index(m, 0)[0].s, "d");
assert.equal(im_get_index(m, 1)[0].s, "c");

// 2. IndexSet<u32>
const s = is_new();
assert.equal(is_insert(s, 10), true);
assert.equal(is_insert(s, 20), true);
assert.equal(is_insert(s, 30), true);
assert.equal(is_insert(s, 40), true);
assert.deepEqual(is_insert_full(s, 20), [1, false]);
// swap_remove(20) -> [10, 40, 30]
assert.equal(is_swap_remove(s, {{ $b: [20], $o: 0 }}), true);
assert.equal(is_get_index(s, 1).$b[is_get_index(s, 1).$o], 40);
// shift_remove(10) -> [40, 30]
assert.equal(is_shift_remove(s, {{ $b: [10], $o: 0 }}), true);
assert.equal(is_get_index(s, 0).$b[is_get_index(s, 0).$o], 40);
assert.equal(is_get_index(s, 1).$b[is_get_index(s, 1).$o], 30);
// swap_take(40) -> [30]
assert.deepEqual(is_swap_take(s, {{ $b: [40], $o: 0 }}), {{ TAG: "Some", _0: 40 }});
assert.equal(is_get_index(s, 0).$b[is_get_index(s, 0).$o], 30);
assert.equal(is_get_index(s, 1), null);

console.log("INDEX_MAP_SET_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "INDEX_MAP_SET_NODE_OK"
        );
    }

    #[test]
    fn ordered_hash_map_fail_closed_negative_cases() {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let i64_ty = TypeId(4);
        let u32_ty = TypeId(5);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: true,
                bits: 64,
            },
            8,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let str_ty = mk_native_string(&mut interns, 10);
        let u32_ref = mk_ref(&mut interns, 12, u32_ty, false);
        let opt_u32_ref = mk_option(
            &mut interns,
            13,
            u32_ref,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let opt_u32 = mk_option(&mut interns, 14, u32_ty, EnumRepr::Tag { fieldless: false });

        // 1. Non-StructuralEqEnum key must fail closed!
        let bad_enum_ty = mk_yaml_like_enum(
            &mut interns,
            20,
            str_ty,
            i64_ty,
            bool_ty,
            usize_ty,
            str_ty,
            RepresentationCandidate::None,
        );
        assert!(
            analyze_ordered_key(&interns.types, &interns, bad_enum_ty, true, true, false).is_err(),
            "enum without RepresentationCandidate::StructuralEqEnum must be rejected"
        );

        // 2. Custom hasher (`AllocatorIdentity::Custom`) must fail closed!
        let mut custom_map = mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 30,
                },
                form: NominalForm::Struct,
                args: vec![str_ty, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            32,
            true,
        );
        custom_map.meta.candidate = RepresentationCandidate::LinkedHashMap;
        custom_map.meta.allocator = AllocatorIdentity::Custom;
        interns.types.insert(custom_map);
        let sig_new = mk_sig(vec![], TypeId(30));
        let cx_custom = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_new,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            fat_str: false,
        };
        assert!(
            rewrite_linked_map(&cx_custom, LinkedMapOp::New, &OrderedMapHelpers::default())
                .is_err(),
            "custom hasher LinkedHashMap must fail closed"
        );

        // 3. Unsupported Borrow<Q> lookup coercion (`LinkedHashMap<String, u32>::get(&u32)`) must fail closed!
        let mut good_map = mk_desc(
            31,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 31,
                },
                form: NominalForm::Struct,
                args: vec![str_ty, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            32,
            true,
        );
        good_map.meta.candidate = RepresentationCandidate::LinkedHashMap;
        good_map.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(good_map);
        let good_map_ref = mk_ref(&mut interns, 32, TypeId(31), false);
        let sig_bad_borrow = mk_sig(vec![good_map_ref, u32_ref], opt_u32_ref);
        let cx_bad_borrow = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_bad_borrow,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            fat_str: false,
        };
        assert!(
            rewrite_linked_map(
                &cx_bad_borrow,
                LinkedMapOp::Get,
                &OrderedMapHelpers::default()
            )
            .is_err(),
            "unknown Borrow<Q> coercion must fail closed"
        );

        // 4. Missing key_eq helper when StructuralEqEnum has a complex variant must fail closed!
        let vec_ty = TypeId(15);
        let mut vec_desc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 15,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty],
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        vec_desc.meta.candidate = RepresentationCandidate::Vec;
        interns.types.insert(vec_desc);
        let good_enum = mk_yaml_like_enum(
            &mut interns,
            21,
            str_ty,
            i64_ty,
            bool_ty,
            usize_ty,
            vec_ty,
            RepresentationCandidate::StructuralEqEnum,
        );
        let mut enum_map = mk_desc(
            33,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 33,
                },
                form: NominalForm::Struct,
                args: vec![good_enum, u32_ty, unit],
                variants: Vec::new(),
                niche: None,
            },
            32,
            true,
        );
        enum_map.meta.candidate = RepresentationCandidate::LinkedHashMap;
        enum_map.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(enum_map);
        let enum_map_mut = mk_ref(&mut interns, 34, TypeId(33), true);
        let sig_ins = mk_sig(vec![enum_map_mut, good_enum, u32_ty], opt_u32);
        let cx_no_eq = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_ins,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: true,
            fat_str: false,
        };
        let missing_eq_helpers = OrderedMapHelpers {
            symbol_names: vec![JsName::new("$ym0".to_owned())],
            ..OrderedMapHelpers::default()
        };
        assert!(
            rewrite_linked_map(&cx_no_eq, LinkedMapOp::Insert, &missing_eq_helpers).is_err(),
            "missing K::eq helper for complex StructuralEqEnum variant must fail closed"
        );
    }
}
