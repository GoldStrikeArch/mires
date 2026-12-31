//! Layout-driven POD codec for generic `transmute`, `raw_eq`, and equal-size POD pointer views.
//!
//! Operates purely on [`TypeTable`] layout facts (byte size, field byte offsets, scalar kinds,
//! arrays, tuples, structs, fieldless enums, transparent/pattern wrappers, `MaybeUninit`,
//! `NonZero`, and niche enums). Emits zero code when unused, uses ES2018-safe `DataView`
//! little-endian byte packing/unpacking (32-bit word pairs for 64/128-bit `BigInt`s), and
//! automatically skips padding bytes in both `pod_transmute` and `pod_raw_eq`.

use std::collections::BTreeMap;

use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldDescriptor, FieldKey, FloatWidth, IntWidth, Niche,
    SpecializedEnumRepr, TypeId, TypeKind, TypeTable, VariantDescriptor, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::vocab::Types;

use super::ast_util::rt_member_expr;
use super::unsize::POINTER_BITS;
use super::{value, JsCx};

/// Maximum recursion depth for POD layout classification and emission.
const MAX_POD_DEPTH: usize = 24;

/// Parameter bound to the incoming source value in `pod_transmute`.
const POD_IN: &str = "$p";
/// Local holding the `DataView` over the scratch `ArrayBuffer`.
const POD_DV: &str = "$dv";

/// Leaf scalar representation within a POD layout.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PodScalar {
    Int {
        signed: bool,
        bits: u32,
    },
    Float {
        bits: u32,
    },
    Bool,
    Char,
    /// Fieldless enum whose JS value is its integer discriminant (`EnumRepr::Number`).
    NumberEnum {
        signed: bool,
        bits: u32,
    },
    /// Thin pointer (32-bit address on wasm32). Unpacking into raw/fn pointers produces a numeric
    /// address; unpacking into references is forbidden.
    ThinPtr {
        ty: TypeId,
        pointee: Option<TypeId>,
        is_ref: bool,
    },
}

/// How a field of a composite POD type is accessed on a JS value.
#[derive(Clone, Debug)]
pub(crate) enum PodFieldAccess {
    Name(String),
    Index(u32),
}

/// One non-ZST field inside a POD struct or tuple, with its exact Rust byte offset.
#[derive(Clone, Debug)]
pub(crate) struct PodField {
    pub access: PodFieldAccess,
    pub offset: u64,
    pub node: PodNode,
}

/// One non-ZST field inside the untagged variant of a niche-encoded POD enum, with its exact
/// Rust byte offset from the enum start.
#[derive(Clone, Debug)]
pub(crate) struct PodNicheField {
    pub key: FieldKey,
    pub offset: u64,
    pub node: PodNode,
}

/// Recursive byte-layout description of a POD (or POD + thin raw-pointer) Rust type.
#[derive(Clone, Debug)]
pub(crate) enum PodNode {
    Zst,
    Scalar(PodScalar),
    Array {
        elem: Box<PodNode>,
        elem_size: u64,
        length: u64,
    },
    Tuple {
        arity: usize,
        fields: Vec<PodField>,
    },
    Struct {
        zst_keys: Vec<String>,
        fields: Vec<PodField>,
    },
    /// Niche-encoded enum whose inhabited niche variants are ZST and whose untagged variant holds
    /// one or more non-ZST POD payload fields.
    NicheEnum {
        ty: TypeId,
        repr: EnumRepr,
        niche_bits: u32,
        niche_offset: u64,
        niche_variants: Vec<(u32, u128)>,
        untagged_variant: u32,
        untagged_zst_keys: Vec<String>,
        untagged_fields: Vec<PodNicheField>,
    },
    /// Fieldless enum with `physical_tag` recorded on every variant (`Tag` / `IntTag`).
    FieldlessEnum {
        ty: TypeId,
        tag_bytes: u8,
        variants: Vec<(u32, u128)>,
    },
    /// Homogeneous-byte `PodFlat` struct/tuple lowered to a flat `Uint8Array`/`Int8Array`.
    FlatBytes {
        signed: bool,
        length: u64,
    },
}

/// Controls which thin-pointer leaf kinds are accepted by [`classify_pod`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ThinPtrPolicy {
    /// Reject all pointers and references (strict pure-data POD).
    Forbid,
    /// Allow thin raw pointers and `fn(...)` pointers (safe to both pack and unpack as 32-bit
    /// addresses; forbids `&T`/`&mut T` references).
    RawAndFnOnly,
    /// Allow thin raw pointers, `fn(...)` pointers, and `&T`/`&mut T` references (valid for
    /// packing or `raw_eq`, never for unpacking raw bytes into references).
    AllowRefsForPack,
}

impl ThinPtrPolicy {
    const fn allows_raw_or_fn(self) -> bool {
        matches!(self, Self::RawAndFnOnly | Self::AllowRefsForPack)
    }

    const fn allows_refs(self) -> bool {
        matches!(self, Self::AllowRefsForPack)
    }
}

impl PodNode {
    /// Whether this node (and all its leaves) can be compared with JS `===` for bit-exact `raw_eq`.
    fn compares_strict_eq(&self) -> bool {
        match self {
            PodNode::Zst => true,
            PodNode::Scalar(
                PodScalar::Int { .. }
                | PodScalar::Bool
                | PodScalar::Char
                | PodScalar::NumberEnum { .. },
            ) => true,
            PodNode::FieldlessEnum { .. } => true,
            PodNode::NicheEnum {
                repr,
                untagged_fields,
                ..
            } => {
                repr.is_null_or_sentinel_niche()
                    && untagged_fields.len() == 1
                    && untagged_fields[0].node.compares_strict_eq()
            }
            PodNode::Scalar(PodScalar::Float { .. } | PodScalar::ThinPtr { .. })
            | PodNode::Array { .. }
            | PodNode::Tuple { .. }
            | PodNode::Struct { .. }
            | PodNode::FlatBytes { .. } => false,
        }
    }
}

/// Byte offset and bit width of the scalar holding an enum's niche tag, walking `niche.niche_field`.
pub(crate) fn niche_field_offset_and_width(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &Niche,
) -> Option<(u64, u32)> {
    niche_field_offset_and_width_at(table, variants, niche, 0)
}

fn niche_field_offset_and_width_at(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    niche: &Niche,
    depth: usize,
) -> Option<(u64, u32)> {
    enum StepFields<'a> {
        Fields(&'a [FieldDescriptor]),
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
    let mut offset = 0u64;
    let mut leaf_ty = None;
    for &step in &niche.niche_field {
        let next_ty = match step_fields {
            StepFields::Single(base) => {
                if step.as_u32() != 0 {
                    return None;
                }
                base
            }
            StepFields::Array(element, length) => {
                if u64::from(step.as_u32()) >= length {
                    return None;
                }
                let stride = value::size_of(table, element)?;
                offset = offset.checked_add(u64::from(step.as_u32()).checked_mul(stride)?)?;
                element
            }
            StepFields::Fields(fields) => {
                let field = fields.get(step.as_usize())?;
                offset = offset.checked_add(field.offset)?;
                field.ty
            }
        };
        leaf_ty = Some(next_ty);
        let desc = table.get(next_ty)?;
        step_fields = match &desc.kind {
            TypeKind::Pattern(base) => StepFields::Single(*base),
            TypeKind::Array { element, length } => StepFields::Array(*element, *length),
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants: inner_variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                if let EnumTagLayout::Niche(inner_niche) = tag_layout {
                    StepFields::Fields(
                        inner_variants
                            .get(inner_niche.untagged_variant)
                            .map_or(&[], |v| v.fields.as_slice()),
                    )
                } else {
                    let mut inhabited = inner_variants
                        .iter()
                        .filter(|v| !v.fields.iter().any(|f| value::is_uninhabited(table, f.ty)));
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
            _ => StepFields::Fields(desc.js.positional_fields()),
        };
    }
    let leaf = leaf_ty?;
    if let Some(TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants: inner_variants,
                tag_layout: EnumTagLayout::Niche(inner_niche),
                ..
            },
        ..
    }) = value::kind(table, table.peeled(leaf))
    {
        let (inner_off, bits) = niche_field_offset_and_width_at(
            table,
            inner_variants.as_slice(),
            inner_niche,
            depth + 1,
        )?;
        return Some((offset.checked_add(inner_off)?, bits));
    }
    let bits = value::niche_width(table, variants, niche)?;
    matches!(bits, 8 | 16 | 32 | 64 | 128).then_some((offset, bits))
}

/// Borrowed context threaded through recursive POD layout classification.
#[derive(Clone, Copy)]
struct PodClassifyCx<'a> {
    types: Types<'a>,
    policy: ThinPtrPolicy,
    pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
}

/// Classifies `ty` into a recursive [`PodNode`] layout tree, or `None` if `ty` has an
/// unrepresentable / non-POD shape (unsized, fat pointer, non-transparent union, multi-payload
/// enum, native `Vec`/`String`/`BTreeMap` carrier, or missing field offsets).
pub(crate) fn classify_pod_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ThinPtrPolicy,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<PodNode> {
    let cx = PodClassifyCx {
        types: Types { table, interns },
        policy,
        pod_flat,
    };
    classify_pod_at(cx, ty, 0)
}

#[cfg(test)]
pub(crate) fn classify_pod(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    policy: ThinPtrPolicy,
) -> Option<PodNode> {
    classify_pod_with_pod_flat(table, interns, ty, policy, None)
}

fn classify_pod_at(cx: PodClassifyCx<'_>, ty: TypeId, depth: usize) -> Option<PodNode> {
    if depth >= MAX_POD_DEPTH {
        return None;
    }
    let Types { table, interns } = cx.types;
    let policy = cx.policy;
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if !desc.layout.is_sized() {
        return None;
    }
    if desc.layout.is_zst() {
        return Some(PodNode::Zst);
    }
    let total_size = desc.layout.size()?;

    // Never reinterpret a type whose JS shape may be replaced by a native host/typed carrier.
    if desc.candidate().is_special_repr() {
        return None;
    }

    if let Some(size) = super::byte_layout_union::byte_layout_union_size_table(table, peeled) {
        if size != total_size {
            return None;
        }
        return Some(PodNode::FlatBytes {
            signed: false,
            length: size,
        });
    }

    if let Some(layout) = cx.pod_flat.and_then(|p| p.get(table, peeled)) {
        if layout.len != total_size {
            return None;
        }
        return Some(PodNode::FlatBytes {
            signed: layout.elem.signed(),
            length: layout.len,
        });
    }

    if let Some((signed, bits)) = table.int_info(peeled) {
        return matches!(bits, 8 | 16 | 32 | 64 | 128)
            .then_some(PodNode::Scalar(PodScalar::Int { signed, bits }));
    }

    match &desc.kind {
        TypeKind::Bool => Some(PodNode::Scalar(PodScalar::Bool)),
        TypeKind::Char => Some(PodNode::Scalar(PodScalar::Char)),
        TypeKind::Float(width @ (FloatWidth::F32 | FloatWidth::F64)) => {
            Some(PodNode::Scalar(PodScalar::Float { bits: width.bits() }))
        }
        TypeKind::FnPtr { .. } if policy.allows_raw_or_fn() && total_size == 4 => {
            Some(PodNode::Scalar(PodScalar::ThinPtr {
                ty: peeled,
                pointee: None,
                is_ref: false,
            }))
        }
        TypeKind::RawPointer { pointee, .. }
            if policy.allows_raw_or_fn()
                && total_size == 4
                && table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(PodNode::Scalar(PodScalar::ThinPtr {
                ty: peeled,
                pointee: Some(*pointee),
                is_ref: false,
            }))
        }
        TypeKind::Reference { pointee, .. }
            if policy.allows_refs()
                && total_size == 4
                && table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(PodNode::Scalar(PodScalar::ThinPtr {
                ty: peeled,
                pointee: Some(*pointee),
                is_ref: true,
            }))
        }
        TypeKind::Array { element, length } => {
            let elem_size = value::size_of(table, *element)?;
            if elem_size.checked_mul(*length) != Some(total_size) {
                return None;
            }
            let elem = classify_pod_at(cx, *element, depth + 1)?;
            Some(PodNode::Array {
                elem: Box::new(elem),
                elem_size,
                length: *length,
            })
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. } => {
            let positional = desc.js.positional_fields();
            if elems.is_empty() || positional.len() != elems.len() {
                return None;
            }
            let mut fields = Vec::with_capacity(elems.len());
            for (i, fdesc) in positional.iter().enumerate() {
                if table.is_zst(fdesc.ty) {
                    continue;
                }
                let fsize = value::size_of(table, fdesc.ty)?;
                if fdesc.offset.checked_add(fsize)? > total_size {
                    return None;
                }
                let idx = match fdesc.key {
                    FieldKey::Index(idx) => {
                        if (idx as usize) >= elems.len() {
                            return None;
                        }
                        idx
                    }
                    _ => i as u32,
                };
                let node = classify_pod_at(cx, fdesc.ty, depth + 1)?;
                fields.push(PodField {
                    access: PodFieldAccess::Index(idx),
                    offset: fdesc.offset,
                    node,
                });
            }
            Some(PodNode::Tuple {
                arity: elems.len(),
                fields,
            })
        }
        TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        } => {
            let mut fields = Vec::with_capacity(sfields.len());
            let mut zst_keys = Vec::new();
            for fdesc in sfields {
                let key = value::key_name(interns, fdesc.key)?;
                if table.is_zst(fdesc.ty) {
                    zst_keys.push(key);
                    continue;
                }
                let fsize = value::size_of(table, fdesc.ty)?;
                if fdesc.offset.checked_add(fsize)? > total_size {
                    return None;
                }
                let node = classify_pod_at(cx, fdesc.ty, depth + 1)?;
                fields.push(PodField {
                    access: PodFieldAccess::Name(key),
                    offset: fdesc.offset,
                    node,
                });
            }
            Some(PodNode::Struct { zst_keys, fields })
        }
        TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } => classify_pod_enum(
            cx,
            peeled,
            total_size,
            variants.as_slice(),
            tag_layout,
            depth,
        ),
        _ => None,
    }
}

fn classify_pod_enum(
    cx: PodClassifyCx<'_>,
    peeled: TypeId,
    total_size: u64,
    variants: &[VariantDescriptor],
    tag_layout: &EnumTagLayout,
    depth: usize,
) -> Option<PodNode> {
    let Types { table, interns } = cx.types;
    let enum_repr = table.enum_repr(peeled);
    if let Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) = enum_repr {
        if u64::from(width.bytes()) == total_size {
            return Some(PodNode::Scalar(PodScalar::NumberEnum {
                signed,
                bits: width.bits(),
            }));
        }
    }
    // Fieldless enum with physical direct tags on every variant.
    if let (
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true })
            | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
        ),
        EnumTagLayout::Direct(tag_width),
    ) = (enum_repr, tag_layout)
    {
        let tag_bytes = tag_width.bytes();
        if !variants.is_empty()
            && matches!(tag_bytes, 1 | 2 | 4)
            && u64::from(tag_bytes) == total_size
        {
            let entries = variants
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32, tag_width.truncate(v.logical_discr as u128)))
                .collect();
            return Some(PodNode::FieldlessEnum {
                ty: peeled,
                tag_bytes,
                variants: entries,
            });
        }
    }
    // Niche-encoded enum with ZST niche variants and one or more non-ZST POD payload fields.
    let EnumTagLayout::Niche(niche) = tag_layout else {
        return None;
    };
    let repr = enum_repr?;
    if matches!(
        repr,
        EnumRepr::Specialized(
            SpecializedEnumRepr::ErrBox { .. }
                | SpecializedEnumRepr::TypeofUnion(_)
                | SpecializedEnumRepr::TaggedInt(_)
        )
    ) {
        return None;
    }
    let (niche_offset, niche_bits) = niche_field_offset_and_width(table, variants, niche)?;
    if niche_offset.checked_add(u64::from(niche_bits / 8))? > total_size {
        return None;
    }
    let tags = value::niche_variant_tags(table, variants, niche, niche_bits)?;
    for &(vi, _) in &tags {
        let empty = variants.get(vi as usize)?;
        if empty.fields.iter().any(|f| !table.is_zst(f.ty)) {
            return None;
        }
        value::variant_tag(table, interns, peeled, vi)?;
        value::enum_value(table, interns, peeled, vi, Vec::new())?;
    }
    let untagged = variants.get(niche.untagged_variant.as_usize())?;
    let mut untagged_fields = Vec::with_capacity(untagged.fields.len());
    let mut untagged_zst_keys = Vec::new();
    for fdesc in &untagged.fields {
        if table.is_zst(fdesc.ty) {
            if !repr.is_null_or_sentinel_niche() {
                if let Some(key) = value::key_name(interns, fdesc.key) {
                    untagged_zst_keys.push(key);
                }
            }
            continue;
        }
        if !repr.is_null_or_sentinel_niche() && value::key_name(interns, fdesc.key).is_none() {
            return None;
        }
        let fsize = value::size_of(table, fdesc.ty)?;
        if fdesc.offset.checked_add(fsize)? > total_size {
            return None;
        }
        let node = classify_pod_at(cx, fdesc.ty, depth + 1)?;
        untagged_fields.push(PodNicheField {
            key: fdesc.key,
            offset: fdesc.offset,
            node,
        });
    }
    if untagged_fields.is_empty()
        || (repr.is_null_or_sentinel_niche() && untagged_fields.len() != 1)
    {
        return None;
    }
    Some(PodNode::NicheEnum {
        ty: peeled,
        repr,
        niche_bits,
        niche_offset,
        niche_variants: tags,
        untagged_variant: niche.untagged_variant.as_u32(),
        untagged_zst_keys,
        untagged_fields,
    })
}

/// Byte offset expression inside a `DataView`: either a compile-time constant or `dyn_expr + add`.
#[derive(Clone)]
enum OffExpr {
    Const(u64),
    Dyn(Expr, u64),
}

impl OffExpr {
    fn add_const(&self, delta: u64) -> Self {
        if delta == 0 {
            return self.clone();
        }
        match self {
            OffExpr::Const(c) => OffExpr::Const(c + delta),
            OffExpr::Dyn(e, c) => OffExpr::Dyn(e.clone(), c + delta),
        }
    }

    fn add_scaled(&self, idx: Expr, stride: u64) -> Self {
        let term = if stride == 1 {
            idx
        } else {
            jsast::binary(BinOp::Mul, idx, jsast::num(stride as f64))
        };
        match self {
            OffExpr::Const(c) => OffExpr::Dyn(term, *c),
            OffExpr::Dyn(e, c) => OffExpr::Dyn(jsast::binary(BinOp::Add, e.clone(), term), *c),
        }
    }

    fn to_expr(&self) -> Expr {
        match self {
            OffExpr::Const(c) => jsast::num(*c as f64),
            OffExpr::Dyn(e, 0) => e.clone(),
            OffExpr::Dyn(e, c) => jsast::binary(BinOp::Add, jsast::num(*c as f64), e.clone()),
        }
    }
}

/// Fresh local variable counter for one emitted `pod_transmute` IIFE body.
struct CodecGen<'a, 'b> {
    cx: &'a JsCx<'b>,
    next_id: u32,
}

impl<'a, 'b> CodecGen<'a, 'b> {
    fn new(cx: &'a JsCx<'b>) -> Self {
        Self { cx, next_id: 0 }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let n = self.next_id;
        self.next_id += 1;
        format!("${prefix}{n}")
    }

    fn bind_if_needed(&mut self, prefix: &str, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
        if matches!(expr, Expr::Ident(_)) {
            expr
        } else {
            let name = self.fresh(prefix);
            stmts.push(jsast::const_(name.clone(), expr));
            jsast::id(name)
        }
    }

    /// Emits `DataView` writes packing `val` (of layout `node`) at byte offset `off`.
    fn emit_pack(&mut self, stmts: &mut Vec<Stmt>, off: &OffExpr, node: &PodNode, val: Expr) {
        let dv = jsast::id(POD_DV);
        match node {
            PodNode::Zst => {}
            PodNode::Scalar(scalar) => match *scalar {
                PodScalar::Int { signed, bits, .. }
                | PodScalar::NumberEnum { signed, bits, .. } => {
                    self.emit_pack_int(stmts, off, signed, bits, val);
                }
                PodScalar::Float { bits } => {
                    let method = if bits == 32 {
                        "setFloat32"
                    } else {
                        "setFloat64"
                    };
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dv,
                        method,
                        vec![off.to_expr(), val, Expr::Bool(true)],
                    )));
                }
                PodScalar::Bool => {
                    let byte = jsast::cond(val, jsast::num(1), jsast::num(0));
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dv,
                        "setUint8",
                        vec![off.to_expr(), byte],
                    )));
                }
                PodScalar::Char => {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dv,
                        "setUint32",
                        vec![off.to_expr(), val, Expr::Bool(true)],
                    )));
                }
                PodScalar::ThinPtr {
                    pointee, is_ref, ..
                } => {
                    let addr = self.cx.pod_thin_ptr_addr(pointee, is_ref, val);
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dv,
                        "setUint32",
                        vec![off.to_expr(), addr, Expr::Bool(true)],
                    )));
                }
            },
            PodNode::Array {
                elem,
                elem_size,
                length,
            } => {
                if *length == 0 {
                    return;
                }
                let arr = self.bind_if_needed("pa", val, stmts);
                let idx_name = self.fresh("i");
                let idx = jsast::id(idx_name.clone());
                stmts.push(jsast::let_(idx_name.clone(), jsast::num(0)));
                let mut body = Vec::new();
                let elem_off = off.add_scaled(idx.clone(), *elem_size);
                self.emit_pack(&mut body, &elem_off, elem, jsast::index(arr, idx.clone()));
                body.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident(idx_name),
                    jsast::num(1),
                )));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, idx, jsast::num(*length as f64)),
                    body,
                ));
            }
            PodNode::Tuple { fields, .. } | PodNode::Struct { fields, .. } => {
                if fields.is_empty() {
                    return;
                }
                let base = if fields.len() == 1 {
                    val
                } else {
                    self.bind_if_needed("ps", val, stmts)
                };
                for field in fields {
                    let read = match &field.access {
                        PodFieldAccess::Name(name) => jsast::member(base.clone(), name.clone()),
                        PodFieldAccess::Index(idx) => {
                            jsast::index(base.clone(), jsast::num(f64::from(*idx)))
                        }
                    };
                    self.emit_pack(stmts, &off.add_const(field.offset), &field.node, read);
                }
            }
            PodNode::FieldlessEnum {
                ty,
                tag_bytes,
                variants,
            } => {
                let bound = self.bind_if_needed("pe", val, stmts);
                let Some((_, last_bits)) = variants.last() else {
                    return;
                };
                let mut expr = jsast::num(*last_bits as f64);
                for &(vi, raw_bits) in variants[..variants.len() - 1].iter().rev() {
                    if let Some(tag_lit) =
                        value::variant_tag(self.cx.table, self.cx.interns, *ty, vi)
                    {
                        expr = jsast::cond(
                            jsast::binary(BinOp::StrictEq, bound.clone(), tag_lit),
                            jsast::num(raw_bits as f64),
                            expr,
                        );
                    }
                }
                self.emit_pack_int(stmts, off, false, u32::from(*tag_bytes) * 8, expr);
            }
            PodNode::NicheEnum {
                ty,
                repr,
                niche_bits,
                niche_offset,
                niche_variants,
                untagged_fields,
                ..
            } => {
                let bound = self.bind_if_needed("pn", val, stmts);
                let mut else_stmts = Vec::new();
                if repr.is_null_or_sentinel_niche() {
                    let field = &untagged_fields[0];
                    self.emit_pack(
                        &mut else_stmts,
                        &off.add_const(field.offset),
                        &field.node,
                        bound.clone(),
                    );
                } else {
                    for field in untagged_fields {
                        let field_in = value::field_expr(self.cx.interns, bound.clone(), field.key);
                        self.emit_pack(
                            &mut else_stmts,
                            &off.add_const(field.offset),
                            &field.node,
                            field_in,
                        );
                    }
                }
                let mut cur = else_stmts;
                for &(vi, raw_bits) in niche_variants.iter().rev() {
                    let Some(tag_lit) = value::variant_tag(self.cx.table, self.cx.interns, *ty, vi)
                    else {
                        continue;
                    };
                    let mut then_stmts = Vec::new();
                    let raw_expr = if *niche_bits > 32 {
                        jsast::bigint(raw_bits)
                    } else {
                        jsast::num(raw_bits as f64)
                    };
                    self.emit_pack_int(
                        &mut then_stmts,
                        &off.add_const(*niche_offset),
                        false,
                        *niche_bits,
                        raw_expr,
                    );
                    let test = jsast::binary(
                        BinOp::StrictEq,
                        value::tag_expr(*repr, bound.clone()),
                        tag_lit,
                    );
                    cur = vec![jsast::if_else(test, then_stmts, cur)];
                }
                stmts.extend(cur);
            }
            PodNode::FlatBytes { signed, length } => {
                if *length == 0 {
                    return;
                }
                let arr = self.bind_if_needed("pa", val, stmts);
                let idx_name = self.fresh("i");
                let idx = jsast::id(idx_name.clone());
                stmts.push(jsast::let_(idx_name.clone(), jsast::num(0)));
                let elem_off = off.add_scaled(idx.clone(), 1);
                let mut body = Vec::new();
                self.emit_pack_int(
                    &mut body,
                    &elem_off,
                    *signed,
                    8,
                    jsast::index(arr, idx.clone()),
                );
                body.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident(idx_name),
                    jsast::num(1),
                )));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, idx, jsast::num(*length as f64)),
                    body,
                ));
            }
        }
    }

    fn emit_pack_int(
        &mut self,
        stmts: &mut Vec<Stmt>,
        off: &OffExpr,
        signed: bool,
        bits: u32,
        val: Expr,
    ) {
        let dv = jsast::id(POD_DV);
        match bits {
            8 => {
                let m = if signed { "setInt8" } else { "setUint8" };
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    dv,
                    m,
                    vec![off.to_expr(), val],
                )));
            }
            16 => {
                let m = if signed { "setInt16" } else { "setUint16" };
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    dv,
                    m,
                    vec![off.to_expr(), val, Expr::Bool(true)],
                )));
            }
            32 => {
                let m = if signed { "setInt32" } else { "setUint32" };
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    dv,
                    m,
                    vec![off.to_expr(), val, Expr::Bool(true)],
                )));
            }
            64 | 128 => {
                let bound = self.bind_if_needed("pb", val, stmts);
                let words = bits / 32;
                for w in 0..words {
                    let shifted = if w == 0 {
                        bound.clone()
                    } else {
                        jsast::binary(BinOp::Shr, bound.clone(), jsast::bigint(w * 32))
                    };
                    let u32_word = jsast::to_number(jsast::bigint_mask(false, 32, shifted));
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        dv.clone(),
                        "setUint32",
                        vec![
                            off.add_const(u64::from(w) * 4).to_expr(),
                            u32_word,
                            Expr::Bool(true),
                        ],
                    )));
                }
            }
            _ => unreachable!("validated integer bit width"),
        }
    }

    /// Emits statements + result expression unpacking a value of layout `node` from byte offset `off`.
    fn emit_unpack(&mut self, stmts: &mut Vec<Stmt>, off: &OffExpr, node: &PodNode) -> Expr {
        let dv = jsast::id(POD_DV);
        match node {
            PodNode::Zst => jsast::undefined(),
            PodNode::Scalar(scalar) => match *scalar {
                PodScalar::Int { signed, bits, .. }
                | PodScalar::NumberEnum { signed, bits, .. } => {
                    self.emit_unpack_int(off, signed, bits)
                }
                PodScalar::Float { bits } => {
                    let method = if bits == 32 {
                        "getFloat32"
                    } else {
                        "getFloat64"
                    };
                    jsast::method_call(dv, method, vec![off.to_expr(), Expr::Bool(true)])
                }
                PodScalar::Bool => jsast::binary(
                    BinOp::StrictNe,
                    jsast::method_call(dv, "getUint8", vec![off.to_expr()]),
                    jsast::num(0),
                ),
                PodScalar::Char | PodScalar::ThinPtr { .. } => {
                    jsast::method_call(dv, "getUint32", vec![off.to_expr(), Expr::Bool(true)])
                }
            },
            PodNode::Array {
                elem,
                elem_size,
                length,
            } => {
                if *length == 0 {
                    return jsast::array(Vec::new());
                }
                let arr_name = self.fresh("a");
                let idx_name = self.fresh("j");
                let arr = jsast::id(arr_name.clone());
                let idx = jsast::id(idx_name.clone());
                stmts.push(jsast::const_(
                    arr_name,
                    jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)]),
                ));
                stmts.push(jsast::let_(idx_name.clone(), jsast::num(0)));
                let mut body = Vec::new();
                let elem_off = off.add_scaled(idx.clone(), *elem_size);
                let val = self.emit_unpack(&mut body, &elem_off, elem);
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(arr.clone(), idx.clone()),
                    val,
                ));
                body.push(jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident(idx_name),
                    jsast::num(1),
                )));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, idx, jsast::num(*length as f64)),
                    body,
                ));
                arr
            }
            PodNode::Tuple { arity, fields } => {
                let mut elems = vec![jsast::undefined(); *arity];
                for field in fields {
                    let PodFieldAccess::Index(idx) = field.access else {
                        continue;
                    };
                    let val = self.emit_unpack(stmts, &off.add_const(field.offset), &field.node);
                    if (idx as usize) < elems.len() {
                        elems[idx as usize] = val;
                    }
                }
                jsast::array(elems)
            }
            PodNode::Struct { zst_keys, fields } => {
                let mut entries = Vec::with_capacity(fields.len() + zst_keys.len());
                for field in fields {
                    let PodFieldAccess::Name(ref name) = field.access else {
                        continue;
                    };
                    let val = self.emit_unpack(stmts, &off.add_const(field.offset), &field.node);
                    entries.push((name.clone(), val));
                }
                for key in zst_keys {
                    entries.push((key.clone(), jsast::undefined()));
                }
                jsast::object(entries)
            }
            PodNode::FieldlessEnum {
                ty,
                tag_bytes,
                variants,
            } => {
                let raw = self.emit_unpack_int(off, false, u32::from(*tag_bytes) * 8);
                let bound = self.bind_if_needed("te", raw, stmts);
                let last_vi = variants.last().map_or(0, |&(vi, _)| vi);
                let mut expr = value::variant_tag(self.cx.table, self.cx.interns, *ty, last_vi)
                    .unwrap_or_else(jsast::undefined);
                for &(vi, raw_bits) in variants[..variants.len() - 1].iter().rev() {
                    if let Some(tag_lit) =
                        value::variant_tag(self.cx.table, self.cx.interns, *ty, vi)
                    {
                        expr = jsast::cond(
                            jsast::binary(
                                BinOp::StrictEq,
                                bound.clone(),
                                jsast::num(raw_bits as f64),
                            ),
                            tag_lit,
                            expr,
                        );
                    }
                }
                expr
            }
            PodNode::NicheEnum {
                ty,
                repr,
                niche_bits,
                niche_offset,
                niche_variants,
                untagged_variant,
                untagged_zst_keys,
                untagged_fields,
            } => {
                let tag_raw =
                    self.emit_unpack_int(&off.add_const(*niche_offset), false, *niche_bits);
                let tag_var = self.bind_if_needed("nt", tag_raw, stmts);
                let res_name = self.fresh("nr");
                stmts.push(jsast::let_uninit(res_name.clone()));

                let mut else_stmts = Vec::new();
                let filled = if repr.is_null_or_sentinel_niche() {
                    let field = &untagged_fields[0];
                    let payload_val = self.emit_unpack(
                        &mut else_stmts,
                        &off.add_const(field.offset),
                        &field.node,
                    );
                    let key = value::key_name(self.cx.interns, field.key).unwrap_or_default();
                    value::enum_value(
                        self.cx.table,
                        self.cx.interns,
                        *ty,
                        *untagged_variant,
                        vec![(key, payload_val)],
                    )
                    .unwrap_or_else(jsast::undefined)
                } else {
                    let mut fields =
                        Vec::with_capacity(untagged_fields.len() + untagged_zst_keys.len());
                    for field in untagged_fields {
                        let key = value::key_name(self.cx.interns, field.key).unwrap_or_default();
                        let val = self.emit_unpack(
                            &mut else_stmts,
                            &off.add_const(field.offset),
                            &field.node,
                        );
                        fields.push((key, val));
                    }
                    for key in untagged_zst_keys {
                        fields.push((key.clone(), jsast::undefined()));
                    }
                    value::enum_value(
                        self.cx.table,
                        self.cx.interns,
                        *ty,
                        *untagged_variant,
                        fields,
                    )
                    .unwrap_or_else(jsast::undefined)
                };
                else_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(res_name.clone()),
                    filled,
                ));

                let mut cur = else_stmts;
                for &(vi, raw_bits) in niche_variants.iter().rev() {
                    let Some(empty) =
                        value::enum_value(self.cx.table, self.cx.interns, *ty, vi, Vec::new())
                    else {
                        continue;
                    };
                    let raw_lit = if *niche_bits > 32 {
                        jsast::bigint(raw_bits)
                    } else {
                        jsast::num(raw_bits as f64)
                    };
                    let test = jsast::binary(BinOp::StrictEq, tag_var.clone(), raw_lit);
                    cur = vec![jsast::if_else(
                        test,
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(res_name.clone()),
                            empty,
                        )],
                        cur,
                    )];
                }
                stmts.extend(cur);
                jsast::id(res_name)
            }
            PodNode::FlatBytes { signed, length } => {
                self.emit_unpack_flat_bytes(stmts, off, *signed, *length)
            }
        }
    }

    fn emit_unpack_flat_bytes(
        &mut self,
        stmts: &mut Vec<Stmt>,
        off: &OffExpr,
        signed: bool,
        length: u64,
    ) -> Expr {
        let ctor = if signed { "Int8Array" } else { "Uint8Array" };
        let arr_name = self.fresh("a");
        let arr = jsast::id(arr_name.clone());
        stmts.push(jsast::const_(
            arr_name,
            jsast::new(jsast::id(ctor), vec![jsast::num(length as f64)]),
        ));
        if length == 0 {
            return arr;
        }
        let idx_name = self.fresh("j");
        let idx = jsast::id(idx_name.clone());
        stmts.push(jsast::let_(idx_name.clone(), jsast::num(0)));
        let elem_off = off.add_scaled(idx.clone(), 1);
        let val = self.emit_unpack_int(&elem_off, signed, 8);
        let body = vec![
            jsast::assign_stmt(jsast::AssignTarget::index(arr.clone(), idx.clone()), val),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::ident(idx_name),
                jsast::num(1),
            )),
        ];
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, idx, jsast::num(length as f64)),
            body,
        ));
        arr
    }

    fn emit_unpack_int(&self, off: &OffExpr, signed: bool, bits: u32) -> Expr {
        let dv = jsast::id(POD_DV);
        match bits {
            8 => jsast::method_call(
                dv,
                if signed { "getInt8" } else { "getUint8" },
                vec![off.to_expr()],
            ),
            16 => jsast::method_call(
                dv,
                if signed { "getInt16" } else { "getUint16" },
                vec![off.to_expr(), Expr::Bool(true)],
            ),
            32 => jsast::method_call(
                dv,
                if signed { "getInt32" } else { "getUint32" },
                vec![off.to_expr(), Expr::Bool(true)],
            ),
            64 | 128 => {
                let words = bits / 32;
                let mut combined = jsast::to_bigint(jsast::method_call(
                    dv.clone(),
                    "getUint32",
                    vec![off.to_expr(), Expr::Bool(true)],
                ));
                for w in 1..words {
                    let method = if signed && w + 1 == words {
                        "getInt32"
                    } else {
                        "getUint32"
                    };
                    let word = jsast::to_bigint(jsast::method_call(
                        dv.clone(),
                        method,
                        vec![off.add_const(u64::from(w) * 4).to_expr(), Expr::Bool(true)],
                    ));
                    let shifted = jsast::binary(BinOp::Shl, word, jsast::bigint(w * 32));
                    combined = jsast::binary(BinOp::BitOr, combined, shifted);
                }
                combined
            }
            _ => unreachable!("validated integer bit width"),
        }
    }
}

/// Returns the exact byte size of `node` when `emit_pack` is guaranteed to overwrite every byte
/// in `0..size` (zero padding gaps and zero partially-written niche variants), or `None` if any
/// byte may remain unwritten. Used to guard reuse of the shared `__rt._pod_dv` scratch buffer.
fn pod_node_dense_size(node: &PodNode) -> Option<u64> {
    match node {
        PodNode::Zst => Some(0),
        PodNode::Scalar(scalar) => Some(match *scalar {
            PodScalar::Int { bits, .. }
            | PodScalar::Float { bits }
            | PodScalar::NumberEnum { bits, .. } => u64::from(bits / 8),
            PodScalar::Bool => 1,
            PodScalar::Char | PodScalar::ThinPtr { .. } => 4,
        }),
        PodNode::FieldlessEnum { tag_bytes, .. } => Some(u64::from(*tag_bytes)),
        PodNode::Array {
            elem,
            elem_size,
            length,
        } => {
            if *length == 0 {
                Some(0)
            } else if pod_node_dense_size(elem) == Some(*elem_size) {
                elem_size.checked_mul(*length)
            } else {
                None
            }
        }
        PodNode::Tuple { fields, .. } | PodNode::Struct { fields, .. } => {
            let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(fields.len());
            for field in fields {
                let fsize = pod_node_dense_size(&field.node)?;
                let end = field.offset.checked_add(fsize)?;
                ranges.push((field.offset, end));
            }
            ranges.sort_unstable();
            let mut cursor = 0u64;
            for (start, end) in ranges {
                if start != cursor {
                    return None;
                }
                cursor = end;
            }
            Some(cursor)
        }
        PodNode::NicheEnum {
            niche_bits,
            niche_offset,
            untagged_fields,
            ..
        } => {
            if untagged_fields.len() != 1 || untagged_fields[0].offset != 0 {
                return None;
            }
            let psize = pod_node_dense_size(&untagged_fields[0].node)?;
            (*niche_offset == 0 && u64::from(*niche_bits / 8) == psize).then_some(psize)
        }
        PodNode::FlatBytes { length, .. } => Some(*length),
    }
}

/// Builds a standalone arrow function `($p) => { ... }` that converts a value of `from_ty` to
/// `to_ty` through a little-endian `DataView`, returning `None` if either layout is non-POD or
/// their byte sizes differ.
pub(crate) fn pod_transmute_arrow(
    cx: &JsCx<'_>,
    from_ty: TypeId,
    to_ty: TypeId,
    allow_thin_ptr: bool,
) -> Option<Expr> {
    let table = cx.table;
    let size = value::size_of(table, from_ty)?;
    if size == 0 || value::size_of(table, to_ty) != Some(size) {
        return None;
    }
    let from_policy = if allow_thin_ptr {
        ThinPtrPolicy::AllowRefsForPack
    } else {
        ThinPtrPolicy::Forbid
    };
    let to_policy = if allow_thin_ptr {
        ThinPtrPolicy::RawAndFnOnly
    } else {
        ThinPtrPolicy::Forbid
    };
    let from_node = classify_pod_with_pod_flat(
        table,
        cx.interns,
        from_ty,
        from_policy,
        cx.env.plans.pod_flat,
    )?;
    let to_node =
        classify_pod_with_pod_flat(table, cx.interns, to_ty, to_policy, cx.env.plans.pod_flat)?;
    let mut gen = CodecGen::new(cx);
    let mut body = Vec::new();
    let dv_init =
        if cx.opts.is_optimized() && size <= 64 && pod_node_dense_size(&from_node) == Some(size) {
            rt_member_expr(ShimHelper::PodDv)
        } else {
            jsast::new(
                jsast::id("DataView"),
                vec![jsast::new(
                    jsast::id("ArrayBuffer"),
                    vec![jsast::num(size as f64)],
                )],
            )
        };
    body.push(jsast::const_(POD_DV, dv_init));
    gen.emit_pack(&mut body, &OffExpr::Const(0), &from_node, jsast::id(POD_IN));
    let out = gen.emit_unpack(&mut body, &OffExpr::Const(0), &to_node);
    body.push(jsast::ret(out));
    Some(jsast::arrow_block(vec![POD_IN.to_owned()], body))
}

/// Builds a pair of `(pack_arrow, unpack_arrow)` closures for a strict multi-byte non-array POD
/// type `ty`, used by `__rt.pod_stride_view` to reinterpret slices across distinct POD element
/// sizes (e.g. `slice::align_to` casting `*const U64 -> *const U64U64U32`).
///
/// - `pack`: `($p) => { const $dv = new DataView(new ArrayBuffer(size)); ...; return new Uint8Array($dv.buffer); }`
/// - `unpack`: `($p) => { const $dv = new DataView($p.buffer, $p.byteOffset, $p.byteLength); return ...; }`
pub(crate) fn pod_pack_unpack_arrows(cx: &JsCx<'_>, ty: TypeId) -> Option<(Expr, Expr)> {
    let table = cx.table;
    let peeled = table.peeled(ty);
    if matches!(value::kind(table, peeled), Some(TypeKind::Array { .. })) {
        return None;
    }
    let size = value::size_of(table, peeled)?;
    if size <= 1 {
        return None;
    }
    let node = classify_pod_with_pod_flat(
        table,
        cx.interns,
        peeled,
        ThinPtrPolicy::Forbid,
        cx.env.plans.pod_flat,
    )?;
    if matches!(node, PodNode::Zst) {
        return None;
    }
    let mut pack_gen = CodecGen::new(cx);
    let mut pack_body = vec![jsast::const_(
        POD_DV,
        jsast::new(
            jsast::id("DataView"),
            vec![jsast::new(
                jsast::id("ArrayBuffer"),
                vec![jsast::num(size as f64)],
            )],
        ),
    )];
    pack_gen.emit_pack(&mut pack_body, &OffExpr::Const(0), &node, jsast::id(POD_IN));
    pack_body.push(jsast::ret(jsast::new(
        jsast::id("Uint8Array"),
        vec![jsast::member(jsast::id(POD_DV), "buffer")],
    )));
    let pack_arrow = jsast::arrow_block(vec![POD_IN.to_owned()], pack_body);

    let mut unpack_gen = CodecGen::new(cx);
    let mut unpack_body = vec![jsast::const_(
        POD_DV,
        jsast::new(
            jsast::id("DataView"),
            vec![
                jsast::member(jsast::id(POD_IN), "buffer"),
                jsast::member(jsast::id(POD_IN), "byteOffset"),
                jsast::member(jsast::id(POD_IN), "byteLength"),
            ],
        ),
    )];
    let out = unpack_gen.emit_unpack(&mut unpack_body, &OffExpr::Const(0), &node);
    unpack_body.push(jsast::ret(out));
    let unpack_arrow = jsast::arrow_block(vec![POD_IN.to_owned()], unpack_body);
    Some((pack_arrow, unpack_arrow))
}

/// Emits an immediately invoked little-endian `DataView` pack/unpack expression transmuting
/// `value` from `from_ty` to `to_ty`, or `None` when not POD-compatible.
pub(crate) fn pod_transmute(
    cx: &JsCx<'_>,
    from_ty: TypeId,
    to_ty: TypeId,
    value: Expr,
) -> Option<Expr> {
    let arrow = pod_transmute_arrow(cx, from_ty, to_ty, true)?;
    Some(jsast::call(arrow, vec![value]))
}

/// Lowers `raw_eq(lhs_val, rhs_val)` recursively for an already-classified [`PodNode`].
///
/// `lhs_val` and `rhs_val` are already the JS **values** (unwrapped from `{ $b, $o }` when
/// `pointee` is direct, or the direct JS array/object when `pointee` is indirect).
pub(crate) fn emit_pod_raw_eq(cx: &JsCx<'_>, node: &PodNode, lhs_val: Expr, rhs_val: Expr) -> Expr {
    emit_raw_eq_node(cx, node, lhs_val, rhs_val, 0)
}

fn emit_raw_eq_node(cx: &JsCx<'_>, node: &PodNode, lhs: Expr, rhs: Expr, depth: usize) -> Expr {
    match node {
        PodNode::Zst => jsast::boolean(true),
        PodNode::Scalar(
            PodScalar::Int { .. }
            | PodScalar::Bool
            | PodScalar::Char
            | PodScalar::NumberEnum { .. },
        )
        | PodNode::FieldlessEnum { .. } => jsast::binary(BinOp::StrictEq, lhs, rhs),
        PodNode::Scalar(PodScalar::Float { bits }) => {
            if *bits == 32 {
                let to_bits = |v: Expr| {
                    if cx.opts.is_optimized() {
                        jsast::seq(vec![
                            jsast::assign(
                                jsast::AssignTarget::index(
                                    rt_member_expr(ShimHelper::BcF32),
                                    jsast::num(0),
                                ),
                                v,
                            ),
                            jsast::index(rt_member_expr(ShimHelper::BcU32), jsast::num(0)),
                        ])
                    } else {
                        let src = jsast::method_call(jsast::id("Float32Array"), "of", vec![v]);
                        let view = jsast::new(
                            jsast::id("Uint32Array"),
                            vec![jsast::member(src, "buffer")],
                        );
                        jsast::index(view, jsast::num(0))
                    }
                };
                jsast::binary(BinOp::StrictEq, to_bits(lhs), to_bits(rhs))
            } else if cx.opts.is_optimized() {
                // Compare both 32-bit halves via shared ES2018-safe `__rt._bc_f64`/`__rt._bc_i32`
                // scratch views, extracting `lhs`'s integer lanes BEFORE writing `rhs`.
                let l_param = format!("$fl{depth}");
                let r_param = format!("$fr{depth}");
                let lo_name = format!("$lo{depth}");
                let hi_name = format!("$hi{depth}");
                let f64_slot =
                    || jsast::AssignTarget::index(rt_member_expr(ShimHelper::BcF64), jsast::num(0));
                let i32_slot =
                    |idx: f64| jsast::index(rt_member_expr(ShimHelper::BcI32), jsast::num(idx));
                let body = vec![
                    jsast::assign_stmt(f64_slot(), jsast::id(l_param.clone())),
                    jsast::const_(lo_name.clone(), i32_slot(0.0)),
                    jsast::const_(hi_name.clone(), i32_slot(1.0)),
                    jsast::assign_stmt(f64_slot(), jsast::id(r_param.clone())),
                    jsast::ret(jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictEq, jsast::id(lo_name), i32_slot(0.0)),
                        jsast::binary(BinOp::StrictEq, jsast::id(hi_name), i32_slot(1.0)),
                    )),
                ];
                jsast::call(
                    jsast::arrow_block(vec![l_param, r_param], body),
                    vec![lhs, rhs],
                )
            } else {
                // Compare both 32-bit halves via ES2018-safe Uint32Array (no BigUint64Array needed).
                let l = format!("$fl{depth}");
                let r = format!("$fr{depth}");
                let mk_u32 = |v: Expr| {
                    jsast::new(
                        jsast::id("Uint32Array"),
                        vec![jsast::member(
                            jsast::method_call(jsast::id("Float64Array"), "of", vec![v]),
                            "buffer",
                        )],
                    )
                };
                let eq = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(jsast::id(l.clone()), jsast::num(0)),
                        jsast::index(jsast::id(r.clone()), jsast::num(0)),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(jsast::id(l.clone()), jsast::num(1)),
                        jsast::index(jsast::id(r.clone()), jsast::num(1)),
                    ),
                );
                jsast::call(jsast::arrow(vec![l, r], eq), vec![mk_u32(lhs), mk_u32(rhs)])
            }
        }
        PodNode::Scalar(PodScalar::ThinPtr { ty, .. }) => cx.ptr_eq(*ty, lhs, rhs),
        PodNode::Array { elem, length, .. } => {
            emit_raw_eq_every(lhs, rhs, *length, depth, |e_id, r_elem| {
                emit_raw_eq_node(cx, elem, e_id, r_elem, depth + 1)
            })
        }
        PodNode::Tuple { fields, .. } | PodNode::Struct { fields, .. } => {
            if fields.is_empty() {
                return jsast::boolean(true);
            }
            let build = |l_expr: Expr, r_expr: Expr| {
                let mut iter = fields.iter().map(|field| {
                    let (lf, rf) = match &field.access {
                        PodFieldAccess::Name(name) => (
                            jsast::member(l_expr.clone(), name.clone()),
                            jsast::member(r_expr.clone(), name.clone()),
                        ),
                        PodFieldAccess::Index(idx) => (
                            jsast::index(l_expr.clone(), jsast::num(f64::from(*idx))),
                            jsast::index(r_expr.clone(), jsast::num(f64::from(*idx))),
                        ),
                    };
                    emit_raw_eq_node(cx, &field.node, lf, rf, depth + 1)
                });
                let first = iter.next().expect("non-empty fields");
                iter.fold(first, |acc, next| jsast::binary(BinOp::And, acc, next))
            };
            if fields.len() == 1 || (is_cheap_ref(&lhs) && is_cheap_ref(&rhs)) {
                build(lhs, rhs)
            } else {
                let l_name = format!("$l{depth}");
                let r_name = format!("$r{depth}");
                jsast::call(
                    jsast::arrow(
                        vec![l_name.clone(), r_name.clone()],
                        build(jsast::id(l_name), jsast::id(r_name)),
                    ),
                    vec![lhs, rhs],
                )
            }
        }
        PodNode::NicheEnum {
            ty,
            repr,
            niche_variants,
            untagged_fields,
            ..
        } => {
            if repr.is_null_or_sentinel_niche()
                && untagged_fields.len() == 1
                && untagged_fields[0].node.compares_strict_eq()
            {
                return jsast::binary(BinOp::StrictEq, lhs, rhs);
            }
            let l_name = format!("$nl{depth}");
            let r_name = format!("$nr{depth}");
            let l_id = jsast::id(l_name.clone());
            let r_id = jsast::id(r_name.clone());
            let body = if repr.is_null_or_sentinel_niche() {
                let none_lit = value::niche_none_expr(cx.table, *repr).unwrap_or_else(jsast::null);
                let l_none = jsast::binary(BinOp::StrictEq, l_id.clone(), none_lit.clone());
                let r_none = jsast::binary(BinOp::StrictEq, r_id.clone(), none_lit);
                let payload_eq =
                    emit_raw_eq_node(cx, &untagged_fields[0].node, l_id, r_id, depth + 1);
                jsast::cond(
                    l_none,
                    r_none.clone(),
                    jsast::binary(BinOp::And, jsast::not(r_none), payload_eq),
                )
            } else {
                let l_tag = value::tag_expr(*repr, l_id.clone());
                let r_tag = value::tag_expr(*repr, r_id.clone());
                let tags_eq = jsast::binary(BinOp::StrictEq, l_tag.clone(), r_tag);
                let mut is_niche: Option<Expr> = None;
                for &(vi, _) in niche_variants {
                    if let Some(tag_lit) = value::variant_tag(cx.table, cx.interns, *ty, vi) {
                        let cmp = jsast::binary(BinOp::StrictEq, l_tag.clone(), tag_lit);
                        is_niche = Some(match is_niche {
                            Some(prev) => jsast::binary(BinOp::Or, prev, cmp),
                            None => cmp,
                        });
                    }
                }
                let mut field_eqs = untagged_fields.iter().map(|field| {
                    let l_pay = value::field_expr(cx.interns, l_id.clone(), field.key);
                    let r_pay = value::field_expr(cx.interns, r_id.clone(), field.key);
                    emit_raw_eq_node(cx, &field.node, l_pay, r_pay, depth + 1)
                });
                let pay_eq = match field_eqs.next() {
                    Some(first) => {
                        field_eqs.fold(first, |acc, next| jsast::binary(BinOp::And, acc, next))
                    }
                    None => jsast::boolean(true),
                };
                let rest = match is_niche {
                    Some(niche_test) => jsast::binary(BinOp::Or, niche_test, pay_eq),
                    None => pay_eq,
                };
                jsast::binary(BinOp::And, tags_eq, rest)
            };
            jsast::call(jsast::arrow(vec![l_name, r_name], body), vec![lhs, rhs])
        }
        PodNode::FlatBytes { length, .. } => {
            emit_raw_eq_every(lhs, rhs, *length, depth, |e_id, r_elem| {
                jsast::binary(BinOp::StrictEq, e_id, r_elem)
            })
        }
    }
}

fn emit_raw_eq_every(
    lhs: Expr,
    rhs: Expr,
    length: u64,
    depth: usize,
    cmp_elem: impl FnOnce(Expr, Expr) -> Expr,
) -> Expr {
    if length == 0 {
        return jsast::boolean(true);
    }
    let e_param = if depth == 0 {
        "$e".to_owned()
    } else {
        format!("$e{depth}")
    };
    let i_param = if depth == 0 {
        "$i".to_owned()
    } else {
        format!("$i{depth}")
    };
    let make_every = |lhs_arr: Expr, rhs_arr: Expr| {
        let elem_eq = cmp_elem(
            jsast::id(e_param.clone()),
            jsast::index(rhs_arr, jsast::id(i_param.clone())),
        );
        jsast::method_call(
            lhs_arr,
            "every",
            vec![jsast::arrow(vec![e_param, i_param], elem_eq)],
        )
    };
    if is_cheap_ref(&rhs) {
        make_every(lhs, rhs)
    } else {
        let r_name = format!("$r{depth}");
        jsast::call(
            jsast::arrow(vec![r_name.clone()], make_every(lhs, jsast::id(r_name))),
            vec![rhs],
        )
    }
}

/// Whether `expr` is cheap and side-effect-free to reference multiple times inside a predicate.
fn is_cheap_ref(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_cheap_ref(obj),
        Expr::Index(obj, idx) => {
            is_cheap_ref(obj)
                && matches!(idx.as_ref(), Expr::Ident(_) | Expr::Num(_) | Expr::Str(_))
        }
        _ => false,
    }
}

/// Returns `true` if `ty` is a valid scalar type for `niche_from_scalar` / `niche_to_scalar`,
/// returning `(bits, literal_fn_result)` for a given raw bit pattern.
pub(crate) fn niche_scalar_bits(table: &TypeTable, ty: TypeId) -> Option<u32> {
    let peeled = table.peeled(ty);
    if let Some((_, bits)) = table.int_info(peeled) {
        return Some(bits);
    }
    if let Some(EnumRepr::Wire(WireEnumRepr::Number { width, .. })) = table.enum_repr(peeled) {
        return Some(width.bits());
    }
    match value::kind(table, peeled)? {
        TypeKind::Char => Some(POINTER_BITS),
        TypeKind::Bool => Some(8),
        _ => None,
    }
}

/// Formats `raw_bits` as a JS literal for any scalar accepted by [`niche_scalar_bits`].
pub(crate) fn niche_scalar_literal(table: &TypeTable, ty: TypeId, raw_bits: u128) -> Option<Expr> {
    let peeled = table.peeled(ty);
    if let Some(lit) = value::int_literal(table, peeled, raw_bits) {
        return Some(lit);
    }
    if let Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) = table.enum_repr(peeled) {
        return Some(value::signed_literal(
            width.int_repr(),
            value::resign(signed, width.bits(), raw_bits),
        ));
    }
    match value::kind(table, peeled)? {
        TypeKind::Char => Some(jsast::num((raw_bits as u32) as f64)),
        TypeKind::Bool => Some(jsast::boolean(raw_bits != 0)),
        _ => None,
    }
}

/// Classification of a zero-padding byte-viewable POD aggregate layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PodByteKind {
    /// Every non-ZST leaf is a 1-byte integer (`u8` / `i8`), contiguous across `0..size`
    /// (e.g. `generic_array::GenericArray<u8, N>`, nested byte structs/tuples/arrays).
    HomogeneousBytes,
    /// Zero-padding struct/tuple whose non-ZST leaves are 1-byte integers (`u8` / `i8`) and
    /// raw thin byte pointers (`*const u8` / `*mut u8` / `NonNull<u8>`, never references),
    /// containing at least one byte leaf and at least one thin byte pointer leaf
    /// (e.g. `semver::Identifier`).
    MixedBytePtr,
    /// Zero-padding struct/tuple whose non-ZST leaves are valid-all-bit-patterns primitive
    /// integers/floats (`u8`/`i8` and at least one multi-byte `u16`..`i128`/`f32`/`f64`,
    /// never references, pointers, padding, `bool`, `char`, unions, or multi-byte enums; e.g.
    /// `bytemuck::Pod` structs like `#[repr(C)] struct Vertex { pos: [f32; 3], color: u32 }`).
    PodScalars,
}

/// Compact bitset of leaf categories observed while building a POD byte DAG.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PodLeafKinds(u8);

impl PodLeafKinds {
    const BYTE: u8 = 1 << 0;
    const PTR: u8 = 1 << 1;
    const WIDE_SCALAR: u8 = 1 << 2;
    const RESTRICTED: u8 = 1 << 3;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    const fn classify_kind(self) -> Option<PodByteKind> {
        if self.has(Self::PTR) || self.has(Self::RESTRICTED) {
            if self.has(Self::BYTE) || self.has(Self::WIDE_SCALAR) {
                Some(PodByteKind::MixedBytePtr)
            } else {
                None
            }
        } else if self.has(Self::WIDE_SCALAR) {
            Some(PodByteKind::PodScalars)
        } else if self.has(Self::BYTE) {
            Some(PodByteKind::HomogeneousBytes)
        } else {
            None
        }
    }
}

/// Compact deduplicated DAG descriptor for byte-viewable POD aggregates.
///
/// Each node is emitted as a compact JS array entry:
/// - `0`: `u8` leaf (1 byte)
/// - `1`: `i8` leaf (1 byte)
/// - `2`: raw thin byte pointer leaf (4 bytes, little-endian address / inline packed bytes)
/// - `"u16"`..`"i128"` / `"f32"` / `"f64"`: wide primitive scalar leaf (2/4/8/16 bytes, LE)
/// - `["a", elem_id, elem_size, len]`: fixed-length array
/// - `["t", arity, [off, idx, node_id, size], ...]`: tuple
/// - `["s", [zst_key, ...], [off, key, node_id, size], ...]`: struct
struct PodByteDagBuilder<'a> {
    table: &'a TypeTable,
    interns: &'a Interns,
    pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    allow_padding: bool,
    nodes: Vec<Expr>,
    memo: BTreeMap<TypeId, usize>,
    leaves: PodLeafKinds,
}

const MAX_POD_BYTE_DAG_NODES: usize = 64;

impl<'a> PodByteDagBuilder<'a> {
    fn new(
        table: &'a TypeTable,
        interns: &'a Interns,
        pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
        allow_padding: bool,
    ) -> Self {
        Self {
            table,
            interns,
            pod_flat,
            allow_padding,
            nodes: Vec::new(),
            memo: BTreeMap::new(),
            leaves: PodLeafKinds::default(),
        }
    }

    fn push_anon_node(&mut self, expr: Expr) -> Option<usize> {
        if self.nodes.len() >= MAX_POD_BYTE_DAG_NODES {
            return None;
        }
        let id = self.nodes.len();
        self.nodes.push(expr);
        Some(id)
    }

    fn push_node(&mut self, ty: TypeId, expr: Expr) -> Option<usize> {
        let id = self.push_anon_node(expr)?;
        self.memo.insert(ty, id);
        Some(id)
    }

    fn build_flat_byte_node(
        &mut self,
        peeled: TypeId,
        total_size: u64,
        depth: usize,
    ) -> Option<Option<usize>> {
        if self.allow_padding {
            if let Some(size) =
                super::byte_layout_union::byte_layout_union_size_table(self.table, peeled)
            {
                if size != total_size {
                    return Some(None);
                }
                self.leaves.set(PodLeafKinds::BYTE);
                let node = jsast::array(vec![
                    jsast::string("b"),
                    jsast::num(0.0),
                    jsast::num(size as f64),
                ]);
                return Some(self.push_node(peeled, node));
            }
        }
        if let Some(layout) = self.pod_flat.and_then(|p| p.get(self.table, peeled)) {
            if layout.len != total_size {
                return Some(None);
            }
            if self.allow_padding {
                self.leaves.set(PodLeafKinds::BYTE);
                let node = jsast::array(vec![
                    jsast::string("b"),
                    jsast::num(if layout.elem.signed() { 1.0 } else { 0.0 }),
                    jsast::num(layout.len as f64),
                ]);
                return Some(self.push_node(peeled, node));
            }
            let elem_id = if let Some(byte_ty) =
                crate::plan::pod_flat::PodFlatPlan::find_byte_type_id(self.table, layout.elem)
            {
                self.build(byte_ty, depth + 1)?
            } else {
                self.leaves.set(PodLeafKinds::BYTE);
                self.push_anon_node(jsast::num(if layout.elem.signed() { 1 } else { 0 }))?
            };
            let node = jsast::array(vec![
                jsast::string("a"),
                jsast::num(elem_id as f64),
                jsast::num(1.0),
                jsast::num(layout.len as f64),
            ]);
            return Some(self.push_node(peeled, node));
        }
        None
    }

    fn build_enum_node(
        &mut self,
        peeled: TypeId,
        desc: &mires_object::jir::types::TypeDescriptor,
        total_size: u64,
    ) -> Option<usize> {
        if self.allow_padding {
            if let Some(WireEnumRepr::Number { signed, width }) = desc.js.enum_repr() {
                if u64::from(width.bytes()) == total_size {
                    if width == IntWidth::W8 {
                        self.leaves.set(PodLeafKinds::BYTE);
                        return self.push_node(peeled, jsast::num(if signed { 1 } else { 0 }));
                    }
                    let (tag, _) = super::byte_layout_union::scalar_view_tag_for_union_leaf(
                        self.table, peeled,
                    )?;
                    self.leaves.set(PodLeafKinds::WIDE_SCALAR);
                    return self.push_node(peeled, jsast::string(tag));
                }
            }
            return None;
        }
        if total_size == 1 {
            if let Some(EnumRepr::Wire(WireEnumRepr::Number {
                signed,
                width: IntWidth::W8,
            })) = self.table.enum_repr(peeled)
            {
                self.leaves.set(PodLeafKinds::BYTE);
                return self.push_node(peeled, jsast::num(if signed { 1 } else { 0 }));
            }
        }
        None
    }

    fn build(&mut self, ty: TypeId, depth: usize) -> Option<usize> {
        if depth >= MAX_POD_DEPTH || value::is_host_boundary(self.table, ty) {
            return None;
        }
        let peeled = self.table.peeled(ty);
        if let Some(&id) = self.memo.get(&peeled) {
            return Some(id);
        }
        let desc = self.table.get(peeled)?;
        if !desc.layout.is_sized() || desc.layout.is_zst() {
            return None;
        }
        if desc.candidate().is_special_repr() {
            return None;
        }
        let total_size = desc.layout.size()?;
        if total_size == 0 {
            return None;
        }
        if let Some(node) = self.build_flat_byte_node(peeled, total_size, depth) {
            return node;
        }
        match &desc.kind {
            TypeKind::Bool if self.allow_padding && total_size == 1 => {
                self.leaves.set(PodLeafKinds::WIDE_SCALAR);
                self.push_node(peeled, jsast::string("bool"))
            }
            TypeKind::Char if self.allow_padding && total_size == 4 => {
                self.leaves.set(PodLeafKinds::WIDE_SCALAR);
                self.push_node(peeled, jsast::string("u32"))
            }
            TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            } => {
                self.leaves.set(PodLeafKinds::BYTE);
                self.push_node(peeled, jsast::num(if *signed { 1 } else { 0 }))
            }
            TypeKind::Integer { signed, width } => {
                self.leaves.set(PodLeafKinds::WIDE_SCALAR);
                let tag = match (signed, width) {
                    (false, IntWidth::W16) => "u16",
                    (true, IntWidth::W16) => "i16",
                    (false, IntWidth::W32) => "u32",
                    (true, IntWidth::W32) => "i32",
                    (false, IntWidth::W64) => "u64",
                    (true, IntWidth::W64) => "i64",
                    (false, IntWidth::W128) => "u128",
                    (true, IntWidth::W128) => "i128",
                    (_, IntWidth::W8) => return None,
                };
                self.push_node(peeled, jsast::string(tag))
            }
            TypeKind::Float(width @ (FloatWidth::F32 | FloatWidth::F64)) => {
                self.leaves.set(PodLeafKinds::WIDE_SCALAR);
                let tag = if *width == FloatWidth::F32 {
                    "f32"
                } else {
                    "f64"
                };
                self.push_node(peeled, jsast::string(tag))
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            } if !self.table.is_indirect(peeled) => self.build_enum_node(peeled, desc, total_size),
            TypeKind::Pattern(base) => {
                self.leaves.set(PodLeafKinds::RESTRICTED);
                self.build(*base, depth + 1)
            }
            TypeKind::RawPointer { pointee, .. }
                if !self.allow_padding && total_size == 4 && {
                    let p = self.table.peeled(*pointee);
                    self.table.byte_element(p) || self.table.is_zst(p)
                } =>
            {
                self.leaves.set(PodLeafKinds::PTR);
                self.push_node(peeled, jsast::num(2))
            }
            TypeKind::Array { element, length } => {
                let elem_size = value::size_of(self.table, *element)?;
                if elem_size == 0 || elem_size.checked_mul(*length) != Some(total_size) {
                    return None;
                }
                let elem_id = self.build(*element, depth + 1)?;
                let node = jsast::array(vec![
                    jsast::string("a"),
                    jsast::num(elem_id as f64),
                    jsast::num(elem_size as f64),
                    jsast::num(*length as f64),
                ]);
                self.push_node(peeled, node)
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                let positional = desc.js.positional_fields();
                if elems.is_empty() || positional.len() != elems.len() {
                    return None;
                }
                let mut live: Vec<(u64, u32, TypeId, u64)> = Vec::new();
                for (i, fdesc) in positional.iter().enumerate() {
                    if self.table.is_zst(fdesc.ty) {
                        continue;
                    }
                    let fsize = value::size_of(self.table, fdesc.ty)?;
                    let idx = match fdesc.key {
                        FieldKey::Index(idx) => {
                            if (idx as usize) >= elems.len() {
                                return None;
                            }
                            idx
                        }
                        _ => i as u32,
                    };
                    live.push((fdesc.offset, idx, fdesc.ty, fsize));
                }
                live.sort_by_key(|f| f.0);
                let mut cursor = 0u64;
                let mut entries = vec![jsast::string("t"), jsast::num(elems.len() as f64)];
                for (off, idx, fty, fsize) in live {
                    if self.allow_padding {
                        if off < cursor || off.checked_add(fsize)? > total_size {
                            return None;
                        }
                    } else if off != cursor {
                        return None;
                    }
                    cursor = off.checked_add(fsize)?;
                    let child_id = self.build(fty, depth + 1)?;
                    entries.push(jsast::array(vec![
                        jsast::num(off as f64),
                        jsast::num(f64::from(idx)),
                        jsast::num(child_id as f64),
                        jsast::num(fsize as f64),
                    ]));
                }
                if !self.allow_padding && cursor != total_size {
                    return None;
                }
                self.push_node(peeled, jsast::array(entries))
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut zst_keys = Vec::new();
                let mut live: Vec<(u64, String, TypeId, u64)> = Vec::new();
                for fdesc in fields {
                    let key = jsast::PropName::try_new(value::key_name(self.interns, fdesc.key)?)?
                        .into_string();
                    if self.table.is_zst(fdesc.ty) {
                        zst_keys.push(jsast::string(key));
                        continue;
                    }
                    let fsize = value::size_of(self.table, fdesc.ty)?;
                    live.push((fdesc.offset, key, fdesc.ty, fsize));
                }
                live.sort_by_key(|f| f.0);
                let mut cursor = 0u64;
                let mut entries = vec![jsast::string("s"), jsast::array(zst_keys)];
                for (off, key, fty, fsize) in live {
                    if self.allow_padding {
                        if off < cursor || off.checked_add(fsize)? > total_size {
                            return None;
                        }
                    } else if off != cursor {
                        return None;
                    }
                    cursor = off.checked_add(fsize)?;
                    let child_id = self.build(fty, depth + 1)?;
                    entries.push(jsast::array(vec![
                        jsast::num(off as f64),
                        jsast::string(key),
                        jsast::num(child_id as f64),
                        jsast::num(fsize as f64),
                    ]));
                }
                if !self.allow_padding && cursor != total_size {
                    return None;
                }
                self.push_node(peeled, jsast::array(entries))
            }
            _ => None,
        }
    }
}

/// Padding-tolerant POD DAG classifier used for composite escaping borrows (`&mut u.pair`,
/// `&raw mut u.pair`) inside a Tier-1 `BYTE_LAYOUT` union's `Uint8Array` backing buffer.
///
/// Supports `bool`, `char`, multi-byte `WireEnumRepr::Number`, `PodFlat` byte buffers, nested
/// `ByteLayoutUnion`s, arbitrary fixed arrays, and interior/trailing padding holes (never touching
/// padding bytes on reads or writes).
pub(crate) fn classify_union_pod_dag(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<(u64, Expr)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.candidate().is_special_repr() {
        return None;
    }
    if !matches!(
        desc.kind,
        TypeKind::Array { .. }
            | TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
    ) {
        return None;
    }
    let total_size = desc.layout.size().filter(|&s| s > 0)?;
    let mut builder = PodByteDagBuilder::new(table, interns, pod_flat, true);
    let root = builder.build(peeled, 0)?;
    if root + 1 != builder.nodes.len() {
        return None;
    }
    Some((total_size, jsast::array(builder.nodes)))
}

/// Classifies an indirect aggregate (`Struct` or `Tuple`) into a compact DAG descriptor for
/// aliasing byte views when it has zero padding and every non-ZST leaf is `u8`/`i8` (or `u8`/`i8`
/// mixed with raw thin byte pointers like `semver::Identifier`, or valid-all-bit-patterns wide
/// integer/float scalars like `bytemuck::Pod` structs).
///
/// Explicitly rejects structs with padding, structs mixing wide scalars with pointers, structs
/// containing references, `bool`/`char`, multi-byte enums, unions, and native carriers
/// (`Vec`/`String`/`BTreeMap`) so all fail-closed non-POD byte-view guards remain intact.
pub(crate) fn classify_pod_byte_dag_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<(PodByteKind, u64, Expr)> {
    let peeled = table.peeled(ty);
    if pod_flat.is_some_and(|p| p.contains(table, peeled)) {
        return None;
    }
    let desc = table.get(peeled)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() || !table.is_indirect(peeled) {
        return None;
    }
    if desc.candidate().is_special_repr() {
        return None;
    }
    let is_nested_array = matches!(
        &desc.kind,
        TypeKind::Array { element, .. }
            if matches!(
                table.get(table.peeled(*element)).map(|d| &d.kind),
                Some(TypeKind::Array { .. })
            )
    );
    if !is_nested_array
        && !matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
                | TypeKind::Closure { .. }
                | TypeKind::CoroutineClosure { .. }
        )
    {
        return None;
    }
    let total_size = desc.layout.size()?;
    if total_size == 0 {
        return None;
    }
    let mut builder = PodByteDagBuilder::new(table, interns, pod_flat, false);
    let root = builder.build(peeled, 0)?;
    if root + 1 != builder.nodes.len() {
        return None;
    }
    let kind = builder.leaves.classify_kind()?;
    Some((kind, total_size, jsast::array(builder.nodes)))
}

#[cfg(test)]
pub(crate) fn classify_pod_byte_dag(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(PodByteKind, u64, Expr)> {
    classify_pod_byte_dag_with_pod_flat(table, interns, ty, None)
}

/// Compact deduplicated DAG descriptor for homogeneous-element zero-padding aggregates
/// (e.g. `generic_array::GenericArray<i32, U4>` <-> `[i32; 4]` / `&[i32]`).
///
/// Offsets and sizes inside this DAG are counted in **units of `elem_ty`** (not bytes), so
/// `pod_elem_view` / `pod_unelem_view` read and write whole `elem_ty` JS values directly without
/// byte splitting. Leaf codes tell `_dag_init` how to materialize a skeleton element:
/// - `0`: JS number scalar (`i16`/`u16`/`i32`/`u32`/`f32`/`f64`/`char`/`EnumRepr::Number`)
/// - `3`: BigInt scalar (`i64`/`u64`/`i128`/`u128`)
/// - `4`: `bool`
/// - `5`: any other leaf `T` (initializes skeleton slot to `undefined`)
struct PodElemDagBuilder<'a> {
    table: &'a TypeTable,
    interns: &'a Interns,
    pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    elem_ty: TypeId,
    elem_is_host_boundary: bool,
    elem_size: u64,
    leaf_code: u8,
    require_array_like: bool,
    nodes: Vec<Expr>,
    memo: BTreeMap<TypeId, usize>,
    has_leaf: bool,
}

impl<'a> PodElemDagBuilder<'a> {
    fn new(
        table: &'a TypeTable,
        interns: &'a Interns,
        elem_ty: TypeId,
        elem_is_host_boundary: bool,
        elem_size: u64,
        require_array_like: bool,
        pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    ) -> Self {
        let leaf_code = if elem_is_host_boundary {
            5
        } else {
            match value::kind(table, elem_ty) {
                Some(TypeKind::Integer { width, .. }) if width.bits() > 32 => 3,
                Some(TypeKind::Integer { .. } | TypeKind::Float(..) | TypeKind::Char) => 0,
                Some(TypeKind::Bool) => 4,
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }) if matches!(
                    table.enum_repr(elem_ty),
                    Some(EnumRepr::Wire(WireEnumRepr::Number { .. }))
                ) =>
                {
                    0
                }
                _ => 5,
            }
        };
        Self {
            table,
            interns,
            pod_flat,
            elem_ty,
            elem_is_host_boundary,
            elem_size,
            leaf_code,
            require_array_like,
            nodes: Vec::new(),
            memo: BTreeMap::new(),
            has_leaf: false,
        }
    }

    fn push_node(&mut self, ty: TypeId, expr: Expr) -> Option<usize> {
        if self.nodes.len() >= MAX_POD_BYTE_DAG_NODES {
            return None;
        }
        let id = self.nodes.len();
        self.nodes.push(expr);
        self.memo.insert(ty, id);
        Some(id)
    }

    fn build(&mut self, ty: TypeId, depth: usize) -> Option<usize> {
        if depth >= MAX_POD_DEPTH {
            return None;
        }
        let ty_is_host = value::is_host_boundary(self.table, ty);
        let peeled = self.table.peeled(ty);
        if peeled == self.elem_ty {
            if ty_is_host != self.elem_is_host_boundary {
                return None;
            }
            if let Some(&id) = self.memo.get(&peeled) {
                return Some(id);
            }
            self.has_leaf = true;
            return self.push_node(peeled, jsast::num(f64::from(self.leaf_code)));
        }
        if ty_is_host {
            return None;
        }
        if let Some(&id) = self.memo.get(&peeled) {
            return Some(id);
        }
        let desc = self.table.get(peeled)?;
        if !desc.layout.is_sized() || desc.layout.is_zst() {
            return None;
        }
        if desc.candidate().is_special_repr() {
            return None;
        }
        let total_size = desc.layout.size()?;
        if total_size == 0 || !total_size.is_multiple_of(self.elem_size) {
            return None;
        }
        if let Some(layout) = self.pod_flat.and_then(|p| p.get(self.table, peeled)) {
            if layout.len != total_size || self.elem_size != 1 {
                return None;
            }
            let elem_matches = matches!(
                value::kind(self.table, self.elem_ty),
                Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) if *signed == layout.elem.signed()
            );
            if !elem_matches {
                return None;
            }
            let elem_id = self.build(self.elem_ty, depth + 1)?;
            let node = jsast::array(vec![
                jsast::string("a"),
                jsast::num(elem_id as f64),
                jsast::num(1.0),
                jsast::num(layout.len as f64),
            ]);
            return self.push_node(peeled, node);
        }
        match &desc.kind {
            TypeKind::Array { element, length } => {
                let child_size = value::size_of(self.table, *element)?;
                if child_size == 0
                    || !child_size.is_multiple_of(self.elem_size)
                    || child_size.checked_mul(*length) != Some(total_size)
                {
                    return None;
                }
                let child_count = child_size / self.elem_size;
                let elem_id = self.build(*element, depth + 1)?;
                let node = jsast::array(vec![
                    jsast::string("a"),
                    jsast::num(elem_id as f64),
                    jsast::num(child_count as f64),
                    jsast::num(*length as f64),
                ]);
                self.push_node(peeled, node)
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                let positional = desc.js.positional_fields();
                if elems.is_empty() || positional.len() != elems.len() {
                    return None;
                }
                let mut live: Vec<(u64, u32, TypeId, u64)> = Vec::new();
                for (i, fdesc) in positional.iter().enumerate() {
                    if self.table.is_zst(fdesc.ty) {
                        continue;
                    }
                    let fsize = value::size_of(self.table, fdesc.ty)?;
                    let idx = match fdesc.key {
                        FieldKey::Index(idx) => {
                            if (idx as usize) >= elems.len() {
                                return None;
                            }
                            idx
                        }
                        _ => i as u32,
                    };
                    live.push((fdesc.offset, idx, fdesc.ty, fsize));
                }
                live.sort_by_key(|f| f.0);
                if self.require_array_like {
                    let peeled_tys: Vec<TypeId> = live
                        .iter()
                        .map(|(_, _, fty, _)| self.table.peeled(*fty))
                        .collect();
                    let all_same = peeled_tys
                        .first()
                        .is_some_and(|first| peeled_tys.iter().all(|t| t == first));
                    let is_odd_split = peeled_tys.len() == 3
                        && ((peeled_tys[0] == peeled_tys[1] && peeled_tys[2] == self.elem_ty)
                            || (peeled_tys[1] == peeled_tys[2] && peeled_tys[0] == self.elem_ty)
                            || (peeled_tys[0] == peeled_tys[2] && peeled_tys[1] == self.elem_ty));
                    if !all_same && !is_odd_split {
                        return None;
                    }
                }
                let mut cursor = 0u64;
                let mut entries = vec![jsast::string("t"), jsast::num(elems.len() as f64)];
                for (off, idx, fty, fsize) in live {
                    if off != cursor || !fsize.is_multiple_of(self.elem_size) {
                        return None;
                    }
                    cursor = cursor.checked_add(fsize)?;
                    let child_id = self.build(fty, depth + 1)?;
                    entries.push(jsast::array(vec![
                        jsast::num((off / self.elem_size) as f64),
                        jsast::num(f64::from(idx)),
                        jsast::num(child_id as f64),
                        jsast::num((fsize / self.elem_size) as f64),
                    ]));
                }
                if cursor != total_size {
                    return None;
                }
                self.push_node(peeled, jsast::array(entries))
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut zst_keys = Vec::new();
                let mut live: Vec<(u64, String, TypeId, u64)> = Vec::new();
                for fdesc in fields {
                    let key = jsast::PropName::try_new(value::key_name(self.interns, fdesc.key)?)?
                        .into_string();
                    if self.table.is_zst(fdesc.ty) {
                        zst_keys.push(jsast::string(key));
                        continue;
                    }
                    let fsize = value::size_of(self.table, fdesc.ty)?;
                    live.push((fdesc.offset, key, fdesc.ty, fsize));
                }
                live.sort_by_key(|f| f.0);
                if self.require_array_like {
                    let peeled_tys: Vec<TypeId> = live
                        .iter()
                        .map(|(_, _, fty, _)| self.table.peeled(*fty))
                        .collect();
                    let all_same = peeled_tys
                        .first()
                        .is_some_and(|first| peeled_tys.iter().all(|t| t == first));
                    let is_odd_split = peeled_tys.len() == 3
                        && ((peeled_tys[0] == peeled_tys[1] && peeled_tys[2] == self.elem_ty)
                            || (peeled_tys[1] == peeled_tys[2] && peeled_tys[0] == self.elem_ty)
                            || (peeled_tys[0] == peeled_tys[2] && peeled_tys[1] == self.elem_ty));
                    if !all_same && !is_odd_split {
                        return None;
                    }
                }
                let mut cursor = 0u64;
                let mut entries = vec![jsast::string("s"), jsast::array(zst_keys)];
                for (off, key, fty, fsize) in live {
                    if off != cursor || !fsize.is_multiple_of(self.elem_size) {
                        return None;
                    }
                    cursor = cursor.checked_add(fsize)?;
                    let child_id = self.build(fty, depth + 1)?;
                    entries.push(jsast::array(vec![
                        jsast::num((off / self.elem_size) as f64),
                        jsast::string(key),
                        jsast::num(child_id as f64),
                        jsast::num((fsize / self.elem_size) as f64),
                    ]));
                }
                if cursor != total_size {
                    return None;
                }
                self.push_node(peeled, jsast::array(entries))
            }
            _ => None,
        }
    }
}

/// Classifies an indirect aggregate (`Struct` or `Tuple`) into an element-indexed DAG when it has
/// zero padding and every non-ZST leaf has exact peeled type `elem_ty` (with `elem_size > 0`).
///
/// When `require_array_like` is true, each struct node must have either uniform non-ZST field
/// types (`GenericArrayImplEven`, `Vec3`, `Quad`) or an odd-split triple `(U, U, elem_ty)`
/// (`GenericArrayImplOdd`), so asymmetric structs like `Outer { inner: Inner, tag: u32 }` stay on
/// nested offset-0 `__rt.prefix` projection for `*const Outer -> *const u32`.
pub(crate) fn classify_pod_elem_dag_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
    elem_ty: TypeId,
    require_array_like: bool,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<(u64, Expr)> {
    let agg = table.peeled(agg_ty);
    if pod_flat.is_some_and(|p| p.contains(table, agg)) {
        return None;
    }
    let elem = table.peeled(elem_ty);
    if agg == elem {
        return None;
    }
    let desc = table.get(agg)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() || !table.is_indirect(agg) {
        return None;
    }
    if desc.candidate().is_special_repr() {
        return None;
    }
    if !matches!(
        desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } | TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
    ) {
        return None;
    }
    let total_size = desc.layout.size()?;
    let elem_size = value::size_of(table, elem)?;
    if total_size == 0 || elem_size == 0 || !total_size.is_multiple_of(elem_size) {
        return None;
    }
    let elem_is_host_boundary = value::is_host_boundary(table, elem_ty);
    let mut builder = PodElemDagBuilder::new(
        table,
        interns,
        elem,
        elem_is_host_boundary,
        elem_size,
        require_array_like,
        pod_flat,
    );
    let root = builder.build(agg, 0)?;
    if root + 1 != builder.nodes.len() || !builder.has_leaf {
        return None;
    }
    Some((total_size / elem_size, jsast::array(builder.nodes)))
}

pub(crate) fn classify_pod_elem_dag(
    table: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
    elem_ty: TypeId,
    require_array_like: bool,
) -> Option<(u64, Expr)> {
    classify_pod_elem_dag_with_pod_flat(table, interns, agg_ty, elem_ty, require_array_like, None)
}

/// Builds an element-indexed POD DAG for a fixed-length (possibly nested) array type
/// `[[T; R]; C]` in units of its leaf element `elem_ty`, used for equal-size nested-array
/// reshapes such as `nalgebra::ArrayStorage::reshape_generic` (`[[f64; 2]; 3] -> [[f64; 3]; 2]`).
pub(crate) fn classify_nested_array_elem_dag(
    table: &TypeTable,
    interns: &Interns,
    arr_ty: TypeId,
    elem_ty: TypeId,
) -> Option<(u64, Expr)> {
    let arr = table.peeled(arr_ty);
    let elem = table.peeled(elem_ty);
    if arr == elem {
        return None;
    }
    let desc = table.get(arr)?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || !matches!(desc.kind, TypeKind::Array { .. })
    {
        return None;
    }
    let total_size = desc.layout.size()?;
    let elem_size = value::size_of(table, elem)?;
    if total_size == 0 || elem_size == 0 || !total_size.is_multiple_of(elem_size) {
        return None;
    }
    let elem_is_host_boundary = value::is_host_boundary(table, elem_ty);
    let mut builder = PodElemDagBuilder::new(
        table,
        interns,
        elem,
        elem_is_host_boundary,
        elem_size,
        false,
        None,
    );
    let root = builder.build(arr, 0)?;
    if root + 1 != builder.nodes.len() || !builder.has_leaf {
        return None;
    }
    Some((total_size / elem_size, jsast::array(builder.nodes)))
}

/// Finds the unique non-ZST direct leaf scalar type of a zero-padding homogeneous aggregate
/// (`Struct` or `Tuple`) and returns `(leaf_ty, count, dag)`.
pub(crate) fn classify_pod_elem_dag_auto_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Option<(TypeId, u64, Expr)> {
    let agg = table.peeled(agg_ty);
    if pod_flat.is_some_and(|p| p.contains(table, agg)) {
        return None;
    }
    let mut cur = agg;
    for _ in 0..MAX_POD_DEPTH {
        let desc = table.get(cur)?;
        if !desc.layout.is_sized() || desc.layout.is_zst() {
            return None;
        }
        if desc.candidate().is_special_repr() {
            return None;
        }
        if !table.is_indirect(cur) {
            let elem_size = desc.layout.size()?;
            if elem_size <= 1 {
                return None;
            }
            let (count, dag) =
                classify_pod_elem_dag_with_pod_flat(table, interns, agg, cur, true, pod_flat)?;
            return Some((cur, count, dag));
        }
        match &desc.kind {
            TypeKind::Array { element, length } if *length > 0 => {
                cur = table.peeled(*element);
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                let positional = desc.js.positional_fields();
                if positional.len() != elems.len() {
                    return None;
                }
                let first = positional
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .min_by_key(|f| f.offset)?;
                cur = table.peeled(first.ty);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let first = fields
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .min_by_key(|f| f.offset)?;
                cur = table.peeled(first.ty);
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn classify_pod_elem_dag_auto(
    table: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
) -> Option<(TypeId, u64, Expr)> {
    classify_pod_elem_dag_auto_with_pod_flat(table, interns, agg_ty, None)
}

/// Finds a common zero-padding POD leaf element type shared by two distinct aggregates `from_ty`
/// and `to_ty` (including mixed-field structs like `Affine2 { matrix2: Mat2, translation: Vec2 }`
/// vs `Cols3<Vec2>` and indirect padded leaves like 16-byte-aligned `Vec3A` inside `Affine3A` vs
/// `Cols4<Vec3A>`), returning `(from_count, from_dag, to_count, to_dag)` only when their JS DAG
/// representations genuinely differ (`from_dag != to_dag`).
pub(crate) fn classify_common_pod_elem_dags(
    table: &TypeTable,
    interns: &Interns,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<(u64, Expr, u64, Expr)> {
    let from = table.peeled(from_ty);
    let to = table.peeled(to_ty);
    if from == to {
        return None;
    }
    let mut cur = from;
    for _ in 0..MAX_POD_DEPTH {
        let desc = table.get(cur)?;
        if !desc.layout.is_sized() || desc.layout.is_zst() || desc.candidate().is_special_repr() {
            return None;
        }
        if cur != from && cur != to {
            let skip_byte_scalar =
                !table.is_indirect(cur) && desc.layout.size().is_some_and(|s| s <= 1);
            if !skip_byte_scalar {
                if let (Some((from_cnt, from_dag)), Some((to_cnt, to_dag))) = (
                    classify_pod_elem_dag(table, interns, from, cur, false),
                    classify_pod_elem_dag(table, interns, to, cur, false),
                ) {
                    if from_dag != to_dag {
                        return Some((from_cnt, from_dag, to_cnt, to_dag));
                    }
                    return None;
                }
            }
        }
        if !table.is_indirect(cur) {
            return None;
        }
        match &desc.kind {
            TypeKind::Array { element, length } if *length > 0 => {
                cur = table.peeled(*element);
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                let positional = desc.js.positional_fields();
                if positional.len() != elems.len() {
                    return None;
                }
                let first = positional
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .min_by_key(|f| f.offset)?;
                cur = table.peeled(first.ty);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let first = fields
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .min_by_key(|f| f.offset)?;
                cur = table.peeled(first.ty);
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use mires_jsast::jsast::{self, Style};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, Niche, PointerForm,
        TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
    };
    use mires_object::opts::EcmaTarget;

    use super::*;

    fn mk_base(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: tid,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        }
    }

    fn mk_int(id: u128, signed: bool, bits: u32) -> TypeDescriptor {
        let width = IntWidth::from_bits(bits).unwrap();
        let mut d = mk_base(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
        d.js.byte_element = width == IntWidth::W8;
        d
    }

    #[test]
    fn classifies_ipv6_arrays_nested_arrays_structs_and_niche_enums() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u16_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let u64_ty = TypeId(4);
        let arr_u8_16 = TypeId(5);
        let arr_u16_8 = TypeId(6);
        let arr_u32_2 = TypeId(7);
        let arr_nested = TypeId(8);
        let pair_ty = TypeId(9);
        let char_ty = TypeId(10);
        let opt_nz_char = TypeId(11);
        let ptr_u8 = TypeId(12);
        let arr_u8_4 = TypeId(13);
        let ident_ty = TypeId(14);

        interns.intern_type(mk_int(1, false, 8));
        interns.intern_type(mk_int(2, false, 16));
        interns.intern_type(mk_int(3, false, 32));
        interns.intern_type(mk_int(4, false, 64));
        interns.intern_type(mk_base(
            5,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
        ));
        interns.intern_type(mk_base(
            6,
            TypeKind::Array {
                element: u16_ty,
                length: 8,
            },
            16,
        ));
        interns.intern_type(mk_base(
            7,
            TypeKind::Array {
                element: u32_ty,
                length: 2,
            },
            8,
        ));
        interns.intern_type(mk_base(
            8,
            TypeKind::Array {
                element: arr_u32_2,
                length: 3,
            },
            24,
        ));

        let k_a = interns.intern_str("a");
        let k_b = interns.intern_str("b");
        let s_pair = interns.intern_str("Pair");
        interns.intern_type(mk_base(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_pair,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_a),
                            ty: u16_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_b),
                            ty: u16_ty,
                            offset: 2,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        ));

        interns.intern_type(mk_base(10, TypeKind::Char, 4));
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let k_0 = interns.intern_str("_0");
        let mut opt = mk_base(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![char_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(k_0),
                                    ty: char_ty,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Niche(Niche {
                        untagged_variant: mires_object::jir::types::VariantIdx(1),
                        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                        niche_start: 0,
                        valid_range: (1, 0x10_ffff),
                    }),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            4,
        );
        opt.js.shape =
            mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
                fieldless: false,
            });
        interns.intern_type(opt);
        interns.types.set_specialized_enum_repr(
            opt_nz_char,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );

        let mut p = mk_base(
            12,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        );
        p.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(p);
        interns.intern_type(mk_base(
            13,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        ));
        let k_head = interns.intern_str("head");
        let k_tail = interns.intern_str("tail");
        let s_ident = interns.intern_str("Identifier");
        interns.intern_type(mk_base(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 9,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_ident,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_head),
                            ty: ptr_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_tail),
                            ty: arr_u8_4,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        ));

        let strict = ThinPtrPolicy::Forbid;
        assert!(classify_pod(&interns.types, &interns, arr_u8_16, strict).is_some());
        assert!(classify_pod(&interns.types, &interns, arr_u16_8, strict).is_some());
        assert!(classify_pod(&interns.types, &interns, arr_nested, strict).is_some());
        assert!(classify_pod(&interns.types, &interns, pair_ty, strict).is_some());
        assert!(classify_pod(&interns.types, &interns, opt_nz_char, strict).is_some());
        assert!(classify_pod(&interns.types, &interns, ident_ty, strict).is_none());
        assert!(classify_pod(
            &interns.types,
            &interns,
            ident_ty,
            ThinPtrPolicy::RawAndFnOnly
        )
        .is_some());
        assert_eq!(niche_scalar_bits(&interns.types, char_ty), Some(32));
        let lit0 = niche_scalar_literal(&interns.types, char_ty, 0).expect("char 0 literal");
        assert_eq!(
            jsast::expr_to_string_styled_for_target(&lit0, Style::compact(), EcmaTarget::Es2018),
            "0"
        );
        let _ = u64_ty;
    }

    #[test]
    fn classifies_pod_byte_dags_and_rejects_non_byte_structs() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let ptr_u8 = TypeId(3);
        let arr_u8_4 = TypeId(4);
        let leaf_ty = TypeId(5);
        let tree2_ty = TypeId(6);
        let tree4_ty = TypeId(7);
        let ident_ty = TypeId(8);
        let pair_u32_ty = TypeId(9);
        let padded_ty = TypeId(10);

        interns.intern_type(mk_int(1, false, 8));
        interns.intern_type(mk_int(2, false, 32));
        let mut p = mk_base(
            3,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        );
        p.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(p);
        let mut a4 = mk_base(
            4,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        a4.js.is_indirect = true;
        interns.intern_type(a4);

        let mk_struct = |interns: &mut Interns,
                         id: u128,
                         name: &str,
                         fields: Vec<(&str, TypeId, u64)>,
                         size: u64| {
            let sname = interns.intern_str(name);
            let fds: Vec<FieldDescriptor> = fields
                .into_iter()
                .map(|(k, ty, offset)| FieldDescriptor {
                    key: FieldKey::Name(interns.intern_str(k)),
                    ty,
                    offset,
                })
                .collect();
            let mut d = mk_base(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: id as u64,
                    },
                    args: vec![],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: sname,
                        fields: mires_object::index_vec::IndexVec::from(fds),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                size,
            );
            d.js.is_indirect = true;
            interns.intern_type(d);
        };

        mk_struct(&mut interns, 5, "Leaf", vec![("data", u8_ty, 0)], 1);
        mk_struct(
            &mut interns,
            6,
            "Tree2",
            vec![("p1", leaf_ty, 0), ("p2", leaf_ty, 1)],
            2,
        );
        mk_struct(
            &mut interns,
            7,
            "Tree4",
            vec![("p1", tree2_ty, 0), ("p2", tree2_ty, 2)],
            4,
        );
        mk_struct(
            &mut interns,
            8,
            "Ident",
            vec![("head", ptr_u8, 0), ("tail", arr_u8_4, 4)],
            8,
        );
        mk_struct(
            &mut interns,
            9,
            "PairU32",
            vec![("a", u32_ty, 0), ("b", u32_ty, 4)],
            8,
        );
        mk_struct(
            &mut interns,
            10,
            "Padded",
            vec![("a", u8_ty, 0), ("b", u8_ty, 2)],
            4,
        );

        let (kind, sz, dag) =
            classify_pod_byte_dag(&interns.types, &interns, tree4_ty).expect("Tree4 homogeneous");
        assert_eq!(kind, PodByteKind::HomogeneousBytes);
        assert_eq!(sz, 4);
        let dag_js =
            jsast::expr_to_string_styled_for_target(&dag, Style::compact(), EcmaTarget::Es2018);
        assert!(
            dag_js.contains("\"p1\"") && dag_js.contains("\"p2\""),
            "unexpected DAG: {dag_js}"
        );

        let (ikind, isz, _) = classify_pod_byte_dag(&interns.types, &interns, ident_ty)
            .expect("Ident mixed byte+ptr");
        assert_eq!(ikind, PodByteKind::MixedBytePtr);
        assert_eq!(isz, 8);

        // Zero-padding multi-byte scalar structs classify as `PodScalars`, while structs with
        // padding holes remain rejected.
        let (pkind, psz, pdag) = classify_pod_byte_dag(&interns.types, &interns, pair_u32_ty)
            .expect("PairU32 zero-padding PodScalars");
        assert_eq!(pkind, PodByteKind::PodScalars);
        assert_eq!(psz, 8);
        let pdag_js =
            jsast::expr_to_string_styled_for_target(&pdag, Style::compact(), EcmaTarget::Es2018);
        assert!(pdag_js.contains("\"u32\""), "unexpected DAG: {pdag_js}");
        assert!(classify_pod_byte_dag(&interns.types, &interns, padded_ty).is_none());
    }

    #[test]
    fn classify_pod_byte_dag_accepts_one_byte_numeric_enum_and_elem_dag_handles_homogeneous_scalars(
    ) {
        use mires_jsast::jsast::Style;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::FieldDescriptor;

        let mut interns = Interns::default();
        let i32_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let u8_enum_ty = TypeId(3);
        let u16_enum_ty = TypeId(4);
        let two_enum_ty = TypeId(5);
        let wide_enum_struct_ty = TypeId(6);
        let pair_i32_ty = TypeId(7);
        let quad_i32_ty = TypeId(8);
        let triple_odd_ty = TypeId(9);
        let inner_u32_ty = TypeId(10);
        let outer_hetero_ty = TypeId(11);

        interns.intern_type(mk_int(1, true, 32));
        interns.intern_type(mk_int(2, false, 32));

        let mut e8 = mk_base(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::new(),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            1,
        );
        e8.js.shape = mires_object::jir::types::JsShape::Enum(
            mires_object::jir::types::WireEnumRepr::Number {
                width: mires_object::jir::types::IntWidth::W8,
                signed: false,
            },
        );
        interns.intern_type(e8);

        let mut e16 = mk_base(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 4,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::new(),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            2,
        );
        e16.js.shape = mires_object::jir::types::JsShape::Enum(
            mires_object::jir::types::WireEnumRepr::Number {
                width: mires_object::jir::types::IntWidth::W16,
                signed: false,
            },
        );
        interns.intern_type(e16);

        let mk_struct = |interns: &mut Interns,
                         id: u128,
                         name: &str,
                         fields: Vec<(&str, TypeId, u64)>,
                         size: u64| {
            let sname = interns.intern_str(name);
            let fds: Vec<FieldDescriptor> = fields
                .into_iter()
                .map(|(k, ty, offset)| FieldDescriptor {
                    key: FieldKey::Name(interns.intern_str(k)),
                    ty,
                    offset,
                })
                .collect();
            let mut d = mk_base(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: id as u64,
                    },
                    args: vec![],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: sname,
                        fields: mires_object::index_vec::IndexVec::from(fds),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                size,
            );
            d.js.is_indirect = true;
            interns.intern_type(d);
        };

        mk_struct(
            &mut interns,
            5,
            "TwoByteEnum",
            vec![("lead", u8_enum_ty, 0), ("trail", u8_enum_ty, 1)],
            2,
        );
        mk_struct(
            &mut interns,
            6,
            "WideEnumPair",
            vec![("a", u16_enum_ty, 0), ("b", u16_enum_ty, 2)],
            4,
        );
        mk_struct(
            &mut interns,
            7,
            "PairI32",
            vec![("a", i32_ty, 0), ("b", i32_ty, 4)],
            8,
        );
        mk_struct(
            &mut interns,
            8,
            "QuadI32",
            vec![("lo", pair_i32_ty, 0), ("hi", pair_i32_ty, 8)],
            16,
        );
        mk_struct(
            &mut interns,
            9,
            "OddFiveI32",
            vec![
                ("lo", pair_i32_ty, 0),
                ("hi", pair_i32_ty, 8),
                ("tail", i32_ty, 16),
            ],
            20,
        );
        mk_struct(
            &mut interns,
            10,
            "InnerU32",
            vec![("val", u32_ty, 0), ("extra", u32_ty, 4)],
            8,
        );
        mk_struct(
            &mut interns,
            11,
            "OuterHetero",
            vec![("inner", inner_u32_ty, 0), ("tag", u32_ty, 8)],
            12,
        );

        // 1-byte numeric enum struct is a HomogeneousBytes POD byte DAG (`utf_types` / `tinystr`),
        // while 2-byte numeric enum structs stay rejected by `classify_pod_byte_dag`.
        let (kind, sz, _) = classify_pod_byte_dag(&interns.types, &interns, two_enum_ty)
            .expect("TwoByteEnum homogeneous bytes");
        assert_eq!(kind, PodByteKind::HomogeneousBytes);
        assert_eq!(sz, 2);
        assert!(classify_pod_byte_dag(&interns.types, &interns, wide_enum_struct_ty).is_none());

        // `GenericArray<i32, U4>`-like even & odd-split trees classify under both modes.
        let (q_count, q_dag) =
            classify_pod_elem_dag(&interns.types, &interns, quad_i32_ty, i32_ty, true)
                .expect("QuadI32 array-like elem DAG");
        assert_eq!(q_count, 4);
        let q_js =
            jsast::expr_to_string_styled_for_target(&q_dag, Style::compact(), EcmaTarget::Es2018);
        assert!(q_js.contains("\"lo\"") && q_js.contains("\"hi\""), "{q_js}");

        let (odd_count, _) =
            classify_pod_elem_dag(&interns.types, &interns, triple_odd_ty, i32_ty, true)
                .expect("OddFiveI32 odd-split elem DAG");
        assert_eq!(odd_count, 5);

        let (auto_elem, auto_count, _) =
            classify_pod_elem_dag_auto(&interns.types, &interns, quad_i32_ty)
                .expect("QuadI32 auto elem DAG");
        assert_eq!(auto_elem, i32_ty);
        assert_eq!(auto_count, 4);

        // Non-array-like heterogeneous field nesting (`Outer { inner: Inner { u32, u32 }, tag: u32 }`)
        // is excluded when `require_array_like = true` (preserving `prefix` chains), but still
        // accepted for explicit array/slice reinterpretations (`require_array_like = false`).
        assert!(
            classify_pod_elem_dag(&interns.types, &interns, outer_hetero_ty, u32_ty, true)
                .is_none()
        );
        let (h_count, _) =
            classify_pod_elem_dag(&interns.types, &interns, outer_hetero_ty, u32_ty, false)
                .expect("OuterHetero allowed when require_array_like=false");
        assert_eq!(h_count, 3);
    }

    #[test]
    fn optimized_pod_transmute_and_float_raw_eq_use_shared_scratch_views() {
        use crate::lower::js::ItemSummary;
        use crate::lower::plan::Plan;
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::opts::{OptimizerConfig, Opts};

        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u16_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let arr_u8_16 = TypeId(4);
        let arr_u16_8 = TypeId(5);
        let arr_u8_80 = TypeId(6);
        let arr_u16_40 = TypeId(7);
        let padded_ty = TypeId(8);
        let arr_u8_8 = TypeId(9);

        interns.intern_type(mk_int(1, false, 8));
        interns.intern_type(mk_int(2, false, 16));
        interns.intern_type(mk_int(3, false, 32));
        interns.intern_type(mk_base(
            4,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
        ));
        interns.intern_type(mk_base(
            5,
            TypeKind::Array {
                element: u16_ty,
                length: 8,
            },
            16,
        ));
        interns.intern_type(mk_base(
            6,
            TypeKind::Array {
                element: u8_ty,
                length: 80,
            },
            80,
        ));
        interns.intern_type(mk_base(
            7,
            TypeKind::Array {
                element: u16_ty,
                length: 40,
            },
            80,
        ));
        let k_a = interns.intern_str("a");
        let k_b = interns.intern_str("b");
        let s_pad = interns.intern_str("Padded");
        interns.intern_type(mk_base(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_pad,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_a),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_b),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        ));
        interns.intern_type(mk_base(
            9,
            TypeKind::Array {
                element: u8_ty,
                length: 8,
            },
            8,
        ));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: u8_ty,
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
        let summary = ItemSummary::synthetic_available(mires_object::item::JsName::from("f"), None);
        let opt_opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let cx_opt = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opt_opts,
            &summary,
            None,
        );

        // Dense <= 64B transmute reuses `__rt._pod_dv`.
        let dense_js = jsast::expr_to_string(
            &pod_transmute_arrow(&cx_opt, arr_u8_16, arr_u16_8, false).expect("dense transmute"),
        );
        assert!(
            dense_js.contains("const $dv = __rt._pod_dv;")
                && !dense_js.contains("new ArrayBuffer("),
            "dense <= 64B transmute must reuse __rt._pod_dv:\n{dense_js}"
        );

        // > 64B transmute keeps fresh `ArrayBuffer`.
        let big_js = jsast::expr_to_string(
            &pod_transmute_arrow(&cx_opt, arr_u8_80, arr_u16_40, false).expect("big transmute"),
        );
        assert!(
            big_js.contains("new DataView(new ArrayBuffer(80))"),
            "> 64B transmute must allocate fresh ArrayBuffer:\n{big_js}"
        );

        // Padded struct keeps fresh zero-initialized `ArrayBuffer`.
        let pad_js = jsast::expr_to_string(
            &pod_transmute_arrow(&cx_opt, padded_ty, arr_u8_8, false).expect("padded transmute"),
        );
        assert!(
            pad_js.contains("new DataView(new ArrayBuffer(8))"),
            "padded transmute must not expose stale scratch bytes:\n{pad_js}"
        );

        // Float `raw_eq` uses `__rt._bc_f32`/`__rt._bc_u32` and `__rt._bc_f64`/`__rt._bc_i32`.
        let eq_f32 = jsast::expr_to_string(&emit_pod_raw_eq(
            &cx_opt,
            &PodNode::Scalar(PodScalar::Float { bits: 32 }),
            jsast::id("a"),
            jsast::id("b"),
        ));
        assert_eq!(
            eq_f32,
            "(__rt._bc_f32[0] = a, __rt._bc_u32[0]) === (__rt._bc_f32[0] = b, __rt._bc_u32[0])"
        );
        let eq_f64 = jsast::expr_to_string(&emit_pod_raw_eq(
            &cx_opt,
            &PodNode::Scalar(PodScalar::Float { bits: 64 }),
            jsast::id("a"),
            jsast::id("b"),
        ));
        assert!(
            eq_f64.contains("__rt._bc_f64[0] = $fl0")
                && eq_f64.contains("const $lo0 = __rt._bc_i32[0]")
                && eq_f64.contains("const $hi0 = __rt._bc_i32[1]")
                && eq_f64.contains("__rt._bc_f64[0] = $fr0")
                && !eq_f64.contains("Float64Array.of"),
            "optimized f64 raw_eq must use shared _bc_f64/_bc_i32 scratch views:\n{eq_f64}"
        );
    }

    fn build_pod_flat_codec_fixture() -> (Interns, crate::plan::pod_flat::PodFlatPlan) {
        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(3);
        let flat4_ty = TypeId(4);

        let k_a = interns.intern_str("a");
        let k_b = interns.intern_str("b");
        let k_hdr = interns.intern_str("hdr");
        let k_buf = interns.intern_str("buf");
        let n_flat = interns.intern_str("Flat4");
        let n_outer = interns.intern_str("OuterMixed");
        let n_pair = interns.intern_str("OuterPair");

        interns.intern_type(mk_int(1, false, 8));
        interns.intern_type(mk_int(2, true, 8));
        interns.intern_type(mk_int(3, false, 32));

        let mut d_flat = mk_base(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_flat,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_a),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_b),
                            ty: u8_ty,
                            offset: 1,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        d_flat.js.is_indirect = true;
        d_flat.js.needs_clone = true;
        interns.intern_type(d_flat);

        let mut d_outer = mk_base(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_outer,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_hdr),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_buf),
                            ty: flat4_ty,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_outer.js.is_indirect = true;
        d_outer.js.needs_clone = true;
        interns.intern_type(d_outer);

        let mut d_pair = mk_base(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_pair,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_a),
                            ty: flat4_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_b),
                            ty: flat4_ty,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_pair.js.is_indirect = true;
        d_pair.js.needs_clone = true;
        interns.intern_type(d_pair);

        let mut d_arr = mk_base(
            7,
            TypeKind::Array {
                element: u32_ty,
                length: 2,
            },
            8,
        );
        d_arr.js.is_indirect = true;
        interns.intern_type(d_arr);

        let mut layouts = BTreeMap::new();
        layouts.insert(
            flat4_ty,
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
        (interns, PodFlatPlan::from_layouts(layouts))
    }

    #[test]
    fn pod_flat_codec_and_byte_elem_dags_handle_flat_root_and_nested_fields() {
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
        use mires_object::opts::{OptimizerConfig, Opts};

        use crate::lower::js::host;
        use crate::lower::plan::Plan;

        let (interns, pf) = build_pod_flat_codec_fixture();
        let u8_ty = TypeId(1);
        let i8_ty = TypeId(2);
        let flat4_ty = TypeId(4);
        let outer_mixed_ty = TypeId(5);
        let outer_pair_ty = TypeId(6);
        let arr_u32_2 = TypeId(7);

        // 1. Root PodFlat MUST return `None` for byte & elem DAGs (never wrapped in a Proxy).
        assert!(
            classify_pod_byte_dag_with_pod_flat(&interns.types, &interns, flat4_ty, Some(&pf))
                .is_none()
        );
        assert!(classify_pod_elem_dag_with_pod_flat(
            &interns.types,
            &interns,
            flat4_ty,
            u8_ty,
            true,
            Some(&pf),
        )
        .is_none());
        assert!(classify_pod_elem_dag_auto_with_pod_flat(
            &interns.types,
            &interns,
            flat4_ty,
            Some(&pf),
        )
        .is_none());

        // 2. Outer struct containing a PodFlat field gets an `"a"` array node in byte DAG!
        let (kind, size, dag) = classify_pod_byte_dag_with_pod_flat(
            &interns.types,
            &interns,
            outer_mixed_ty,
            Some(&pf),
        )
        .expect("outer mixed byte DAG");
        assert_eq!(kind, PodByteKind::PodScalars);
        assert_eq!(size, 8);
        let dag_js = jsast::expr_to_string(&dag);
        assert!(
            dag_js.contains("[\"a\",")
                && dag_js.contains(", 1, 4]")
                && !dag_js.contains("\"a\", \"b\""),
            "PodFlat field inside outer struct must emit byte array DAG node: {dag_js}"
        );

        // 3. Outer struct of two PodFlat fields gets an `"a"` node for matching `u8` elem DAG,
        //    and rejects mismatched signedness `i8`.
        let (cnt, elem_dag) = classify_pod_elem_dag_with_pod_flat(
            &interns.types,
            &interns,
            outer_pair_ty,
            u8_ty,
            true,
            Some(&pf),
        )
        .expect("outer pair elem DAG");
        assert_eq!(cnt, 8);
        let elem_dag_js = jsast::expr_to_string(&elem_dag);
        assert!(
            elem_dag_js.contains("[\"a\",") && elem_dag_js.contains(", 1, 4]"),
            "PodFlat field in outer elem DAG must emit array node: {elem_dag_js}"
        );
        assert!(classify_pod_elem_dag_with_pod_flat(
            &interns.types,
            &interns,
            outer_pair_ty,
            i8_ty,
            true,
            Some(&pf),
        )
        .is_none());

        // 4. `classify_pod_with_pod_flat` yields `PodNode::FlatBytes`, dense_size == 4,
        //    `pod_transmute_arrow` unpacks `new Uint8Array(4)`, and `emit_pod_raw_eq` uses `.every`.
        let flat_node = classify_pod_with_pod_flat(
            &interns.types,
            &interns,
            flat4_ty,
            ThinPtrPolicy::Forbid,
            Some(&pf),
        )
        .expect("FlatBytes node");
        assert!(matches!(
            flat_node,
            PodNode::FlatBytes {
                signed: false,
                length: 4
            }
        ));
        assert_eq!(pod_node_dense_size(&flat_node), Some(4));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: u8_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_test"), None);
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: host::EMPTY_ITEMS,
            pod_flat: Some(&pf),
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let arrow = pod_transmute_arrow(&cx, arr_u32_2, outer_mixed_ty, false)
            .expect("transmute to outer struct with PodFlat field");
        let arrow_js = jsast::expr_to_string(&arrow);
        assert!(
            arrow_js.contains("new Uint8Array(4)") && arrow_js.contains("__rt._pod_dv"),
            "transmute into outer struct with PodFlat must unpack Uint8Array(4) via _pod_dv:\n{arrow_js}"
        );
        let eq_js = jsast::expr_to_string(&emit_pod_raw_eq(
            &cx,
            &flat_node,
            jsast::id("x"),
            jsast::id("y"),
        ));
        assert_eq!(eq_js, "x.every(($e, $i) => $e === y[$i])");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds closure/coroutine-closure JIR type table covering positive and fail-closed DAG cases"
    )]
    fn closure_and_coroutine_closure_pod_dags_match_tuples_and_fail_closed() {
        use mires_object::jir::types::TransparentField;

        let mut interns = Interns::new();
        let unit_ty = TypeId(100);
        let u8_ty = TypeId(101);
        let u32_ty = TypeId(102);
        let u64_ty = TypeId(103);
        let string_ty = TypeId(104);
        let sig_ty = TypeId(105);
        let maybe_sig_ty = TypeId(106);
        let maybe_u32_ty = TypeId(107);
        let maybe_u8_ty = TypeId(108);
        let byte_sig_ty = TypeId(109);
        let maybe_byte_sig_ty = TypeId(110);

        let clos_sig_ty = TypeId(111);
        let clos_zst_sig_ty = TypeId(112);
        let coro_sig_ty = TypeId(113);
        let clos_u32_ty = TypeId(114);
        let clos_u8_ty = TypeId(115);
        let clos_byte_sig_ty = TypeId(116);
        let clos_pair_u32_ty = TypeId(117);
        let struct_pair_u32_ty = TypeId(118);

        let clos_malformed_fields_ty = TypeId(119);
        let clos_oob_idx_ty = TypeId(120);
        let clos_padded_ty = TypeId(121);
        let clos_offset4_ty = TypeId(122);
        let clos_hetero_ty = TypeId(123);
        let clos_empty_nonzero_ty = TypeId(124);

        let mut d_unit = mk_base(unit_ty.0, TypeKind::Tuple(Vec::new()), 0);
        d_unit.js.is_indirect = true;
        interns.intern_type(d_unit);
        interns.intern_type(mk_int(u8_ty.0, false, 8));
        interns.intern_type(mk_int(u32_ty.0, false, 32));
        interns.intern_type(mk_int(u64_ty.0, false, 64));

        let s_string = interns.intern_str("String");
        let mut d_string = mk_base(
            string_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_string,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            12,
        );
        d_string.js.is_indirect = true;
        interns.intern_type(d_string);

        let s_sig = interns.intern_str("Sig");
        let f_value = interns.intern_str("value");
        let f_label = interns.intern_str("label");
        let sig_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_value),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_label),
                ty: string_ty,
                offset: 4,
            },
        ];
        let mut d_sig = mk_base(
            sig_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_sig,
                    fields: mires_object::index_vec::IndexVec::from(sig_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        d_sig.js.is_indirect = true;
        interns.intern_type(d_sig);

        let s_bsig = interns.intern_str("ByteSig");
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        let bsig_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: u8_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: u8_ty,
                offset: 1,
            },
        ];
        let mut d_bsig = mk_base(
            byte_sig_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_bsig,
                    fields: mires_object::index_vec::IndexVec::from(bsig_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            2,
        );
        d_bsig.js.is_indirect = true;
        interns.intern_type(d_bsig);

        let s_pair = interns.intern_str("PairU32");
        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: u32_ty,
                offset: 4,
            },
        ];
        let mut d_pair = mk_base(
            struct_pair_u32_ty.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_pair,
                    fields: mires_object::index_vec::IndexVec::from(pair_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d_pair.js.is_indirect = true;
        interns.intern_type(d_pair);

        let mk_maybe_uninit = |id: TypeId, inner: TypeId, size: u64, hash: u64, name| {
            let mut d = mk_base(
                id.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Union {
                        name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner,
                            offset: 0,
                        }]),
                        opaque: false,
                    },
                },
                size,
            );
            d.js.is_indirect = false;
            d.js.crosses_transparent_union = true;
            d.js.transparent = Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: inner,
            });
            d.js.peeled = inner;
            d
        };
        let s_mu = interns.intern_str("MaybeUninit");
        interns.intern_type(mk_maybe_uninit(maybe_sig_ty, sig_ty, 16, 10, s_mu));
        interns.intern_type(mk_maybe_uninit(maybe_u32_ty, u32_ty, 4, 11, s_mu));
        interns.intern_type(mk_maybe_uninit(maybe_u8_ty, u8_ty, 1, 12, s_mu));
        interns.intern_type(mk_maybe_uninit(maybe_byte_sig_ty, byte_sig_ty, 2, 13, s_mu));

        let mk_closure = |id: TypeId,
                          hash: u64,
                          upvars: Vec<TypeId>,
                          fields: Vec<FieldDescriptor>,
                          size: u64| {
            let mut d = mk_base(
                id.0,
                TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 4,
                        local_hash: hash,
                    },
                    upvars,
                    fn_pointer_shim: None,
                },
                size,
            );
            d.js.is_indirect = true;
            d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(fields),
            );
            d
        };

        interns.intern_type(mk_closure(
            clos_sig_ty,
            1,
            vec![maybe_sig_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_sig_ty,
                offset: 0,
            }],
            16,
        ));
        interns.intern_type(mk_closure(
            clos_zst_sig_ty,
            2,
            vec![unit_ty, maybe_sig_ty],
            vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: unit_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: maybe_sig_ty,
                    offset: 0,
                },
            ],
            16,
        ));
        let mut d_coro = mk_base(
            coro_sig_ty.0,
            TypeKind::CoroutineClosure {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 3,
                },
                upvars: vec![maybe_sig_ty],
            },
            16,
        );
        d_coro.js.is_indirect = true;
        d_coro.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_sig_ty,
                offset: 0,
            }]),
        );
        interns.intern_type(d_coro);
        interns.intern_type(mk_closure(
            clos_u32_ty,
            4,
            vec![maybe_u32_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_u32_ty,
                offset: 0,
            }],
            4,
        ));
        interns.intern_type(mk_closure(
            clos_u8_ty,
            5,
            vec![maybe_u8_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_u8_ty,
                offset: 0,
            }],
            1,
        ));
        interns.intern_type(mk_closure(
            clos_byte_sig_ty,
            6,
            vec![maybe_byte_sig_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_byte_sig_ty,
                offset: 0,
            }],
            2,
        ));
        interns.intern_type(mk_closure(
            clos_pair_u32_ty,
            7,
            vec![u32_ty, u32_ty],
            vec![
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
            8,
        ));

        // Adversarial / malformed descriptors.
        interns.intern_type(mk_closure(
            clos_malformed_fields_ty,
            20,
            vec![maybe_sig_ty],
            Vec::new(),
            16,
        ));
        interns.intern_type(mk_closure(
            clos_oob_idx_ty,
            21,
            vec![maybe_sig_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(5),
                ty: maybe_sig_ty,
                offset: 0,
            }],
            16,
        ));
        interns.intern_type(mk_closure(
            clos_padded_ty,
            22,
            vec![maybe_sig_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_sig_ty,
                offset: 0,
            }],
            24,
        ));
        interns.intern_type(mk_closure(
            clos_offset4_ty,
            23,
            vec![maybe_sig_ty],
            vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: maybe_sig_ty,
                offset: 4,
            }],
            20,
        ));
        interns.intern_type(mk_closure(
            clos_hetero_ty,
            24,
            vec![u32_ty, u64_ty],
            vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: u64_ty,
                    offset: 4,
                },
            ],
            12,
        ));
        interns.intern_type(mk_closure(
            clos_empty_nonzero_ty,
            25,
            Vec::new(),
            Vec::new(),
            4,
        ));

        // 1. Single-capture Closure & CoroutineClosure over non-POD indirect Sig.
        let (cnt, dag) = classify_pod_elem_dag(&interns.types, &interns, clos_sig_ty, sig_ty, true)
            .expect("Closure([MaybeUninit<Sig>]) elem DAG");
        assert_eq!(cnt, 1);
        assert_eq!(jsast::expr_to_string(&dag), "[5, [\"t\", 1, [0, 0, 0, 1]]]");

        let (cnt_coro, dag_coro) =
            classify_pod_elem_dag(&interns.types, &interns, coro_sig_ty, sig_ty, true)
                .expect("CoroutineClosure([MaybeUninit<Sig>]) elem DAG");
        assert_eq!(cnt_coro, 1);
        assert_eq!(
            jsast::expr_to_string(&dag_coro),
            "[5, [\"t\", 1, [0, 0, 0, 1]]]"
        );

        // 2. Multi-upvar Closure with ZST + 1 live upvar preserves arity 2 and index 1.
        let (cnt_zst, dag_zst) =
            classify_pod_elem_dag(&interns.types, &interns, clos_zst_sig_ty, sig_ty, true)
                .expect("Closure([(), MaybeUninit<Sig>]) elem DAG");
        assert_eq!(cnt_zst, 1);
        assert_eq!(
            jsast::expr_to_string(&dag_zst),
            "[5, [\"t\", 2, [0, 1, 0, 1]]]"
        );

        // 3. Direct scalar closure (`u32`, `u8`) + byte/auto/common DAGs.
        let (cnt_u32, dag_u32) =
            classify_pod_elem_dag(&interns.types, &interns, clos_u32_ty, u32_ty, true)
                .expect("Closure([MaybeUninit<u32>]) elem DAG");
        assert_eq!(cnt_u32, 1);
        assert_eq!(
            jsast::expr_to_string(&dag_u32),
            "[0, [\"t\", 1, [0, 0, 0, 1]]]"
        );
        assert!(matches!(
            classify_pod(&interns.types, &interns, clos_u8_ty, ThinPtrPolicy::Forbid),
            Some(PodNode::Tuple { arity: 1, .. })
        ));
        let (bkind, bsz, bdag) = classify_pod_byte_dag(&interns.types, &interns, clos_byte_sig_ty)
            .expect("Closure([MaybeUninit<ByteSig>]) byte DAG");
        assert_eq!(bkind, PodByteKind::HomogeneousBytes);
        assert_eq!(bsz, 2);
        assert!(
            jsast::expr_to_string(&bdag).contains("[\"t\", 1, [0, 0, 1, 2]]"),
            "unexpected byte DAG: {}",
            jsast::expr_to_string(&bdag)
        );
        let (auto_leaf, auto_cnt, _) =
            classify_pod_elem_dag_auto(&interns.types, &interns, clos_pair_u32_ty)
                .expect("Closure([u32, u32]) auto elem DAG");
        assert_eq!((auto_leaf, auto_cnt), (u32_ty, 2));
        let (fc, _, tc, _) = classify_common_pod_elem_dags(
            &interns.types,
            &interns,
            struct_pair_u32_ty,
            clos_pair_u32_ty,
        )
        .expect("PairU32 vs Closure([u32, u32]) common elem DAG");
        assert_eq!((fc, tc), (2, 2));

        // 4. Fail-closed checks for malformed/mismatched closures.
        for bad in [
            clos_malformed_fields_ty,
            clos_oob_idx_ty,
            clos_padded_ty,
            clos_offset4_ty,
            clos_hetero_ty,
            clos_empty_nonzero_ty,
        ] {
            assert!(
                classify_pod_elem_dag(&interns.types, &interns, bad, sig_ty, true).is_none(),
                "malformed/mismatched closure {bad:?} must fail closed in classify_pod_elem_dag"
            );
        }
        for bad in [
            clos_malformed_fields_ty,
            clos_oob_idx_ty,
            clos_empty_nonzero_ty,
        ] {
            assert!(
                classify_pod(&interns.types, &interns, bad, ThinPtrPolicy::Forbid).is_none(),
                "malformed closure {bad:?} must fail closed in classify_pod"
            );
        }
        assert!(
            classify_pod_byte_dag(&interns.types, &interns, clos_malformed_fields_ty).is_none()
        );
        assert!(classify_pod_byte_dag(&interns.types, &interns, clos_oob_idx_ty).is_none());
        assert!(
            classify_pod_elem_dag_auto(&interns.types, &interns, clos_malformed_fields_ty)
                .is_none()
        );
        assert!(classify_common_pod_elem_dags(
            &interns.types,
            &interns,
            clos_malformed_fields_ty,
            struct_pair_u32_ty,
        )
        .is_none());
    }
}
