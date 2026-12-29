//! Type classification, layout predicates, and struct field access helpers.

use std::collections::HashSet;

use mires_jsast::jsast::{self, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, FieldKey, IntWidth, NominalAbi, PinnedBoundary, TypeId, TypeKind, TypeTable,
};

pub(in crate::lower::js) fn field_key_name(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(name) => Some(interns.str(name)?.to_owned()),
        FieldKey::Index(index) => Some(index.to_string()),
        FieldKey::Transparent => None,
    }
}

/// Whether `ty` (or any transparent wrapper layer along its peeling chain) is a
/// [`PinnedBoundary::Host`] opaque JS handle (`mires::HostHandle`, `mires::JsValue`,
/// `MaybeUninit<JsValue>`, `ManuallyDrop<JsValue>`, etc.).
///
/// At runtime these hold arbitrary JavaScript values (objects, arrays, Maps, functions, symbols)
/// rather than the placeholder `u32` that `table.peeled(ty)` exposes, so they must never be
/// coerced through numeric scalar byte views (`scale_scalar` / `unscale_scalar` / POD numeric
/// byte leaves).
pub fn is_host_boundary(table: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..32 {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if desc.boundary() == PinnedBoundary::Host {
            return true;
        }
        let Some(tf) = desc.js.transparent else {
            return false;
        };
        if tf.ty == ty {
            return false;
        }
        ty = tf.ty;
    }
    false
}

/// The JavaScript key of a field descriptor's `FieldKey::Name`.
pub fn key_name(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => interns.str(id).map(str::to_owned),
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
        abi,
        boundary,
        kind: AdtKind::Struct { meta, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    *boundary == PinnedBoundary::None
        && meta.boundary_kind == mires_object::jir::types::StructBoundaryKind::None
        && *abi == NominalAbi::Rust
        && meta.candidate == mires_object::jir::types::StructCandidate::None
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

/// `base.name`, `base[i]`, or `base` itself for the field of a transparent wrapper
/// (`value.rs:851-857`).
pub fn field_expr(interns: &Interns, base: Expr, key: FieldKey) -> Expr {
    match key {
        FieldKey::Name(id) => jsast::member(
            base,
            interns
                .str(id)
                .expect("invariant: field name StrId must be interned"),
        ),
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
    jsast::define_own_proto_prop(base, value)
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
    if table.is_primitive_enum(ty)
        || matches!(
            table.enum_repr(ty),
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            ))
        )
    {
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
