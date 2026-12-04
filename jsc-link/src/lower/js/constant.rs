//! Constants: a [`ConstTree`] as a JavaScript expression at a type, the hoisted-constant names v1
//! shares, the caller `Location` value, and the `static` initializer (v1 `backend/src/constant.rs`
//! and `intrinsics.rs::caller_location_value`, over the decoded tree instead of an allocation).

use std::collections::BTreeSet;

use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::origin::SourceFact;
use rcgjs_object::jir::semantic::{
    CallSemantic, Callee, ConstTree, DefinitionId, GlobalReference, StaticStep,
};
use rcgjs_object::jir::types::{
    EnumRepr, FieldKey, IntRepr, NominalForm, TypeId, TypeKind, TypeTable,
};
use rcgjs_object::jir::Interns;
use rcgjs_object::jsast::{self, Expr};
use rcgjs_object::ptr;

use super::value::{self, TAG};
use super::{decline, JsCx, Res};

/// The byte length from which a `&str` constant is hoisted into a shared `const`
/// (`constant.rs:44`).
pub const HOIST_STRING_BYTES: usize = 32;

/// v1 `naming.rs::hash64`: FNV-1a over the key of a synthetic item.
pub fn hash64(bytes: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for byte in bytes.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// The name v1 gives a hoisted constant: `<prefix>$h<16 hex digits of hash64(key)>`
/// (`naming.rs::readable` for a prefix that is already an identifier).
pub fn hoisted_name(prefix: &str, key: &str) -> String {
    format!("{prefix}$h{:016x}", hash64(key))
}

impl<'a> JsCx<'a> {
    /// A `&str` literal: the shared `const` v1 hoisted it into when this item's baseline
    /// references that constant, the inline literal otherwise.
    ///
    /// The producer decided whether to hoist (`js-hoist-consts`) and the item's `deps` say what it
    /// decided: a hoisted string is referenced by name there. Following `deps` rather than the
    /// link-time option is what keeps the lowering's `refs` equal to the baseline's.
    ///
    /// Under `js-str=bytes` the literal is the byte string of `text` (`lower/bstr.rs`). The shared
    /// `const` the producer hoisted holds the UTF-16 text, which is the same string only when the
    /// text is ASCII, so a non-ASCII literal is spelled inline.
    /// A deduplicated module-level `{ $b, $o, $l }` fat-slice `&'static str` constant used when
    /// selective `&str` provenance analysis promotes `&str` to fat slices.
    pub fn fat_str_literal(&mut self, text: &str) -> Expr {
        let init = jsast::rt_call("str_bytes", vec![jsast::string(text)]);
        if self.items.is_empty() {
            return init;
        }
        let name = hoisted_name("$fs", text);
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(name.clone()))
            .or_insert(init);
        jsast::id(name)
    }

    pub fn string_literal(&mut self, text: &str) -> Expr {
        if self.fat_str {
            return self.fat_str_literal(text);
        }
        let bytes = self.bstr_enabled();
        if text.len() >= HOIST_STRING_BYTES {
            let name = hoisted_name("s", text);
            if self.summary.deps.iter().any(|dep| dep == &name) {
                if !bytes || text.is_ascii() {
                    return jsast::id(name);
                }
                return jsast::id(hoisted_name("bs", text));
            }
        }
        if bytes {
            return jsast::string(crate::lower::bstr::byte_string(text));
        }
        jsast::string(text)
    }

    /// A [`ConstTree`] as the JavaScript value of type `ty` (v1 `constant.rs`).
    pub fn const_expr(&mut self, tree: &ConstTree, ty: TypeId) -> Res<Expr> {
        self.const_expr_at(tree, ty, 0)
    }

    /// Lowers a 64-bit integer [`ConstTree`] directly to a signed-`Int32` `(lo, hi)` pair.
    pub fn const_i64_pair(&self, tree: &ConstTree, ty: TypeId) -> Option<(Expr, Expr)> {
        let mut cur_ty = ty;
        let mut cur_tree = tree;
        for _ in 0..16 {
            let descriptor = self.table.get(cur_ty)?;
            if let Some(inner) = descriptor.js.transparent {
                if let ConstTree::Aggregate(fields) = cur_tree {
                    if let TypeKind::Adt {
                        form: NominalForm::Struct,
                        variants,
                        ..
                    } = &descriptor.kind
                    {
                        if let [variant] = variants.as_slice() {
                            if fields.len() == variant.fields.len() {
                                if let Some(sub) = fields.get(inner.field as usize) {
                                    cur_tree = sub;
                                }
                            }
                        }
                    }
                }
                cur_ty = inner.ty;
                continue;
            }
            if let TypeKind::Pattern(base) = descriptor.kind {
                cur_ty = base;
                continue;
            }
            break;
        }
        if !super::i64_pair::is_i64(self.table, cur_ty) {
            return None;
        }
        match cur_tree {
            ConstTree::Scalar { bits, .. } => Some(super::i64_pair::literal_pair(*bits)),
            _ => None,
        }
    }

    fn const_expr_at(&mut self, tree: &ConstTree, ty: TypeId, depth: u32) -> Res<Expr> {
        if depth > 256 {
            return Err(decline(
                OpClass::Constant,
                "constant tree deeper than 256 levels",
            ));
        }
        let table = self.table;
        let interns = self.interns;
        let Some(descriptor) = table.get(ty) else {
            return Err(decline(
                OpClass::Constant,
                format!("constant at type {:032x} missing from the type table", ty.0),
            ));
        };
        // A transparent wrapper *is* its field: backend-transparent wrappers were already decoded
        // at the field's type (`encode.rs::const_tree`), while link-time erased single-field
        // newtypes may carry a `ConstTree::Aggregate` matching the struct's variant fields when
        // the peeled inner type cannot itself be a `ConstTree::Aggregate`.
        if let Some(inner) = descriptor.js.transparent {
            if let ConstTree::Aggregate(fields) = tree {
                let inner_is_aggregate = table.get(table.peeled(inner.ty)).is_some_and(|d| {
                    matches!(
                        d.kind,
                        TypeKind::Adt {
                            form: NominalForm::Struct | NominalForm::Union,
                            ..
                        } | TypeKind::Tuple(_)
                            | TypeKind::Array { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::CoroutineClosure { .. }
                    )
                });
                if !inner_is_aggregate {
                    if let TypeKind::Adt {
                        form: NominalForm::Struct,
                        variants,
                        ..
                    } = &descriptor.kind
                    {
                        if let [variant] = variants.as_slice() {
                            if fields.len() == variant.fields.len() {
                                if let Some(sub) = fields.get(inner.field as usize) {
                                    return self.const_expr_at(sub, inner.ty, depth + 1);
                                }
                            }
                        }
                    }
                }
            }
            return self.const_expr_at(tree, inner.ty, depth + 1);
        }
        if let TypeKind::Pattern(base) = descriptor.kind {
            return self.const_expr_at(tree, base, depth + 1);
        }
        match tree {
            ConstTree::Unit => Ok(jsast::undefined()),
            ConstTree::Scalar { bits, .. } => self.scalar_expr(*bits, ty),
            ConstTree::Str(id) => {
                let text = interns.str(*id).unwrap_or("");
                if value::is_str(table, ty) {
                    // An unsized `str` tail field inside a struct constant is stored as its UTF-8
                    // byte array so `tail_slice` and `DerefCarry::Str(FatMut)` observe a buffer.
                    let bytes = text
                        .as_bytes()
                        .iter()
                        .map(|&b| jsast::num(b as f64))
                        .collect();
                    Ok(jsast::array(bytes))
                } else if value::is_mutable_ptr(table, ty) {
                    let bytes = text
                        .as_bytes()
                        .iter()
                        .map(|&b| jsast::num(b as f64))
                        .collect();
                    Ok(ptr::fat_slice(
                        jsast::array(bytes),
                        jsast::num(0),
                        jsast::num(text.len() as f64),
                    ))
                } else if self.fat_str {
                    Ok(self.fat_str_literal(text))
                } else if value::is_mut_str_ptr(table, ty) {
                    let bytes = text
                        .as_bytes()
                        .iter()
                        .map(|&b| jsast::num(b as f64))
                        .collect();
                    Ok(ptr::fat_slice(
                        jsast::array(bytes),
                        jsast::num(0),
                        jsast::num(text.len() as f64),
                    ))
                } else {
                    Ok(self.string_literal(text))
                }
            }
            ConstTree::Address(address) => Ok(jsast::num(*address as f64)),
            ConstTree::Global { target, offset } => self.global_expr(target, *offset, ty),
            ConstTree::StaticField { target, path } => self.static_field_expr(target, path, ty),
            ConstTree::StaticSlice {
                target,
                path,
                start,
                length,
            } => self.static_slice_expr(target, path, *start, *length),
            ConstTree::Aggregate(fields) => self.aggregate_expr(fields, ty, depth),
            ConstTree::Variant { variant, fields } => {
                if let Some(pointee) = value::pointee_of(table, ty) {
                    return self.memory_slot_expr(fields, *variant, ty, pointee, depth);
                }
                let variants = table.variants(ty);
                let Some(descriptor) = variants.get(*variant as usize) else {
                    return Err(decline(
                        OpClass::Constant,
                        format!(
                            "constant names variant {variant} of an enum with {} variants",
                            variants.len()
                        ),
                    ));
                };
                let mut entries = Vec::with_capacity(fields.len());
                for (field, tree) in descriptor.fields.iter().zip(fields) {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    entries.push((key, self.const_expr_at(tree, field.ty, depth + 1)?));
                }
                let expr =
                    value::enum_value(table, interns, ty, *variant, entries).ok_or_else(|| {
                        decline(
                            OpClass::Constant,
                            "a variant constant at a type that is not an enum",
                        )
                    })?;
                Ok(self.pad_const_enum(ty, expr))
            }
            ConstTree::Reference(inner) => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a reference constant at a type that is not a pointer",
                    ));
                };
                self.reference_expr(inner, ty, pointee, depth)
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => self.dyn_const_expr(data, *concrete, *vtable, depth),
            ConstTree::Slice(elements) => {
                if let Some(TypeKind::Slice(element)) = value::kind(table, ty) {
                    let element = *element;
                    let items = elements
                        .iter()
                        .map(|tree| self.const_expr_at(tree, element, depth + 1))
                        .collect::<Res<Vec<_>>>()?;
                    return Ok(jsast::array(items));
                }
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a slice constant at a type that is not a pointer",
                    ));
                };
                if !matches!(value::kind(table, pointee), Some(TypeKind::Slice(_))) {
                    return self.memory_slot_expr(elements, 0, ty, pointee, depth);
                }
                self.slice_expr(elements, ty, pointee, depth)
            }
            ConstTree::SliceAddress { address, length } => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a provenance-free slice constant at a type that is not a pointer",
                    ));
                };
                self.slice_address_expr(*address, *length, pointee)
            }
        }
    }

    /// Pads an internal `EnumRepr::IntTag { fieldless: false }` constant enum literal to its
    /// canonical monomorphic V8 Hidden Class under optimization, including enums nested inside
    /// `ConstTree::Aggregate`, `ConstTree::Slice`, `ConstTree::Reference`, and `static` values.
    fn pad_const_enum(&self, ty: TypeId, expr: Expr) -> Expr {
        if self.opts.is_optimized() {
            value::pad_uniform_int_tag_expr(self.table, self.interns, self.table.peeled(ty), expr)
        } else {
            expr
        }
    }

    /// The JS key of a field descriptor, for a struct or variant object.
    fn field_key_name(&self, key: FieldKey) -> Res<String> {
        match key {
            FieldKey::Name(id) => Ok(self.interns.str(id).unwrap_or("").to_owned()),
            FieldKey::Index(index) => Ok(format!("_{index}")),
            FieldKey::Transparent => Err(decline(
                OpClass::Constant,
                "a named field of a zero-sized aggregate has no key in the type table",
            )),
        }
    }

    /// `Scalar { bits }` at `ty` (`constant.rs::scalar_to_expr`): the primitives directly, and
    /// the register-sized aggregates by reading the bits at their type.
    fn scalar_expr(&self, bits: u128, ty: TypeId) -> Res<Expr> {
        self.scalar_expr_at(bits, ty, 0)
    }

    fn scalar_expr_at(&self, bits: u128, ty: TypeId, depth: u32) -> Res<Expr> {
        if depth > 256 {
            return Err(decline(
                OpClass::Constant,
                "scalar constant type deeper than 256 levels",
            ));
        }
        let table = self.table;
        let Some(descriptor) = table.get(ty) else {
            return Err(decline(
                OpClass::Constant,
                "scalar constant at an unknown type",
            ));
        };
        // A transparent wrapper *is* its one non-ZST field, and a pattern type *is* its base
        // type. Peel both on every recursive step so a `NonZero<T>` or custom `repr(transparent)`
        // wrapper inside an enum, struct, tuple or array decodes to its inner scalar instead of
        // an empty object (MIRES-006).
        if let Some(inner) = descriptor.js.transparent {
            return self.scalar_expr_at(bits, inner.ty, depth + 1);
        }
        if let TypeKind::Pattern(base) = descriptor.kind {
            return self.scalar_expr_at(bits, base, depth + 1);
        }
        match &descriptor.kind {
            TypeKind::Bool => Ok(jsast::boolean(bits != 0)),
            TypeKind::Char => Ok(jsast::num(bits as f64)),
            TypeKind::Integer { .. } => value::int_literal(table, ty, bits)
                .ok_or_else(|| decline(OpClass::Constant, "integer literal at a non-integer type")),
            TypeKind::Float { bits: 32 } => Ok(jsast::f32_from_bits(bits as u32)),
            TypeKind::Float { bits: 64 } => Ok(jsast::f64_from_bits(bits as u64)),
            TypeKind::Float { bits } => Err(decline(
                OpClass::Constant,
                format!("f{bits} constants are not supported"),
            )),
            // A pointer in a register with no provenance is an address (`constant.rs:400`).
            TypeKind::RawPointer { .. } | TypeKind::Reference { .. } | TypeKind::FnPtr { .. } => {
                Ok(jsast::num(bits as f64))
            }
            // A `Number` enum is its discriminant, re-signed through its repr.
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                niche,
                ..
            } => {
                if let Some(EnumRepr::Number {
                    bits: width,
                    signed,
                }) = descriptor.js.enum_repr
                {
                    let discr = value::resign(signed, width, bits);
                    let repr = if width > 32 {
                        IntRepr::BigInt
                    } else {
                        IntRepr::Number
                    };
                    return Ok(value::signed_literal(repr, discr));
                }
                // A direct tag: the variant whose tag these bits are, fieldless.
                if variants
                    .iter()
                    .all(|variant| variant.physical_tag.is_some())
                {
                    let Some(index) = variants.iter().position(|variant| {
                        variant.physical_tag.is_some_and(|tag| tag.bits == bits)
                    }) else {
                        return Err(decline(
                            OpClass::Constant,
                            format!("scalar constant `{bits}` names no variant of the enum"),
                        ));
                    };
                    if !variants[index]
                        .fields
                        .iter()
                        .all(|field| table.is_zst(field.ty))
                    {
                        return Err(decline(
                            OpClass::Constant,
                            "scalar constant of a tagged enum with a payload",
                        ));
                    }
                    let expr = value::enum_value(table, self.interns, ty, index as u32, Vec::new())
                        .ok_or_else(|| decline(OpClass::Constant, "scalar enum constant"))?;
                    return Ok(self.pad_const_enum(ty, expr));
                }
                // A niche or a single-inhabited-variant (`Variants::Single`) enum: the bit pattern
                // names a niche variant, the untagged variant, or the sole inhabited variant,
                // whose one non-zero-sized field holds the bits.
                let (index, carries_payload) = if let Some(niche) = niche {
                    let index = value::niche_variant(table, variants, niche, bits);
                    (index, index == niche.untagged_variant)
                } else {
                    let mut inhabited = variants.iter().enumerate().filter(|(_, variant)| {
                        !variant
                            .fields
                            .iter()
                            .any(|field| value::is_uninhabited(table, field.ty))
                    });
                    match (inhabited.next(), inhabited.next()) {
                        (Some((sole, _)), None) => (sole as u32, true),
                        _ => {
                            return Err(decline(
                                OpClass::Constant,
                                "scalar constant of an enum with neither a direct tag nor a niche",
                            ));
                        }
                    }
                };
                let Some(variant) = variants.get(index as usize) else {
                    return Err(decline(OpClass::Constant, "niche names a missing variant"));
                };
                let mut entries = Vec::new();
                let mut carried = false;
                for field in &variant.fields {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    if table.is_zst(field.ty) {
                        entries.push((key, jsast::undefined()));
                    } else if !carries_payload {
                        return Err(decline(
                            OpClass::Constant,
                            "scalar constant of a niche variant with a payload",
                        ));
                    } else if carried {
                        return Err(decline(
                            OpClass::Constant,
                            "scalar constant of a niche enum with two non-zero-sized fields",
                        ));
                    } else {
                        carried = true;
                        entries.push((key, self.scalar_expr_at(bits, field.ty, depth + 1)?));
                    }
                }
                let expr = value::enum_value(table, self.interns, ty, index, entries)
                    .ok_or_else(|| decline(OpClass::Constant, "scalar enum constant"))?;
                Ok(self.pad_const_enum(ty, expr))
            }
            // A struct or tuple small enough for const eval to keep in a register: exactly one
            // field is non-zero-sized and holds the bits; the rest are `undefined`
            // (`constant.rs::read_alloc` over a scratch allocation).
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => {
                let Some(variant) = variants.first() else {
                    return Ok(jsast::object(Vec::new()));
                };
                let mut entries = Vec::with_capacity(variant.fields.len());
                let mut carried = false;
                for (fi, field) in variant.fields.iter().enumerate() {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    if table.is_zst(field.ty) {
                        entries.push((key, jsast::undefined()));
                    } else if carried {
                        return Err(decline(
                            OpClass::Constant,
                            "scalar constant of a struct with two non-zero-sized fields",
                        ));
                    } else {
                        carried = true;
                        let mut expr = self.scalar_expr_at(bits, field.ty, depth + 1)?;
                        if self.is_smi_u32_field(ty, fi as u32) {
                            expr = JsCx::smi_i32_store(expr);
                        }
                        entries.push((key, expr));
                    }
                }
                Ok(jsast::object(entries))
            }
            TypeKind::Tuple(elements)
            | TypeKind::Closure {
                upvars: elements, ..
            } => {
                if elements.is_empty() {
                    return Ok(jsast::undefined());
                }
                let mut items = Vec::with_capacity(elements.len());
                let mut carried = false;
                for element in elements {
                    if table.is_zst(*element) {
                        items.push(jsast::undefined());
                    } else if carried {
                        return Err(decline(
                            OpClass::Constant,
                            "scalar constant of a tuple or closure with two non-zero-sized elements",
                        ));
                    } else {
                        carried = true;
                        items.push(self.scalar_expr_at(bits, *element, depth + 1)?);
                    }
                }
                Ok(jsast::array(items))
            }
            TypeKind::Array { element, length } => {
                let len = *length as usize;
                if len == 0 {
                    return Ok(jsast::array(Vec::new()));
                }
                if table.is_zst(*element) {
                    return Ok(jsast::array(vec![jsast::undefined(); len]));
                }
                if len == 1 {
                    return Ok(jsast::array(vec![self.scalar_expr_at(
                        bits,
                        *element,
                        depth + 1,
                    )?]));
                }
                Err(decline(
                    OpClass::Constant,
                    "scalar constant of a multi-element array",
                ))
            }
            other => Err(decline(
                OpClass::Constant,
                format!("scalar constant at a `{other:?}` type is not decodable at link time"),
            )),
        }
    }

    /// `Aggregate(fields)` at `ty`: a struct object, a tuple/array/closure array.
    fn aggregate_expr(&mut self, fields: &[ConstTree], ty: TypeId, depth: u32) -> Res<Expr> {
        let table = self.table;
        let Some(descriptor) = table.get(ty) else {
            return Err(decline(
                OpClass::Constant,
                "aggregate constant at an unknown type",
            ));
        };
        if self.heap().native_string_enabled
            && descriptor.meta.candidate
                == rcgjs_object::jir::types::RepresentationCandidate::String
        {
            return Ok(jsast::object_of(vec![
                ("s", jsast::string("")),
                ("cap", jsast::num(0)),
            ]));
        }
        if self.heap().native_vec_enabled
            && crate::analysis::heap::is_direct_global_vec_ty(table, ty)
        {
            if let Some(empty) = value::empty_native_vec_expr(table, self.interns, ty) {
                return Ok(empty);
            }
        }
        match &descriptor.kind {
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => {
                let Some(variant) = variants.first() else {
                    return Ok(jsast::object(Vec::new()));
                };
                let mut entries = Vec::with_capacity(fields.len());
                for (fi, (field, tree)) in variant.fields.iter().zip(fields).enumerate() {
                    // A zero-sized struct's fields have no keys in the table; the value is `{}`
                    // (spec: `constant.rs:255-269` prints the keys, with `undefined` values).
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    let mut val = self.const_expr_at(tree, field.ty, depth + 1)?;
                    if self.is_smi_u32_field(ty, fi as u32) {
                        val = JsCx::smi_i32_store(val);
                    }
                    entries.push((key, val));
                }
                Ok(jsast::object(entries))
            }
            TypeKind::Adt {
                form: NominalForm::Union,
                variants,
                ..
            } => {
                if fields.is_empty() {
                    return Ok(jsast::object(Vec::new()));
                }
                let Some(variant) = variants.first() else {
                    return Ok(jsast::object(Vec::new()));
                };
                if fields.len() != variant.fields.len() {
                    return Err(decline(
                        OpClass::Constant,
                        "a union constant that is not transparent",
                    ));
                }
                let mut entries = Vec::new();
                for (field, tree) in variant.fields.iter().zip(fields) {
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    if matches!(tree, ConstTree::Unit) && !table.is_zst(field.ty) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    let val = self.const_expr_at(tree, field.ty, depth + 1)?;
                    entries.push((key, val));
                }
                Ok(jsast::object(entries))
            }
            TypeKind::Tuple(elements) => {
                if elements.is_empty() {
                    return Ok(jsast::undefined());
                }
                let items = elements
                    .iter()
                    .zip(fields)
                    .map(|(element, tree)| self.const_expr_at(tree, *element, depth + 1))
                    .collect::<Res<Vec<_>>>()?;
                Ok(jsast::array(items))
            }
            TypeKind::Array { element, .. } => {
                let items = fields
                    .iter()
                    .map(|tree| self.const_expr_at(tree, *element, depth + 1))
                    .collect::<Res<Vec<_>>>()?;
                Ok(jsast::array(items))
            }
            TypeKind::Closure { upvars, .. } => {
                let items = upvars
                    .iter()
                    .zip(fields)
                    .map(|(upvar, tree)| self.const_expr_at(tree, *upvar, depth + 1))
                    .collect::<Res<Vec<_>>>()?;
                Ok(jsast::array(items))
            }
            other => Err(decline(
                OpClass::Constant,
                format!("aggregate constant at a `{other:?}` type"),
            )),
        }
    }

    /// A pointer into anonymous memory (`constant.rs::pointer_expr`, `GlobalAlloc::Memory`).
    fn reference_expr(
        &mut self,
        inner: &ConstTree,
        ty: TypeId,
        pointee: TypeId,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        match inner {
            ConstTree::Str(id) if value::is_str(table, pointee) => {
                let text = self.interns.str(*id).unwrap_or("");
                if value::is_mutable_ptr(table, ty) {
                    let bytes = text
                        .as_bytes()
                        .iter()
                        .map(|&b| jsast::num(b as f64))
                        .collect();
                    Ok(ptr::fat_slice(
                        jsast::array(bytes),
                        jsast::num(0),
                        jsast::num(text.len() as f64),
                    ))
                } else if self.fat_str {
                    Ok(self.fat_str_literal(text))
                } else if value::is_mut_str_ptr(table, ty) {
                    let bytes = text
                        .as_bytes()
                        .iter()
                        .map(|&b| jsast::num(b as f64))
                        .collect();
                    Ok(ptr::fat_slice(
                        jsast::array(bytes),
                        jsast::num(0),
                        jsast::num(text.len() as f64),
                    ))
                } else {
                    Ok(self.string_literal(text))
                }
            }
            ConstTree::Slice(elements)
                if matches!(value::kind(table, pointee), Some(TypeKind::Slice(_))) =>
            {
                self.slice_expr(elements, ty, pointee, depth)
            }
            _ if table.unsized_tail(pointee).is_some() => {
                let value = self.const_expr_at(inner, pointee, depth + 1)?;
                let meta = self.const_unsized_tail_len(inner).ok_or_else(|| {
                    decline(
                        OpClass::Constant,
                        "an unsized-tail struct constant whose tail length could not be determined",
                    )
                })?;
                let data = self.boxed_if_raw(ty, pointee, value);
                Ok(ptr::fat_dyn(data, jsast::num(meta as f64)))
            }
            _ if table.is_zst(pointee)
                && !matches!(
                    value::kind(table, table.peeled(pointee)),
                    Some(TypeKind::Array { element, .. }) if !table.is_zst(*element)
                ) =>
            {
                let align = value::align_of(table, pointee).unwrap_or(1).max(1);
                Ok(jsast::num(align as f64))
            }
            _ => {
                let value = self.const_expr_at(inner, pointee, depth + 1)?;
                if table.is_indirect(pointee) {
                    let value = if let (
                        ConstTree::Aggregate(elements),
                        Some(TypeKind::Array { element, .. }),
                    ) = (inner, value::kind(table, table.peeled(pointee)))
                    {
                        let is_immut = matches!(
                            value::kind(table, table.peeled(ty)),
                            Some(
                                TypeKind::Reference { mutable: false, .. }
                                    | TypeKind::RawPointer { mutable: false, .. }
                            )
                        );
                        if is_immut && !elements.is_empty() && !table.is_indirect(*element) {
                            self.maybe_hoist_memory_slot(elements, *element, value)
                        } else {
                            self.maybe_hoist_const_ref(inner, ty, pointee, value)
                        }
                    } else {
                        self.maybe_hoist_const_ref(inner, ty, pointee, value)
                    };
                    Ok(self.boxed_if_raw(ty, pointee, value))
                } else {
                    // A reference to a primitive is a slot into a single-element array. Hoisting
                    // pure immutable constants shares backing arrays across `const VALUE: &T` and
                    // `const SLICE: &[T] = slice::from_ref(VALUE)` (`ptr::eq`).
                    let is_immut = matches!(
                        value::kind(table, table.peeled(ty)),
                        Some(
                            TypeKind::Reference { mutable: false, .. }
                                | TypeKind::RawPointer { mutable: false, .. }
                        )
                    );
                    let array = jsast::array(vec![value]);
                    let buf = if is_immut {
                        self.maybe_hoist_memory_slot(std::slice::from_ref(inner), pointee, array)
                    } else {
                        array
                    };
                    Ok(ptr::slot(buf, jsast::num(0)))
                }
            }
        }
    }

    /// Hoists a pure immutable promoted constant object or array/tuple (e.g.
    /// `&RawWakerVTable::new(...)`, `const X: &'static Big = &(...)`) to a shared module-level
    /// `const $cr$h<hash>` binding so repeated calls and cross-function uses observe identical JS
    /// object identity (`ptr::eq`, `Waker::will_wake`) without per-call allocation.
    fn maybe_hoist_const_ref(
        &mut self,
        inner: &ConstTree,
        ty: TypeId,
        pointee: TypeId,
        value: Expr,
    ) -> Expr {
        if self.items.is_empty() {
            return value;
        }
        let is_immut_ptr = matches!(
            value::kind(self.table, self.table.peeled(ty)),
            Some(
                TypeKind::Reference { mutable: false, .. }
                    | TypeKind::RawPointer { mutable: false, .. }
            )
        );
        let is_nonempty_container = matches!(
            &value,
            Expr::Object(entries) if !entries.is_empty()
        ) || matches!(
            &value,
            Expr::Array(elems) if !elems.is_empty()
        );
        if !is_immut_ptr
            || !is_nonempty_container
            || !const_tree_pure_for_hoist(inner)
            || !expr_hoistable_const_ref(&value, true)
        {
            return value;
        }
        let key = format!(
            "{:032x}:{}",
            self.table.peeled(pointee).0,
            jsast::expr_to_string(&value)
        );
        let name = hoisted_name("$cr", &key);
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(name.clone()))
            .or_insert(value);
        jsast::id(name)
    }

    /// Walks the last field of a constant unsized-tail struct aggregate to recover its tail length
    /// metadata (element count for slice tails, UTF-8 byte length for `str` tails).
    fn const_unsized_tail_len(&self, tree: &ConstTree) -> Option<u64> {
        let mut cur = tree;
        for _ in 0..16 {
            match cur {
                ConstTree::Slice(elements) => return Some(elements.len() as u64),
                ConstTree::Str(id) => {
                    return Some(self.interns.str(*id).map_or(0, str::len) as u64);
                }
                ConstTree::Aggregate(fields) => cur = fields.last()?,
                _ => return None,
            }
        }
        None
    }

    /// `__rt.box(value)` for a raw pointer to a slot pointee, the value itself otherwise
    /// (`constant.rs::boxed_if_raw`).
    fn boxed_if_raw(&self, ty: TypeId, pointee: TypeId, value: Expr) -> Expr {
        if value::is_raw(self.table, ty) && value::is_slot_pointee(self.table, pointee) {
            return jsast::rt_call("box", vec![value]);
        }
        value
    }

    /// A fat trait-object pointer (`&dyn Trait` / `*const dyn Trait`) decoded from constant memory
    /// (`constant.rs::read_dyn_pointer`).
    ///
    /// The data half is always lowered in its reference form (even when the outer pointer type is
    /// raw), matching `unsize.rs::fatten`: vtable entries receive `&self`, and a virtual call has
    /// no concrete pointee type left to adapt a raw slot.
    fn dyn_const_expr(
        &mut self,
        data: &ConstTree,
        concrete: TypeId,
        vtable: rcgjs_object::jir::StrId,
        depth: u32,
    ) -> Res<Expr> {
        let meta_name = self.interns.str(vtable).unwrap_or("").to_owned();
        if meta_name.is_empty() {
            return Err(decline(
                OpClass::Constant,
                "a `dyn` constant has an empty vtable name",
            ));
        }
        // A bare vtable pointer constant (`GlobalAlloc::VTable`, e.g. `DynMetadata<dyn Trait>`
        // from `const { ptr::metadata(...) }`, `TypeId::trait_info_of`, or `ThinBox`'s static
        // ZST header) encodes `data = ConstTree::Unit` and lowers directly to the vtable binding.
        if matches!(data, ConstTree::Unit) {
            return Ok(jsast::id(meta_name));
        }
        let ptr_expr = match data {
            ConstTree::Reference(inner) => {
                let value = self.const_expr_at(inner, concrete, depth + 1)?;
                if self.table.is_indirect(concrete) {
                    value
                } else {
                    ptr::slot(jsast::array(vec![value]), jsast::num(0))
                }
            }
            ConstTree::Global {
                target: GlobalReference::Static { link_name, .. },
                offset,
            } => {
                if *offset != 0 {
                    return Err(decline(
                        OpClass::Constant,
                        "a pointer into the middle of a `static` is not supported by \
                         rustc_codegen_js",
                    ));
                }
                let binding = jsast::id(self.interns.str(*link_name).unwrap_or("").to_owned());
                if self.table.is_indirect(concrete) {
                    binding
                } else {
                    ptr::slot(binding, jsast::num(0))
                }
            }
            ConstTree::StaticField {
                target: GlobalReference::Static { link_name, .. },
                path,
            } => self.static_field_ptr_expr(*link_name, path, concrete, false)?,
            ConstTree::Address(address) => jsast::num(*address as f64),
            _ => {
                return Err(decline(
                    OpClass::Constant,
                    "unsupported data pointer inside a `dyn` constant",
                ));
            }
        };
        Ok(ptr::fat_dyn(ptr_expr, jsast::id(meta_name)))
    }

    /// A thin pointer into a multi-element anonymous immutable constant array
    /// (`GlobalAlloc::Memory`), preserving the full backing element array and element `offset`
    /// (e.g. `hashbrown`'s `EMPTY_CTRL` `[255; Group::WIDTH]` or interior `&ARRAY[i]` pointers).
    fn memory_slot_expr(
        &mut self,
        elements: &[ConstTree],
        offset: u32,
        ty: TypeId,
        pointee: TypeId,
        depth: u32,
    ) -> Res<Expr> {
        let items = elements
            .iter()
            .map(|tree| self.const_expr_at(tree, pointee, depth + 1))
            .collect::<Res<Vec<_>>>()?;
        if self.table.is_indirect(pointee) && !value::is_raw(self.table, ty) {
            let Some(item) = items.into_iter().nth(offset as usize) else {
                return Err(decline(
                    OpClass::Constant,
                    "a constant memory reference offset is out of bounds",
                ));
            };
            return Ok(item);
        }
        let array = jsast::array(items);
        let buf = self.maybe_hoist_memory_slot(elements, pointee, array);
        Ok(ptr::slot(buf, jsast::num(f64::from(offset))))
    }

    /// Hoists a pure immutable backing array of a constant memory slot or slice (e.g.
    /// `hashbrown`'s `EMPTY_CTRL` `[255, 255, 255, 255]` or `slice::from_ref(VALUE)`) to a shared
    /// module-level `const $ms$h<hash>` binding so repeated uses preserve pointer identity
    /// (`ptr::eq`) and avoid per-call allocation. Keyed by element size plus expression text so
    /// distinct-width primitive arrays never alias each other's backing buffer.
    fn maybe_hoist_memory_slot(
        &mut self,
        elements: &[ConstTree],
        elem_ty: TypeId,
        value: Expr,
    ) -> Expr {
        if self.items.is_empty()
            || !elements.iter().all(const_tree_pure_for_hoist)
            || !expr_hoistable_const_ref(&value, true)
        {
            return value;
        }
        let peeled_elem = self.table.peeled(elem_ty);
        // Under `fat_str`, share the backing `$fs$h...$b` buffer between `&'static str` literals
        // and CTFE-folded `*const u8` / `&[u8]` / `&[u8; N]` byte constants with identical UTF-8
        // bytes (e.g. `const STR: &str = "hello"; STR as *const str as *const u8`).
        if self.fat_str
            && !elements.is_empty()
            && matches!(
                value::kind(self.table, peeled_elem),
                Some(TypeKind::Integer {
                    signed: false,
                    bits: 8,
                })
            )
        {
            let mut bytes = Vec::with_capacity(elements.len());
            let mut all_bytes = true;
            for el in elements {
                if let ConstTree::Scalar { bits, .. } = el {
                    if *bits <= u8::MAX as u128 {
                        bytes.push(*bits as u8);
                        continue;
                    }
                }
                all_bytes = false;
                break;
            }
            if all_bytes {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    let fat = self.fat_str_literal(text);
                    return jsast::member(fat, "$b");
                }
            }
        }
        let elem_size = self
            .table
            .get(peeled_elem)
            .and_then(|d| d.layout.size)
            .unwrap_or(0);
        let key = format!("{elem_size}:{}", jsast::expr_to_string(&value));
        let name = hoisted_name("$ms", &key);
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(name.clone()))
            .or_insert(value);
        jsast::id(name)
    }

    /// `{ buf: [..], off: 0, len }` over the decoded elements (`constant.rs::slice_expr`).
    fn slice_expr(
        &mut self,
        elements: &[ConstTree],
        ty: TypeId,
        pointee: TypeId,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        let Some(TypeKind::Slice(element)) = value::kind(table, pointee) else {
            return Err(decline(
                OpClass::Constant,
                "a slice constant whose pointee is not a slice",
            ));
        };
        let element = *element;
        let items = elements
            .iter()
            .map(|tree| self.const_expr_at(tree, element, depth + 1))
            .collect::<Res<Vec<_>>>()?;
        let length = items.len();
        let is_immut = matches!(
            value::kind(table, table.peeled(ty)),
            Some(
                TypeKind::Reference { mutable: false, .. }
                    | TypeKind::RawPointer { mutable: false, .. }
            )
        );
        let array = jsast::array(items);
        let buf = if is_immut && !elements.is_empty() && !table.is_indirect(element) {
            self.maybe_hoist_memory_slot(elements, element, array)
        } else {
            array
        };
        Ok(ptr::fat_slice(
            buf,
            jsast::num(0),
            jsast::num(length as f64),
        ))
    }

    /// A provenance-free wide slice pointer (`*const [T]`, `&[T]`, `Box<[T]>`, etc.):
    ///
    /// - Zero-sized elements (`[Z]`) keep the bare address as `buf`, matching `build_fat`.
    /// - Non-ZST dangling addresses (`0 < address < 4096`) normalize through
    ///   `__rt.slice_from_parts(address, length)` so they share the frozen `_dangling(align)`
    ///   buffer with runtime `Vec::new()` and `slice::from_raw_parts`.
    /// - Other non-ZST bare addresses (`0`, `>= 4096`) keep `{ buf: address, off: 0, len }`.
    fn slice_address_expr(&self, address: u64, length: u64, pointee: TypeId) -> Res<Expr> {
        let Some(TypeKind::Slice(element)) = value::kind(self.table, pointee) else {
            return Err(decline(
                OpClass::Constant,
                "a provenance-free slice constant whose pointee is not a slice",
            ));
        };
        if !self.table.is_zst(*element) && address > 0 && address < 4096 {
            return Ok(jsast::rt_call(
                "slice_from_parts",
                vec![jsast::num(address as f64), jsast::num(length as f64)],
            ));
        }
        Ok(ptr::fat_slice(
            jsast::num(address as f64),
            jsast::num(0),
            jsast::num(length as f64),
        ))
    }

    /// A pointer to a global (`constant.rs::pointer_expr`, `Function`/`Static`).
    fn global_expr(&self, target: &GlobalReference, offset: u64, ty: TypeId) -> Res<Expr> {
        match target {
            GlobalReference::Function { item, link_name } => {
                let fn_ident = jsast::id(self.interns.str(*link_name).unwrap_or("").to_owned());
                // A non-capturing closure coerced to a `fn` pointer inside CTFE (`const`/`static`,
                // e.g. `RawWakerVTable::new(|p| ..., ...)`) resolves to its `FnOnce::call_once`
                // shim whose first MIR parameter is the zero-sized closure environment. Mirror
                // `rvalue.rs::ClosureFnPointer` by prepending `undefined` for the environment slot.
                if let Some(TypeKind::FnPtr { sig }) =
                    value::kind(self.table, self.table.peeled(ty))
                {
                    if let (Some(sig_desc), Some(entry)) =
                        (self.interns.sig(*sig), self.items.get(item))
                    {
                        let arity = sig_desc.inputs.len();
                        let expected_params = arity + 1 + usize::from(entry.caller_location);
                        if entry.is_zst_closure_receiver
                            && entry.abi_known
                            && entry.params == expected_params
                        {
                            let params: Vec<String> =
                                (0..arity).map(|index| format!("$a{index}")).collect();
                            let mut arguments = vec![jsast::undefined()];
                            arguments.extend(params.iter().cloned().map(jsast::id));
                            return Ok(jsast::arrow(params, jsast::call(fn_ident, arguments)));
                        }
                    }
                }
                Ok(fn_ident)
            }
            // A reference to a `static` is the module level binding it was emitted as. For an
            // indirect type the binding's own value *is* the reference; a primitive has no
            // identity to point at, so such a `static` is emitted **boxed** (`let S = [value]`,
            // `function.rs::lower_static`) and the reference is the slot naming its one element.
            GlobalReference::Static { link_name, .. } => {
                if offset != 0 {
                    return Err(decline(
                        OpClass::Constant,
                        "a pointer into the middle of a `static` is not supported by \
                         rustc_codegen_js",
                    ));
                }
                let binding = jsast::id(self.interns.str(*link_name).unwrap_or("").to_owned());
                let Some(pointee) = value::pointee_of(self.table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a reference to a `static` at a type that is not a pointer",
                    ));
                };
                if !self.table.is_indirect(pointee) {
                    return Ok(ptr::slot(binding, jsast::num(0)));
                }
                // `boxed_if_raw`: a raw pointer to a slot pointee is a heap block handle.
                if value::is_raw(self.table, ty) && value::is_slot_pointee(self.table, pointee) {
                    return Ok(jsast::rt_call("box", vec![binding]));
                }
                Ok(binding)
            }
            // `GlobalAlloc::TypeId { ty }` carries CTFE-only provenance alongside the
            // pointer-sized chunk of `tcx.type_id_hash(ty)` stored in `offset`. Strip
            // provenance at runtime and emit the exact integer chunk.
            GlobalReference::Type(_) => Ok(jsast::num(offset as f64)),
        }
    }

    /// A pointer into a sub-field or element of a `static` (`constant.rs::static_pointer_expr`).
    fn static_field_expr(
        &self,
        target: &GlobalReference,
        path: &[StaticStep],
        ty: TypeId,
    ) -> Res<Expr> {
        let GlobalReference::Static { link_name, .. } = target else {
            return Err(decline(
                OpClass::Constant,
                "a `static` field pointer constant does not name a `static`",
            ));
        };
        let Some(pointee) = value::pointee_of(self.table, ty) else {
            return Err(decline(
                OpClass::Constant,
                "a `static` field pointer constant at a type that is not a pointer",
            ));
        };
        let is_raw = value::is_raw(self.table, ty);
        self.static_field_ptr_expr(*link_name, path, pointee, is_raw)
    }

    fn static_slice_expr(
        &self,
        target: &GlobalReference,
        path: &[StaticStep],
        start: u32,
        length: u64,
    ) -> Res<Expr> {
        let GlobalReference::Static { link_name, .. } = target else {
            return Err(decline(
                OpClass::Constant,
                "a `static` slice pointer constant does not name a `static`",
            ));
        };
        let mut buf = jsast::id(self.interns.str(*link_name).unwrap_or("").to_owned());
        for step in path {
            buf = self.apply_static_step(buf, *step)?;
        }
        Ok(ptr::fat_slice(
            buf,
            jsast::num(f64::from(start)),
            jsast::num(length as f64),
        ))
    }

    fn static_field_ptr_expr(
        &self,
        link_name: rcgjs_object::jir::StrId,
        path: &[StaticStep],
        pointee: TypeId,
        is_raw: bool,
    ) -> Res<Expr> {
        let Some((last, prefix)) = path.split_last() else {
            return Err(decline(
                OpClass::Constant,
                "a `static` field pointer constant has an empty projection path",
            ));
        };
        let mut parent = jsast::id(self.interns.str(link_name).unwrap_or("").to_owned());
        for step in prefix {
            parent = self.apply_static_step(parent, *step)?;
        }
        if !self.table.is_indirect(pointee)
            || (is_raw && value::is_slot_pointee(self.table, pointee))
        {
            let key = self.static_step_key(*last)?;
            if self.table.is_indirect(pointee) && matches!(*last, StaticStep::Field(_)) {
                return Ok(ptr::owned_field_slot(parent, key));
            }
            return Ok(ptr::slot(parent, key));
        }
        self.apply_static_step(parent, *last)
    }

    fn apply_static_step(&self, base: Expr, step: StaticStep) -> Res<Expr> {
        match step {
            StaticStep::Field(name) => {
                let name = self.interns.str(name).ok_or_else(|| {
                    decline(
                        OpClass::Constant,
                        "a `static` field pointer names an uninterned field",
                    )
                })?;
                Ok(jsast::member(base, name.to_owned()))
            }
            StaticStep::Index(index) => Ok(jsast::index(base, jsast::num(f64::from(index)))),
        }
    }

    fn static_step_key(&self, step: StaticStep) -> Res<Expr> {
        match step {
            StaticStep::Field(name) => {
                let name = self.interns.str(name).ok_or_else(|| {
                    decline(
                        OpClass::Constant,
                        "a `static` field pointer names an uninterned field",
                    )
                })?;
                Ok(jsast::string(name))
            }
            StaticStep::Index(index) => Ok(jsast::num(f64::from(index))),
        }
    }

    /// The caller `Location` of `fact`, as v1 `intrinsics.rs::caller_location_value` spells it:
    /// the `panic_location` lang item's struct with its first three fields `file`, `line`,
    /// `col + 1`, hoisted under `loc$h..` when this item's baseline references that constant.
    pub fn caller_location_value(&mut self, fact: &SourceFact) -> Res<Expr> {
        let file = self.interns.str(fact.file).unwrap_or("").to_owned();
        let line = fact.line;
        let column = fact.col + 1;
        let hoisted = hoisted_name("loc", &format!("loc\u{1}{file}\u{1}{line}\u{1}{column}"));
        // `Location::file` is a Rust `str`: under `js-str=bytes`, a `NonNull<str>` `loc$h..` is
        // rewritten to `__rt.bstr_bytes(...)` in `lane.rs`, whereas a plain `&str` `loc$h..`
        // (`mini_core`) holds UTF-16 text and only matches when ASCII.
        let bytes = self.bstr_enabled();
        let (file_key, file_is_mut_str, line_key, col_key) = self.location_field_keys()?;
        if (!self.fat_str || file_is_mut_str)
            && (!bytes || file_is_mut_str || file.is_ascii())
            && self.summary.deps.iter().any(|dep| dep == &hoisted)
        {
            return Ok(jsast::id(hoisted));
        }
        let file = if bytes {
            crate::lower::bstr::byte_string(&file)
        } else {
            file
        };
        let file_expr = if self.fat_str {
            self.fat_str_literal(&file)
        } else if file_is_mut_str {
            self.str_to_bytes(jsast::string(file))
        } else {
            jsast::string(file)
        };
        Ok(jsast::object(vec![
            (file_key, file_expr),
            (line_key, jsast::num(line as f64)),
            (col_key, jsast::num(column as f64)),
        ]))
    }

    /// The field keys of the `panic_location` lang item's struct (plus whether the `file` field
    /// uses the mutable `FatSlice` representation, i.e. real `core`'s `NonNull<str>`): prefer the
    /// exact result type of any `caller_location` intrinsic in this body, then
    /// `core::panic::Location`'s qualified path or authentic `core` crate provenance, then an
    /// unambiguous `Location` struct.
    fn location_field_keys(&self) -> Res<(String, bool, String, String)> {
        let mut exact_tys = BTreeSet::new();
        let mut global_loc_defs = BTreeSet::new();
        let mut std_core_crates = BTreeSet::new();
        let mut named_core_crates = BTreeSet::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    rcgjs_object::jir::repr::OpKind::Intrinsic { name, .. }
                        if self.interns.str(*name) == Some("caller_location") =>
                    {
                        if let Some(res_val) = op.result {
                            if let Some(info) = self.func.values.get(res_val) {
                                let loc_ty =
                                    value::pointee_of(self.table, info.ty).unwrap_or(info.ty);
                                exact_tys.insert(self.table.peeled(loc_ty));
                            }
                        }
                    }
                    rcgjs_object::jir::repr::OpKind::Call {
                        callee: Callee::Direct { item, .. },
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    } if std_op.is_str()
                        || matches!(
                            std_op,
                            rcgjs_object::jir::semantic::StandardOperation::SliceSwap
                        ) =>
                    {
                        std_core_crates.insert(item.definition.crate_id);
                    }
                    _ => {}
                }
            }
        }
        for (item_id, entry) in self.items {
            if let Some(def) = entry.caller_location_def {
                global_loc_defs.insert(def);
            }
            if entry.is_core {
                named_core_crates.insert(item_id.definition.crate_id);
            }
            if entry.standard.is_some_and(|std_op| {
                std_op.is_str()
                    || matches!(
                        std_op,
                        rcgjs_object::jir::semantic::StandardOperation::SliceSwap
                    )
            }) {
                std_core_crates.insert(item_id.definition.crate_id);
            }
        }
        let core_crate_ids = if !std_core_crates.is_empty() {
            std_core_crates
        } else {
            named_core_crates
        };
        match resolve_location_field_keys(
            self.table,
            self.interns,
            &exact_tys,
            &global_loc_defs,
            &core_crate_ids,
            Some(self.func.item.definition.crate_id),
            true,
        )? {
            LocationKeysOutcome::Found(keys) => Ok(keys),
            LocationKeysOutcome::Missing => Err(decline(
                OpClass::Constant,
                "a caller location is needed, but the type table describes no `Location` struct",
            )),
            LocationKeysOutcome::Ambiguous => Err(decline(
                OpClass::Constant,
                "the caller `Location` type is ambiguous in the type table",
            )),
        }
    }
}

pub(crate) enum LocationKeysOutcome {
    Found((String, bool, String, String)),
    Missing,
    Ambiguous,
}

struct LocationCandidate<'a> {
    ty_id: TypeId,
    def: DefinitionId,
    desc_name: Option<&'a str>,
    variant_name: &'a str,
    keys: (String, bool, String, String),
}

pub(crate) fn resolve_location_field_keys(
    types: &TypeTable,
    interns: &Interns,
    exact_tys: &BTreeSet<TypeId>,
    global_loc_defs: &BTreeSet<DefinitionId>,
    core_crate_ids: &BTreeSet<u64>,
    exclude_same_crate: Option<u64>,
    decline_on_transparent: bool,
) -> Res<LocationKeysOutcome> {
    let key_name = |key: FieldKey| -> Res<Option<String>> {
        match key {
            FieldKey::Name(id) => Ok(interns.str(id).map(str::to_owned)),
            FieldKey::Index(index) => Ok(Some(format!("_{index}"))),
            FieldKey::Transparent => {
                if decline_on_transparent {
                    Err(decline(
                        OpClass::Constant,
                        "a named field of a zero-sized aggregate has no key in the type table",
                    ))
                } else {
                    Ok(None)
                }
            }
        }
    };
    let is_int = |ty: TypeId| {
        types.int_info(ty).is_some()
            || matches!(
                types.get(types.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Integer { .. })
            )
    };

    let mut candidates: Vec<LocationCandidate<'_>> = Vec::new();
    for descriptor in types.descriptors() {
        let TypeKind::Adt {
            def,
            form: NominalForm::Struct,
            variants,
            ..
        } = &descriptor.kind
        else {
            continue;
        };
        let Some(variant) = variants.first() else {
            continue;
        };
        if variant.fields.len() < 3 {
            continue;
        }
        let file_points_at_str = value::pointee_of(types, variant.fields[0].ty)
            .is_some_and(|pointee| value::is_str(types, pointee));
        let ints = is_int(variant.fields[1].ty) && is_int(variant.fields[2].ty);
        if !file_points_at_str || !ints {
            continue;
        }
        let file_is_mut_str = value::is_mut_str_ptr(types, variant.fields[0].ty);
        if let (Some(k0), Some(k1), Some(k2)) = (
            key_name(variant.fields[0].key)?,
            key_name(variant.fields[1].key)?,
            key_name(variant.fields[2].key)?,
        ) {
            candidates.push(LocationCandidate {
                ty_id: descriptor.id,
                def: *def,
                desc_name: descriptor.name.and_then(|id| interns.str(id)),
                variant_name: interns.str(variant.name).unwrap_or(""),
                keys: (k0, file_is_mut_str, k1, k2),
            });
        }
    }

    if candidates.is_empty() {
        return Ok(LocationKeysOutcome::Missing);
    }

    let unanimous = |mut iter: Box<dyn Iterator<Item = &LocationCandidate<'_>> + '_>| -> Option<(String, bool, String, String)> {
        let first = iter.next()?;
        if iter.all(|other| other.keys == first.keys) {
            Some(first.keys.clone())
        } else {
            None
        }
    };

    if !exact_tys.is_empty() {
        if let Some(keys) = unanimous(Box::new(
            candidates
                .iter()
                .filter(|cand| exact_tys.contains(&types.peeled(cand.ty_id))),
        )) {
            return Ok(LocationKeysOutcome::Found(keys));
        }
    }

    if !global_loc_defs.is_empty() {
        if let Some(keys) = unanimous(Box::new(
            candidates
                .iter()
                .filter(|cand| global_loc_defs.contains(&cand.def)),
        )) {
            return Ok(LocationKeysOutcome::Found(keys));
        }
    }

    let is_core_location_path = |name: &str| {
        matches!(
            name,
            "core::panic::location::Location" | "core::panic::Location"
        ) || name.starts_with("core::panic::location::Location<")
            || name.starts_with("core::panic::Location<")
    };
    if let Some(keys) = unanimous(Box::new(
        candidates
            .iter()
            .filter(|cand| cand.desc_name.is_some_and(is_core_location_path)),
    )) {
        return Ok(LocationKeysOutcome::Found(keys));
    }

    if !core_crate_ids.is_empty() {
        if let Some(keys) = unanimous(Box::new(candidates.iter().filter(|cand| {
            cand.variant_name == "Location" && core_crate_ids.contains(&cand.def.crate_id)
        }))) {
            return Ok(LocationKeysOutcome::Found(keys));
        }
    }

    let named: Vec<&LocationCandidate<'_>> = candidates
        .iter()
        .filter(|cand| cand.variant_name == "Location")
        .collect();
    if let Some(keys) = unanimous(Box::new(named.iter().copied())) {
        return Ok(LocationKeysOutcome::Found(keys));
    }

    if let Some(own_crate) = exclude_same_crate {
        if named.len() > 1 && named.iter().any(|cand| cand.def.crate_id == own_crate) {
            if let Some(keys) = unanimous(Box::new(
                named
                    .iter()
                    .copied()
                    .filter(|cand| cand.def.crate_id != own_crate),
            )) {
                return Ok(LocationKeysOutcome::Found(keys));
            }
        }
    }

    if let Some(keys) = unanimous(Box::new(candidates.iter())) {
        return Ok(LocationKeysOutcome::Found(keys));
    }

    Ok(LocationKeysOutcome::Ambiguous)
}

/// Returns `true` when `tree` depends only on literals and hoisted `function` declarations
/// (never `let` statics), so it is safe to evaluate in a module-level `const`.
fn const_tree_pure_for_hoist(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => true,
        ConstTree::Global { target, .. } => matches!(
            target,
            GlobalReference::Function { .. } | GlobalReference::Type(_)
        ),
        ConstTree::StaticField { .. } | ConstTree::StaticSlice { .. } => false,
        ConstTree::Aggregate(fields) | ConstTree::Slice(fields) => {
            fields.iter().all(const_tree_pure_for_hoist)
        }
        ConstTree::Variant { fields, .. } => fields.iter().all(const_tree_pure_for_hoist),
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            const_tree_pure_for_hoist(inner)
        }
    }
}

/// Returns `true` when a lowered JS constant expression is pure, target-safe (no `BigInt` on
/// ES2018 targets), and free of runtime-helper calls so hoisting it to a top-level `const` is
/// always safe.
fn expr_hoistable_const_ref(expr: &Expr, allow_bigint: bool) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::BigInt(_) => allow_bigint,
        Expr::Unary(_, inner) => expr_hoistable_const_ref(inner, allow_bigint),
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| expr_hoistable_const_ref(v, allow_bigint)),
        Expr::Array(elems) => elems
            .iter()
            .all(|e| expr_hoistable_const_ref(e, allow_bigint)),
        Expr::Arrow(_, jsast::ArrowBody::Expr(body)) => {
            expr_hoistable_const_ref(body, allow_bigint)
        }
        Expr::Call(callee, args) => {
            matches!(callee.as_ref(), Expr::Ident(name) if name != "BigInt")
                && args
                    .iter()
                    .all(|a| expr_hoistable_const_ref(a, allow_bigint))
        }
        _ => false,
    }
}

/// The tag key, re-exported for the constant tests.
#[allow(dead_code, reason = "re-exported for constant lowering tests")]
pub const TAG_KEY: &str = TAG;
