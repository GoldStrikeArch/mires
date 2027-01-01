//! Constants: lowering a [`ConstTree`] to a JavaScript expression at a type, shared hoisted
//! constant names, caller `Location` values, and `static` initializers.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, PtrProp};
use mires_object::jir::origin::SourceFact;
use mires_object::jir::semantic::{
    CallSemantic, ConstTree, DefinitionId, GlobalReference, StaticPath, StaticRef, StaticStep,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable,
};
use mires_object::jir::Interns;
use mires_runtime::rt_helper::ShimHelper;

use super::value::{self, TAG};
use super::{decline, shim_call, JsCx, Res};

/// The byte length from which a `&str` constant is hoisted into a shared `const`
/// (`constant.rs:44`).
pub const HOIST_STRING_BYTES: usize = 32;

/// Canonical prefix of hoisted immutable `u8` backing arrays emitted by
/// [`JsCx::maybe_hoist_memory_slot`], distinguishing proven Rust `[u8]` buffers from other
/// scalar backing arrays (`$ms$h*`) for link-time byte-slice pooling and `Uint8Array` compaction.
pub(crate) const U8_MEMORY_SLOT_PREFIX: &str = "$msb$h";

/// FNV-1a hash over the key of a synthetic item (matching `backend/src/naming.rs::hash64`).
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

/// Canonical name of a hoisted constant: `<prefix>$h<16 hex digits of hash64(key)>`.
pub fn hoisted_name(prefix: &str, key: &str) -> String {
    format!("{prefix}$h{:016x}", hash64(key))
}

fn w2_static_call_expr(bytes: &[u8], align: u64) -> Expr {
    let elems = bytes.iter().map(|&b| jsast::num(f64::from(b))).collect();
    shim_call(
        ShimHelper::W2Static,
        vec![
            jsast::new(jsast::id("Uint8Array"), vec![jsast::array(elems)]),
            jsast::num(align as f64),
        ],
    )
}

impl<'a> JsCx<'a> {
    /// A deduplicated module-level `{ $b, $o, $l }` fat-slice `&'static str` constant used when
    /// selective `&str` provenance analysis promotes `&str` to fat slices.
    pub fn fat_str_literal(&mut self, text: &str) -> Expr {
        let init = crate::lower::bstr::ByteStrExpr::literal(text)
            .into_fat_slice()
            .into_expr();
        if self.plans.items.is_empty() {
            return init;
        }
        let name = hoisted_name("$fs", text);
        self.state
            .hoisted_consts
            .entry(mires_object::item::JsName::new(name.clone()))
            .or_insert(init);
        jsast::id(name)
    }

    /// A `&str` literal: emits a deduplicated fat-slice constant when `fat_str` is active, or
    /// spells the byte-string literal inline (Stage 6 `hoist_consts` pools repeated strings).
    pub fn string_literal(&mut self, text: &str) -> Expr {
        if self.is_fat_str() {
            return self.fat_str_literal(text);
        }
        if self.is_host_utf16() {
            return jsast::string(text);
        }
        jsast::string(crate::lower::bstr::byte_string(text))
    }

    /// A [`ConstTree`] as the JavaScript value of type `ty`.
    pub fn const_expr(&mut self, tree: &ConstTree, ty: TypeId) -> Res<Expr> {
        if self.summary.kind == mires_object::object::ItemKind::Static && self.table.is_indirect(ty)
        {
            let snode = crate::analysis::ptr_world::PtrNode::Static {
                name_hash: crate::analysis::ptr_world::static_name_hash(
                    self.summary.key.link_name.as_str(),
                ),
            };
            if self
                .plans
                .ptr_world()
                .and_then(|pw| pw.node_summary(&snode))
                .is_some_and(|s| s.world.is_world2_linear())
            {
                if let Some((bytes, align)) =
                    crate::analysis::ptr_world::encode_w2_static_bytes(self.table, tree, ty)
                {
                    return Ok(w2_static_call_expr(&bytes, align));
                }
            }
        }
        self.const_expr_at(tree, ty, 0)
    }

    /// Lowers a 64-bit integer [`ConstTree`] directly to a signed-`Int32` [`super::i64_pair::I64PairExpr`].
    pub(in crate::lower::js) fn const_i64_pair_expr(
        &self,
        tree: &ConstTree,
        ty: TypeId,
    ) -> Option<super::i64_pair::I64PairExpr> {
        let mut cur_ty = ty;
        let mut cur_tree = tree;
        for _ in 0..16 {
            let descriptor = self.table.get(cur_ty)?;
            if let Some(inner) = descriptor.js.transparent {
                if let ConstTree::Aggregate(fields) = cur_tree {
                    if let TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    } = &descriptor.kind
                    {
                        if fields.len() == sfields.len() {
                            if let Some(sub) = fields.get(inner.field.as_usize()) {
                                cur_tree = sub;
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
            ConstTree::Scalar { bits, .. } => Some(super::i64_pair::I64PairExpr::literal(*bits)),
            ConstTree::Unit => Some(super::i64_pair::I64PairExpr::zero()),
            _ => None,
        }
    }

    /// Lowers a 64-bit integer [`ConstTree`] directly to a signed-`Int32` `(lo, hi)` pair.
    ///
    /// Kept for unit tests outside `lower::js` (`plan::enum_repr::tests`); internal callers use
    /// [`Self::const_i64_pair_expr`].
    #[cfg(test)]
    pub fn const_i64_pair(&self, tree: &ConstTree, ty: TypeId) -> Option<(Expr, Expr)> {
        self.const_i64_pair_expr(tree, ty)
            .map(super::i64_pair::I64PairExpr::into_pair)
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
        if self.heap().is_native_weak_ty(table, ty)
            && crate::analysis::heap::native_rc::is_dangling_weak_const_tree(tree)
            && self
                .heap()
                .native_rc_or_weak_pointee(table, ty)
                .and_then(|pt| table.get(pt))
                .is_some_and(|d| d.layout.is_sized())
        {
            return Ok(self.native_weak_dead_const_expr(ty));
        }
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
                            kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                            ..
                        } | TypeKind::Tuple(_)
                            | TypeKind::Array { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::CoroutineClosure { .. }
                    )
                });
                if !inner_is_aggregate {
                    if let TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    } = &descriptor.kind
                    {
                        if fields.len() == sfields.len() {
                            if let Some(sub) = fields.get(inner.field.as_usize()) {
                                return self.const_expr_at(sub, inner.ty, depth + 1);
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
        if let Some(info) = self.flat_i64_array_info(ty) {
            return flat_i64_array_const_expr(info, tree, table).ok_or_else(|| {
                decline(
                    OpClass::Constant,
                    "unsupported constant tree for committed FlatI64Array",
                )
            });
        }
        if let Some((layout, len)) = self.soa_array_layout(ty) {
            if let Some(expr) = self.soa_const_array_expr(layout, len, tree)? {
                return Ok(expr);
            }
            return Err(decline(
                OpClass::Constant,
                "unsupported constant tree for committed SoA array",
            ));
        }
        match tree {
            ConstTree::Unit => {
                if matches!(
                    value::kind(table, table.peeled(ty)),
                    Some(TypeKind::Array { element, length: 0 }) if !table.is_zst(*element)
                ) {
                    return Ok(jsast::array(Vec::new()));
                }
                if table.is_zst(ty) {
                    return Ok(jsast::undefined());
                }
                Ok(self.uninit_value(ty))
            }
            ConstTree::Scalar { bits, .. } => self.scalar_expr(*bits, ty),
            ConstTree::Str(id) => {
                let text = self.interned_str(*id, OpClass::Constant, "string constant")?;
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
                } else if self.is_fat_str() {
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
                let variants = table.variants(ty);
                let Some(descriptor) = variants.get(variant.as_usize()) else {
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
                let expr = value::enum_value(table, interns, ty, variant.as_u32(), entries)
                    .ok_or_else(|| {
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
                self.slice_expr(elements, ty, pointee, depth)
            }
            ConstTree::ConstSlot { index, elements } => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a constant memory slot at a type that is not a pointer",
                    ));
                };
                self.memory_slot_expr(elements, *index, ty, pointee, depth)
            }
            ConstTree::SliceAddress { address, length } => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return Err(decline(
                        OpClass::Constant,
                        "a provenance-free slice constant at a type that is not a pointer",
                    ));
                };
                self.slice_address_expr(*address, *length, ty, pointee)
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
        match self.field_key(key, OpClass::Constant)? {
            super::ResolvedFieldKey::Name(name) => Ok(name.to_owned()),
            super::ResolvedFieldKey::Index(index) => Ok(format!("_{index}")),
            super::ResolvedFieldKey::Transparent => Err(decline(
                OpClass::Constant,
                "a named field of a zero-sized aggregate has no key in the type table",
            )),
        }
    }

    /// Shared frozen dead-cell singleton for a dangling `Weak::new()` constant lowered under
    /// `NativeRc`, matching `lower::js::call::native_rc::lower_native_weak_new` so `Weak::ptr_eq`
    /// agrees between const-evaluated and runtime `Weak::new()` values.
    fn native_weak_dead_const_expr(&self, weak_ty: TypeId) -> Expr {
        let dead_cell = shim_call(ShimHelper::RcDeadCell, Vec::new());
        if self.table.is_indirect(weak_ty) {
            let field =
                super::call::native_rc::rc_ptr_field_name(self.table, self.interns, weak_ty);
            jsast::object(vec![(field, dead_cell)])
        } else {
            dead_cell
        }
    }

    fn try_dangling_native_weak_scalar(&self, bits: u128, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        (bits == u128::from(u32::MAX)
            && self.heap().is_native_weak_ty(table, ty)
            && self
                .heap()
                .native_rc_or_weak_pointee(table, ty)
                .and_then(|pt| table.get(pt))
                .is_some_and(|d| d.layout.is_sized()))
        .then(|| self.native_weak_dead_const_expr(ty))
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
        if let Some(dead) = self.try_dangling_native_weak_scalar(bits, ty) {
            return Ok(dead);
        }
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
        if let Some(size) = self.byte_layout_union_size(ty) {
            return super::byte_layout_union::scalar_bits_to_uint8_array(bits, size);
        }
        if let Some(layout) = self.pod_flat_layout(ty) {
            return pod_flat_scalar_expr(bits, layout);
        }
        if let Some(info) = self.flat_i64_array_info(ty) {
            return flat_i64_array_const_expr(
                info,
                &ConstTree::Scalar {
                    bits,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                table,
            )
            .ok_or_else(|| {
                decline(
                    OpClass::Constant,
                    "scalar constant of a multi-element FlatI64Array",
                )
            });
        }
        if let Some(entry) = self.flat_fields_plan().and_then(|p| p.get(table, ty)) {
            return self.flat_fields_scalar_expr(bits, entry, depth);
        }
        match &descriptor.kind {
            TypeKind::Bool => Ok(jsast::boolean(bits != 0)),
            TypeKind::Char => Ok(jsast::num(bits as f64)),
            TypeKind::Integer { .. } => value::int_literal(table, ty, bits)
                .ok_or_else(|| decline(OpClass::Constant, "integer literal at a non-integer type")),
            TypeKind::Float(FloatWidth::F32) => Ok(jsast::f32_from_bits(bits as u32)),
            TypeKind::Float(FloatWidth::F64) => Ok(jsast::f64_from_bits(bits as u64)),
            TypeKind::Float(width) => Err(decline(
                OpClass::Constant,
                format!("f{} constants are not supported", width.bits()),
            )),
            // A pointer in a register with no provenance is an address (`constant.rs:400`).
            TypeKind::RawPointer { .. } | TypeKind::Reference { .. } | TypeKind::FnPtr { .. } => {
                Ok(jsast::num(bits as f64))
            }
            // A `Number` enum is its discriminant, re-signed through its repr.
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                if let Some(EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number {
                    width,
                    signed,
                })) = table.enum_repr(ty)
                {
                    return Ok(match width.int_repr() {
                        mires_object::jir::types::IntRepr::BigInt => {
                            value::wide_int_literal(signed, width.bits(), width.truncate(bits))
                        }
                        mires_object::jir::types::IntRepr::Number => {
                            jsast::num(value::resign(signed, width.bits(), bits) as f64)
                        }
                    });
                }
                // A direct tag: the variant whose tag these bits are, fieldless.
                if let EnumTagLayout::Direct(width) = tag_layout {
                    let Some(index) = variants
                        .iter()
                        .position(|variant| width.truncate(variant.logical_discr as u128) == bits)
                    else {
                        return Err(decline(
                            OpClass::Constant,
                            format!("scalar constant `{bits}` names no variant of the enum"),
                        ));
                    };
                    if !variants[mires_object::jir::types::VariantIdx(index as u32)]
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
                let (index, carries_payload) = if let EnumTagLayout::Niche(niche) = tag_layout {
                    let index = value::niche_variant(table, variants.as_slice(), niche, bits);
                    (index, index == niche.untagged_variant.as_u32())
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
                let Some(variant) = variants.get(mires_object::jir::types::VariantIdx(index))
                else {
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
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } => {
                let mut entries = Vec::with_capacity(sfields.len());
                let mut carried = false;
                for (fi, field) in sfields.iter().enumerate() {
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
                        if self.is_split_i64_field(ty, fi as u32) {
                            let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                            let (lo, hi) = super::i64_pair::I64PairExpr::literal(bits).into_pair();
                            entries.push((k_lo, lo));
                            entries.push((k_hi, hi));
                            continue;
                        }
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

    fn flat_fields_scalar_expr(
        &self,
        bits: u128,
        entry: &crate::plan::flat_fields::FlatFieldsEntry,
        depth: u32,
    ) -> Res<Expr> {
        match entry {
            crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(_) => Err(decline(
                OpClass::Constant,
                "scalar constant of a multi-element FlatFields array",
            )),
            crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                if st.fields.iter().any(|f| {
                    matches!(
                        f,
                        crate::plan::flat_fields::FlatStructField::UnboxedString { .. }
                    )
                }) {
                    return Err(decline(
                        OpClass::Constant,
                        "scalar constant of a FlatFields struct with an unboxed String field",
                    ));
                }
                let leaves = st.all_leaf_keys();
                if leaves.len() == 1 {
                    let (key, leaf_ty) = leaves.into_iter().next().expect("checked len == 1");
                    let val = self.scalar_expr_at(bits, leaf_ty, depth + 1)?;
                    Ok(jsast::object(vec![(key, val)]))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "scalar constant of a multi-leaf FlatFields struct",
                    ))
                }
            }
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
        if self.heap().native_string_enabled()
            && descriptor.candidate() == mires_object::jir::types::RepresentationCandidate::String
        {
            return Ok(if self.heap().string_capacity_observed() {
                jsast::object_of(vec![("s", jsast::string("")), ("cap", jsast::num(0))])
            } else {
                jsast::object_of(vec![("s", jsast::string(""))])
            });
        }
        match self.direct_vec_tier(ty) {
            crate::plan::vec_repr::VecTier::Soa { layout, .. } => {
                return Ok(super::soa::empty_vec_expr(layout));
            }
            crate::plan::vec_repr::VecTier::Native { .. } => {
                if let Some(empty) =
                    value::empty_native_vec_expr_for_heap(table, self.interns, ty, self.heap())
                {
                    return Ok(empty);
                }
            }
            crate::plan::vec_repr::VecTier::Baseline => {}
        }
        if let Some(layout) = self.pod_flat_layout(ty) {
            return self.pod_flat_aggregate_expr(fields, ty, layout, depth);
        }
        if let Some(entry) = self.flat_fields_plan().and_then(|p| p.get(table, ty)) {
            return match entry {
                crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                    if fields.len() != arr.len {
                        return Err(decline(
                            OpClass::Constant,
                            format!(
                                "FlatFields standalone array constant length mismatch: got {}, expected {}",
                                fields.len(),
                                arr.len
                            ),
                        ));
                    }
                    let mut entries = Vec::with_capacity(arr.len);
                    for (k, tree) in arr.keys.iter().zip(fields) {
                        entries
                            .push((k.clone(), self.const_expr_at(tree, arr.elem_ty, depth + 1)?));
                    }
                    Ok(jsast::object(entries))
                }
                crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                    self.flat_fields_struct_const_expr(fields, ty, st, depth)
                }
            };
        }
        match &descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } => {
                let mut entries = Vec::with_capacity(fields.len());
                for (fi, (field, tree)) in sfields.iter().zip(fields).enumerate() {
                    // A zero-sized struct's fields have no keys in the table; the value is `{}`
                    // (spec: `constant.rs:255-269` prints the keys, with `undefined` values).
                    if matches!(field.key, FieldKey::Transparent) {
                        continue;
                    }
                    let key = self.field_key_name(field.key)?;
                    if self.is_split_i64_field(ty, fi as u32) {
                        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                        let (lo, hi) = if let Some(pair) = self.const_i64_pair_expr(tree, field.ty)
                        {
                            pair.into_pair()
                        } else {
                            let expr = self.const_expr_at(tree, field.ty, depth + 1)?;
                            if super::i64_pair::is_trivial(&expr) {
                                super::i64_pair::BigIntExpr::from_bigint(expr)
                                    .unpack_to_pair()
                                    .into_pair()
                            } else {
                                return Err(decline(
                                    OpClass::Constant,
                                    "non-scalar constant for split i64 struct field",
                                ));
                            }
                        };
                        entries.push((k_lo, lo));
                        entries.push((k_hi, hi));
                        continue;
                    }
                    let mut val = self.const_expr_at(tree, field.ty, depth + 1)?;
                    if self.is_smi_u32_field(ty, fi as u32) {
                        val = JsCx::smi_i32_store(val);
                    }
                    entries.push((key, val));
                }
                Ok(jsast::object(entries))
            }
            TypeKind::Adt {
                kind: AdtKind::Union {
                    fields: ufields, ..
                },
                ..
            } => {
                if let Some(size) = self.byte_layout_union_size(ty) {
                    if !fields.is_empty() && fields.len() != ufields.len() {
                        return Err(decline(
                            OpClass::Constant,
                            "a union constant that is not transparent",
                        ));
                    }
                    let Some(bytes) =
                        super::byte_layout_union::pack_union_const_bytes(table, ty, fields, size)
                    else {
                        return Err(decline(
                            OpClass::Constant,
                            "unsupported constant tree for ByteLayoutUnion",
                        ));
                    };
                    return Ok(super::byte_layout_union::new_uint8_array_const(&bytes));
                }
                if fields.is_empty() {
                    return Ok(jsast::object(Vec::new()));
                }
                if fields.len() != ufields.len() {
                    return Err(decline(
                        OpClass::Constant,
                        "a union constant that is not transparent",
                    ));
                }
                // Preserve the single-active-field invariant for Tier-2 object-backed multi-field
                // unions by emitting only the largest initialized decodable field.
                let mut candidates: Vec<(usize, bool, u64)> = ufields
                    .iter()
                    .zip(fields)
                    .enumerate()
                    .filter(|(_, (field, tree))| {
                        !matches!(field.key, FieldKey::Transparent)
                            && !(matches!(tree, ConstTree::Unit) && !table.is_zst(field.ty))
                    })
                    .map(|(idx, (field, _))| {
                        let non_zst = !table.is_zst(field.ty);
                        let sz = value::size_of(table, field.ty).unwrap_or(0);
                        (idx, non_zst, sz)
                    })
                    .collect();
                candidates.sort_by(|a, b| {
                    b.1.cmp(&a.1)
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| a.0.cmp(&b.0))
                });
                let mut first_err = None;
                for (idx, _, _) in candidates {
                    let field = &ufields[mires_object::jir::types::FieldIdx(idx as u32)];
                    let tree = &fields[idx];
                    let key = self.field_key_name(field.key)?;
                    match self.const_expr_at(tree, field.ty, depth + 1) {
                        Ok(val) => return Ok(jsast::object(vec![(key, val)])),
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(jsast::object(Vec::new()))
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
            TypeKind::Array { element, length } => {
                if table.crosses_transparent_union(*element)
                    && !table.needs_clone(*element)
                    && fields.len() == *length as usize
                    && fields.iter().all(|tree| matches!(tree, ConstTree::Unit))
                {
                    if self.opts.is_optimized() && (8..=0x7fff_ffff).contains(length) {
                        if let Some((ctor, _)) = super::rvalue::typed_array_ctor(table, *element) {
                            return Ok(jsast::new(
                                jsast::id(ctor),
                                vec![jsast::num(*length as f64)],
                            ));
                        }
                    }
                    if *length >= 4 && self.uninit_value(*element) == jsast::undefined() {
                        return Ok(jsast::method_call(
                            jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)]),
                            "fill",
                            vec![jsast::undefined()],
                        ));
                    }
                }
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

    /// Flattens a `ConstTree::Aggregate` of a committed `FlatFieldsPlan` struct directly into
    /// its leaf property keys (`Direct`, `FlatArray`, and recursively nested `FlatStruct`).
    fn flat_fields_struct_const_expr(
        &mut self,
        fields: &[ConstTree],
        ty: TypeId,
        layout: &crate::plan::flat_fields::FlatStructLayout,
        depth: u32,
    ) -> Res<Expr> {
        use crate::plan::flat_fields::FlatStructField;

        if fields.len() != layout.fields.len() {
            return Err(decline(
                OpClass::Constant,
                format!(
                    "FlatFields struct constant field count mismatch: got {}, expected {}",
                    fields.len(),
                    layout.fields.len()
                ),
            ));
        }
        let mut entries = Vec::with_capacity(layout.total_js_keys);
        for (fi, (f_spec, f_tree)) in layout.fields.iter().zip(fields).enumerate() {
            match f_spec {
                FlatStructField::Zst => {}
                FlatStructField::Direct { key, ty: f_ty } => {
                    let mut val = self.const_expr_at(f_tree, *f_ty, depth + 1)?;
                    if self.is_smi_u32_field(ty, fi as u32) {
                        val = JsCx::smi_i32_store(val);
                    }
                    entries.push((key.clone(), val));
                }
                FlatStructField::UnboxedString { key, .. } => match f_tree {
                    ConstTree::Aggregate(_) | ConstTree::Unit => {
                        entries.push((key.clone(), jsast::string("")));
                    }
                    ConstTree::Str(id) => {
                        let text =
                            self.interned_str(*id, OpClass::Constant, "unboxed string constant")?;
                        entries.push((key.clone(), self.string_literal(text)));
                    }
                    _ => {
                        return Err(decline(
                            OpClass::Constant,
                            "unsupported constant tree for unboxed String struct field",
                        ));
                    }
                },
                FlatStructField::FlatArray { keys, elem_ty, .. } => match f_tree {
                    ConstTree::Aggregate(elems) if elems.len() == keys.len() => {
                        for (k, e_tree) in keys.iter().zip(elems) {
                            entries.push((
                                k.clone(),
                                self.const_expr_at(e_tree, *elem_ty, depth + 1)?,
                            ));
                        }
                    }
                    ConstTree::Unit => {
                        for k in keys {
                            entries.push((
                                k.clone(),
                                self.const_expr_at(&ConstTree::Unit, *elem_ty, depth + 1)?,
                            ));
                        }
                    }
                    _ => {
                        return Err(decline(
                            OpClass::Constant,
                            "unsupported constant tree for embedded FlatFields array field",
                        ));
                    }
                },
                FlatStructField::FlatStruct { leaves, .. } => {
                    let single_leaf = leaves.len() == 1;
                    for leaf in leaves {
                        let val = self.extract_flat_const_leaf(
                            f_tree,
                            &leaf.path,
                            leaf.ty,
                            single_leaf,
                            depth + 1,
                        )?;
                        entries.push((leaf.full_key.clone(), val));
                    }
                }
            }
        }
        Ok(jsast::object(entries))
    }

    fn extract_flat_const_leaf(
        &mut self,
        tree: &ConstTree,
        path: &[crate::plan::flat_fields::FlatStep],
        leaf_ty: TypeId,
        single_leaf: bool,
        depth: u32,
    ) -> Res<Expr> {
        let mut cur = tree;
        for &step in path {
            match cur {
                ConstTree::Unit => {
                    return self.const_expr_at(&ConstTree::Unit, leaf_ty, depth);
                }
                ConstTree::Scalar { bits, .. } if single_leaf => {
                    return self.scalar_expr_at(*bits, leaf_ty, depth);
                }
                ConstTree::Aggregate(items) => {
                    let idx = match step {
                        crate::plan::flat_fields::FlatStep::Field(f) => f as usize,
                        crate::plan::flat_fields::FlatStep::ConstIndex(i) => i,
                    };
                    cur = items.get(idx).ok_or_else(|| {
                        decline(
                            OpClass::Constant,
                            "FlatFields embedded struct constant path out of bounds",
                        )
                    })?;
                }
                _ => {
                    return Err(decline(
                        OpClass::Constant,
                        "unsupported constant tree for embedded FlatFields struct field",
                    ));
                }
            }
        }
        self.const_expr_at(cur, leaf_ty, depth)
    }

    /// Flattens a `ConstTree::Aggregate` of a `PodFlat` struct/tuple into a compact
    /// `new Uint8Array(N)` / `new Uint8Array([...])` (or `Int8Array`) literal.
    fn pod_flat_aggregate_expr(
        &self,
        fields: &[ConstTree],
        ty: TypeId,
        layout: &crate::plan::pod_flat::PodFlatLayout,
        depth: u32,
    ) -> Res<Expr> {
        let len = usize::try_from(layout.len).map_err(|_| {
            decline(
                OpClass::Constant,
                "PodFlat aggregate constant length overflows usize",
            )
        })?;
        let mut out = vec![None; len];
        self.flatten_pod_flat_aggregate_into(fields, ty, layout, 0, &mut out, depth)?;
        let bytes: Vec<u8> = out
            .into_iter()
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(|| {
                decline(
                    OpClass::Constant,
                    "PodFlat aggregate constant did not initialize all bytes",
                )
            })?;
        Ok(pod_flat_bytes_expr(&bytes, layout.elem))
    }

    fn flatten_pod_flat_aggregate_into(
        &self,
        fields: &[ConstTree],
        ty: TypeId,
        layout: &crate::plan::pod_flat::PodFlatLayout,
        base_off: usize,
        out: &mut [Option<u8>],
        depth: u32,
    ) -> Res<()> {
        if depth > 256 {
            return Err(decline(
                OpClass::Constant,
                "PodFlat constant tree deeper than 256 levels",
            ));
        }
        let Some(desc) = self.table.get(ty) else {
            return Err(decline(
                OpClass::Constant,
                "PodFlat aggregate constant at an unknown type",
            ));
        };
        if fields.len() != layout.fields.len() {
            return Err(decline(
                OpClass::Constant,
                format!(
                    "PodFlat aggregate constant field count mismatch: got {}, expected {}",
                    fields.len(),
                    layout.fields.len()
                ),
            ));
        }
        let field_ty_at = |idx: usize| -> Option<TypeId> {
            match &desc.kind {
                TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => sfields
                    .get(mires_object::jir::types::FieldIdx(idx as u32))
                    .map(|f| f.ty),
                TypeKind::Tuple(elems) => elems.get(idx).copied(),
                _ => None,
            }
        };
        for (idx, (kind, tree)) in layout.fields.iter().zip(fields).enumerate() {
            match *kind {
                crate::plan::pod_flat::PodFlatFieldKind::Zst => {}
                crate::plan::pod_flat::PodFlatFieldKind::ByteLeaf { offset }
                | crate::plan::pod_flat::PodFlatFieldKind::SubBytes { offset, .. } => {
                    let field_ty = field_ty_at(idx).ok_or_else(|| {
                        decline(
                            OpClass::Constant,
                            "PodFlat aggregate constant field descriptor missing",
                        )
                    })?;
                    let off = usize::try_from(offset)
                        .ok()
                        .and_then(|o| base_off.checked_add(o))
                        .ok_or_else(|| {
                            decline(OpClass::Constant, "PodFlat constant field offset overflow")
                        })?;
                    self.flatten_pod_flat_tree_into(tree, field_ty, off, out, depth + 1)?;
                }
            }
        }
        Ok(())
    }

    fn flatten_pod_flat_tree_into(
        &self,
        tree: &ConstTree,
        ty: TypeId,
        base_off: usize,
        out: &mut [Option<u8>],
        depth: u32,
    ) -> Res<()> {
        if depth > 256 {
            return Err(decline(
                OpClass::Constant,
                "PodFlat constant tree deeper than 256 levels",
            ));
        }
        let Some(desc) = self.table.get(ty) else {
            return Err(decline(
                OpClass::Constant,
                "PodFlat constant leaf type missing from the type table",
            ));
        };
        if desc.layout.is_zst() {
            return Ok(());
        }
        if let Some(inner) = desc.js.transparent {
            if let ConstTree::Aggregate(fields) = tree {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &desc.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field.as_usize()) {
                            let inner_size =
                                desc.layout.size().and_then(|s| usize::try_from(s).ok());
                            if let Some(sz) = inner_size {
                                let mut trial = vec![None; sz];
                                if self
                                    .flatten_pod_flat_tree_into(
                                        tree,
                                        inner.ty,
                                        0,
                                        &mut trial,
                                        depth + 1,
                                    )
                                    .is_ok()
                                    && trial.iter().all(Option::is_some)
                                {
                                    let end = base_off.checked_add(sz).ok_or_else(|| {
                                        decline(OpClass::Constant, "PodFlat byte slice overflow")
                                    })?;
                                    let dst = out.get_mut(base_off..end).ok_or_else(|| {
                                        decline(
                                            OpClass::Constant,
                                            "PodFlat byte slice out of bounds",
                                        )
                                    })?;
                                    dst.copy_from_slice(&trial);
                                    return Ok(());
                                }
                            }
                            return self.flatten_pod_flat_tree_into(
                                sub,
                                inner.ty,
                                base_off,
                                out,
                                depth + 1,
                            );
                        }
                    }
                }
            }
            return self.flatten_pod_flat_tree_into(tree, inner.ty, base_off, out, depth + 1);
        }
        if let TypeKind::Pattern(base) = desc.kind {
            return self.flatten_pod_flat_tree_into(tree, base, base_off, out, depth + 1);
        }
        if let Some(sub_layout) = self.pod_flat_layout(ty) {
            let sub_len = usize::try_from(sub_layout.len).map_err(|_| {
                decline(
                    OpClass::Constant,
                    "PodFlat sub-layout length overflows usize",
                )
            })?;
            return match tree {
                ConstTree::Unit => fill_pod_flat_zeros(out, base_off, sub_len),
                ConstTree::Scalar { bits, .. } => {
                    unpack_pod_flat_scalar_into(*bits, out, base_off, sub_len)
                }
                ConstTree::Aggregate(sub_fields) => self.flatten_pod_flat_aggregate_into(
                    sub_fields,
                    ty,
                    sub_layout,
                    base_off,
                    out,
                    depth + 1,
                ),
                _ => Err(decline(
                    OpClass::Constant,
                    "unsupported ConstTree leaf inside PodFlat sub-aggregate",
                )),
            };
        }
        match &desc.kind {
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            } => {
                let slot = out.get_mut(base_off).ok_or_else(|| {
                    decline(OpClass::Constant, "PodFlat byte leaf offset out of bounds")
                })?;
                match tree {
                    ConstTree::Unit => {
                        *slot = Some(0);
                        Ok(())
                    }
                    ConstTree::Scalar { bits, .. } => {
                        *slot = Some((*bits & 0xFF) as u8);
                        Ok(())
                    }
                    _ => Err(decline(
                        OpClass::Constant,
                        "unsupported ConstTree for PodFlat byte leaf",
                    )),
                }
            }
            TypeKind::Array { element, length } => {
                let arr_len = usize::try_from(*length).map_err(|_| {
                    decline(OpClass::Constant, "PodFlat array length overflows usize")
                })?;
                match tree {
                    ConstTree::Unit => fill_pod_flat_zeros(out, base_off, arr_len),
                    ConstTree::Scalar { bits, .. } => {
                        unpack_pod_flat_scalar_into(*bits, out, base_off, arr_len)
                    }
                    ConstTree::Aggregate(elems) if elems.len() == arr_len => {
                        for (i, el) in elems.iter().enumerate() {
                            let off = base_off.checked_add(i).ok_or_else(|| {
                                decline(OpClass::Constant, "PodFlat array element offset overflow")
                            })?;
                            self.flatten_pod_flat_tree_into(el, *element, off, out, depth + 1)?;
                        }
                        Ok(())
                    }
                    _ => Err(decline(
                        OpClass::Constant,
                        "unsupported ConstTree for PodFlat byte array field",
                    )),
                }
            }
            _ => Err(decline(
                OpClass::Constant,
                "unexpected non-byte type inside PodFlat constant",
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
                let text =
                    self.interned_str(*id, OpClass::Constant, "string reference constant")?;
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
                } else if self.is_fat_str() {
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
            _ if table.is_zst(pointee) => {
                if matches!(
                    value::kind(table, table.peeled(pointee)),
                    Some(TypeKind::Array { element, length: 0 }) if !table.is_zst(*element)
                ) {
                    return Ok(self.maybe_hoist_const_ref(
                        inner,
                        ty,
                        pointee,
                        jsast::array(Vec::new()),
                    ));
                }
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
                        if is_immut
                            && !elements.is_empty()
                            && !table.is_indirect(*element)
                            && self.flat_i64_array_info(pointee).is_none()
                            && self
                                .flat_fields_plan()
                                .and_then(|p| p.standalone_array(table, pointee))
                                .is_none()
                        {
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
        if !const_tree_pure_for_hoist(inner) {
            return value;
        }
        self.maybe_hoist_const_container(ty, pointee, value)
    }

    /// Hoists the backing array of a pure immutable constant slice of indirect elements (e.g.
    /// `&'static [(char, char)]`, `&'static [(&str, &[(char, char)])]`) to a shared module-level
    /// `const $cr$h<hash>` binding, matching [`Self::maybe_hoist_const_ref`].
    fn maybe_hoist_const_slice_buf(
        &mut self,
        elements: &[ConstTree],
        ty: TypeId,
        pointee: TypeId,
        value: Expr,
    ) -> Expr {
        if !elements.iter().all(const_tree_pure_for_hoist) {
            return value;
        }
        self.maybe_hoist_const_container(ty, pointee, value)
    }

    fn maybe_hoist_const_container(&mut self, ty: TypeId, pointee: TypeId, value: Expr) -> Expr {
        if self.plans.items.is_empty() {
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
        ) || is_nonempty_byte_typed_array_new(&value);
        if !is_immut_ptr || !is_nonempty_container || !expr_hoistable_const_ref(&value, true) {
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
            .entry(mires_object::item::JsName::new(name.clone()))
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
            return shim_call(ShimHelper::Box, vec![value]);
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
        vtable: mires_object::jir::StrId,
        depth: u32,
    ) -> Res<Expr> {
        let meta_name = self
            .interned_str(vtable, OpClass::Constant, "dyn constant vtable name")?
            .to_owned();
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
                target: GlobalReference::Static(stat),
                offset,
            } => {
                if *offset != 0 {
                    return Err(decline(
                        OpClass::Constant,
                        "a pointer into the middle of a `static` is not supported by mires",
                    ));
                }
                let binding = jsast::id(
                    self.interned_str(stat.link_name, OpClass::Constant, "static link name")?
                        .to_owned(),
                );
                if self.table.is_indirect(concrete) {
                    binding
                } else {
                    ptr::slot(binding, jsast::num(0))
                }
            }
            ConstTree::StaticField { target, path } => {
                self.static_field_ptr_expr(target.link_name, path, concrete, false)?
            }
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
        if let Some((slot_hash, bytes, align)) =
            crate::analysis::ptr_world::const_slot_static_hash(self.table, pointee, elements)
        {
            let snode = crate::analysis::ptr_world::PtrNode::Static {
                name_hash: slot_hash,
            };
            if self
                .plans
                .ptr_world()
                .and_then(|pw| pw.node_summary(&snode))
                .is_some_and(|s| s.world.is_world2_linear())
            {
                let init = w2_static_call_expr(&bytes, align);
                let base_expr = if self.plans.items.is_empty() {
                    init
                } else {
                    let name = format!("$w2s$h{:016x}", slot_hash as u64);
                    self.state
                        .hoisted_consts
                        .entry(mires_object::item::JsName::new(name.clone()))
                        .or_insert(init);
                    jsast::id(name)
                };
                let elem_sz = self
                    .table
                    .get(self.table.peeled(pointee))
                    .and_then(|d| d.layout.size())
                    .unwrap_or(1);
                let byte_off = u64::from(offset).saturating_mul(elem_sz);
                return Ok(if byte_off == 0 {
                    base_expr
                } else {
                    jsast::u32_wrap(jsast::binary(
                        BinOp::Add,
                        base_expr,
                        jsast::num(byte_off as f64),
                    ))
                });
            }
        }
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
    /// module-level `const $msb$h<hash>` (for proven Rust `u8` elements) or `const $ms$h<hash>`
    /// (for all other scalar element types) binding so repeated uses preserve pointer identity
    /// (`ptr::eq`) and avoid per-call allocation. Keyed by element size plus expression text so
    /// distinct-width primitive arrays never alias each other's backing buffer.
    fn maybe_hoist_memory_slot(
        &mut self,
        elements: &[ConstTree],
        elem_ty: TypeId,
        value: Expr,
    ) -> Expr {
        if self.plans.items.is_empty()
            || !elements.iter().all(const_tree_pure_for_hoist)
            || !expr_hoistable_const_ref(&value, true)
        {
            return value;
        }
        let peeled_elem = self.table.peeled(elem_ty);
        let is_u8 = matches!(
            value::kind(self.table, peeled_elem),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            })
        );
        // Non-negative `i8` constants (`0..=127`, e.g. `b"foo" as *const _ as *const i8`)
        // have identical JS element values as `u8` and share the same `$msb` / `$fs$...$b`
        // backing array so cross-signedness pointer identity (`ptr::eq`) holds.
        let is_nonneg_i8 = matches!(
            value::kind(self.table, peeled_elem),
            Some(TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            })
        ) && elements
            .iter()
            .all(|el| matches!(el, ConstTree::Scalar { bits, .. } if *bits <= i8::MAX as u128));
        let is_byte_compat = is_u8 || is_nonneg_i8;
        // Under `fat_str`, share the backing `$fs$h...$b` buffer between `&'static str` literals
        // and CTFE-folded `*const u8` / `*const i8` / `&[u8]` / `&[u8; N]` byte constants with
        // identical UTF-8 bytes (e.g. `const STR: &str = "hello"; STR as *const str as *const u8`).
        if self.is_fat_str() && !elements.is_empty() && is_byte_compat {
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
                    return ptr::prop(fat, PtrProp::Buf);
                }
            }
        }
        let elem_size = self
            .table
            .get(peeled_elem)
            .and_then(|d| d.layout.size())
            .unwrap_or(0);
        let key = format!("{elem_size}:{}", jsast::expr_to_string(&value));
        let prefix = if is_byte_compat { "$msb" } else { "$ms" };
        let name = hoisted_name(prefix, &key);
        self.state
            .hoisted_consts
            .entry(mires_object::item::JsName::new(name.clone()))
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
        if self.utf16_str_enabled()
            && crate::analysis::utf16_str::is_u16_shared_slice_ref(table, ty)
            && crate::analysis::utf16_str::is_u16_ty(table, element)
        {
            return self.const_u16_str_expr(elements);
        }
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
        let buf = if is_immut && !elements.is_empty() {
            if !table.is_indirect(element) {
                self.maybe_hoist_memory_slot(elements, element, array)
            } else {
                self.maybe_hoist_const_slice_buf(elements, ty, pointee, array)
            }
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
    fn slice_address_expr(
        &self,
        address: u64,
        length: u64,
        ty: TypeId,
        pointee: TypeId,
    ) -> Res<Expr> {
        let Some(TypeKind::Slice(element)) = value::kind(self.table, pointee) else {
            if self.table.unsized_tail(pointee).is_some_and(|t| {
                matches!(
                    value::kind(self.table, self.table.peeled(t.ty)),
                    Some(TypeKind::Slice(_) | TypeKind::Str)
                )
            }) {
                return Ok(ptr::fat_dyn(
                    jsast::num(address as f64),
                    jsast::num(length as f64),
                ));
            }
            return Err(decline(
                OpClass::Constant,
                "a provenance-free slice constant whose pointee is not a slice",
            ));
        };
        if self.utf16_str_enabled()
            && length == 0
            && crate::analysis::utf16_str::is_u16_shared_slice_ref(self.table, ty)
            && crate::analysis::utf16_str::is_u16_ty(self.table, *element)
        {
            return Ok(jsast::string(""));
        }
        if !self.table.is_zst(*element) && address > 0 && address < 4096 {
            return Ok(shim_call(
                ShimHelper::SliceFromParts,
                vec![jsast::num(address as f64), jsast::num(length as f64)],
            ));
        }
        Ok(ptr::fat_slice(
            jsast::num(address as f64),
            jsast::num(0),
            jsast::num(length as f64),
        ))
    }

    fn const_u16_str_expr(&self, elements: &[ConstTree]) -> Res<Expr> {
        if elements.is_empty() {
            return Ok(jsast::string(""));
        }
        let mut units: Vec<u16> = Vec::with_capacity(elements.len());
        for tree in elements {
            let ConstTree::Scalar {
                bits,
                width: mires_object::jir::types::IntWidth::W16,
            } = tree
            else {
                return Err(decline(
                    OpClass::Constant,
                    "non-scalar element in Utf16Str const &[u16]",
                ));
            };
            units.push(*bits as u16);
        }
        if let Ok(s) = String::from_utf16(&units) {
            return Ok(jsast::string(s));
        }
        // Contains lone surrogate(s): emit exact `String.fromCharCode(...)` chunks joined by `+`.
        let mut expr: Option<Expr> = None;
        for chunk in units.chunks(32) {
            let args = chunk.iter().map(|&u| jsast::num(f64::from(u))).collect();
            let piece = jsast::method_call(jsast::id("String"), "fromCharCode", args);
            expr = Some(match expr {
                None => piece,
                Some(prev) => jsast::binary(jsast::BinOp::Add, prev, piece),
            });
        }
        Ok(expr.unwrap_or_else(|| jsast::string("")))
    }

    /// A pointer to a global (`constant.rs::pointer_expr`, `Function`/`Static`).
    fn global_expr(&self, target: &GlobalReference, offset: u64, ty: TypeId) -> Res<Expr> {
        match target {
            GlobalReference::Function(func_ref) => {
                let fn_ident = jsast::id(
                    self.interns
                        .str(func_ref.link_name)
                        .unwrap_or("")
                        .to_owned(),
                );
                // A non-capturing closure coerced to a `fn` pointer inside CTFE (`const`/`static`,
                // e.g. `RawWakerVTable::new(|p| ..., ...)`) resolves to its `FnOnce::call_once`
                // shim whose first MIR parameter is the zero-sized closure environment. Mirror
                // `rvalue.rs::ClosureFnPointer` by prepending `undefined` for the environment slot.
                if let Some(TypeKind::FnPtr { sig }) =
                    value::kind(self.table, self.table.peeled(ty))
                {
                    if let (Some(sig_desc), Some(entry)) =
                        (self.interns.sig(*sig), self.plans.items.get(&func_ref.item))
                    {
                        let arity = sig_desc.inputs.len();
                        let expected_params = arity + 1 + usize::from(entry.caller_location);
                        if entry.is_zst_closure_receiver && entry.params == Some(expected_params) {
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
            GlobalReference::Static(stat) => {
                if offset != 0 {
                    return Err(decline(
                        OpClass::Constant,
                        "a pointer into the middle of a `static` is not supported by mires",
                    ));
                }
                let stat_name =
                    self.interned_str(stat.link_name, OpClass::Constant, "static link name")?;
                let binding = jsast::id(stat_name.to_owned());
                let snode = crate::analysis::ptr_world::PtrNode::Static {
                    name_hash: crate::analysis::ptr_world::static_name_hash(stat_name),
                };
                if self
                    .plans
                    .ptr_world()
                    .and_then(|pw| pw.node_summary(&snode))
                    .is_some_and(|s| s.world.is_world2_linear())
                {
                    return Ok(binding);
                }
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
                    return Ok(shim_call(ShimHelper::Box, vec![binding]));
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
    fn static_field_expr(&self, target: &StaticRef, path: &StaticPath, ty: TypeId) -> Res<Expr> {
        let stat_name = self.interned_str(
            target.link_name,
            OpClass::Constant,
            "static field link name",
        )?;
        let snode = crate::analysis::ptr_world::PtrNode::Static {
            name_hash: crate::analysis::ptr_world::static_name_hash(stat_name),
        };
        if self
            .plans
            .ptr_world()
            .and_then(|pw| pw.node_summary(&snode))
            .is_some_and(|s| s.world.is_world2_linear())
        {
            if let Some(byte_off) =
                crate::analysis::ptr_world::static_path_w2_byte_offset(self.table, ty, path)
            {
                let binding = jsast::id(stat_name.to_owned());
                return Ok(if byte_off == 0 {
                    binding
                } else {
                    jsast::u32_wrap(jsast::binary(
                        BinOp::Add,
                        binding,
                        jsast::num(byte_off as f64),
                    ))
                });
            }
        }
        let Some(pointee) = value::pointee_of(self.table, ty) else {
            return Err(decline(
                OpClass::Constant,
                "a `static` field pointer constant at a type that is not a pointer",
            ));
        };
        let is_raw = value::is_raw(self.table, ty);
        self.static_field_ptr_expr(target.link_name, path, pointee, is_raw)
    }

    fn static_slice_expr(
        &self,
        target: &StaticRef,
        path: &[StaticStep],
        start: u32,
        length: u64,
    ) -> Res<Expr> {
        let mut buf = jsast::id(
            self.interned_str(
                target.link_name,
                OpClass::Constant,
                "static slice link name",
            )?
            .to_owned(),
        );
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
        link_name: mires_object::jir::StrId,
        path: &StaticPath,
        pointee: TypeId,
        is_raw: bool,
    ) -> Res<Expr> {
        let (last, prefix) = path.split_last();
        let mut parent = jsast::id(
            self.interned_str(
                link_name,
                OpClass::Constant,
                "static field pointer link name",
            )?
            .to_owned(),
        );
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

    /// The caller `Location` of `fact`: the `panic_location` lang item's struct with its first
    /// three fields `file`, `line`, `col + 1` (Stage 6 `hoist_consts` pools repeated locations).
    pub fn caller_location_value(&mut self, fact: &SourceFact) -> Res<Expr> {
        let file = self
            .interned_str(fact.file, OpClass::Constant, "caller location file")?
            .to_owned();
        let line = fact.line;
        let column = fact.col + 1;
        let (file_key, file_is_mut_str, line_key, col_key) = self.location_field_keys()?;
        let file_expr = if self.is_fat_str() {
            self.fat_str_literal(&file)
        } else {
            let file = crate::lower::bstr::byte_string(&file);
            if file_is_mut_str {
                self.str_to_bytes(jsast::string(file))
            } else {
                jsast::string(file)
            }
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
    /// unambiguous `Location` struct. Cached per lowered function in [`super::EmitState`].
    fn location_field_keys(&mut self) -> Res<(String, bool, String, String)> {
        let env = &self.env;
        self.state
            .location_field_keys
            .get_or_insert_with(|| compute_location_field_keys(env))
            .clone()
    }
}

fn is_core_location_path(name: &str) -> bool {
    matches!(
        name,
        "core::panic::location::Location" | "core::panic::Location"
    ) || name.starts_with("core::panic::location::Location<")
        || name.starts_with("core::panic::Location<")
}

/// Checks in O(log |items|) whether `crate_id` belongs to Rust's `core` crate via `ItemId`'s
/// `crate_id`-prefixed ordering in `ItemIndex` (`driver::item_index` sets `is_core` per crate).
fn crate_is_core(items: &super::host::ItemIndex, crate_id: u64) -> bool {
    let lo = mires_object::jir::semantic::ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash: 0,
        },
        instantiation: 0,
    };
    let hi = mires_object::jir::semantic::ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash: u64::MAX,
        },
        instantiation: u128::MAX,
    };
    items
        .range(lo..=hi)
        .next()
        .is_some_and(|(_, entry)| entry.is_core)
}

/// Fast path for programs linked against `core`: scans only `struct Location` descriptors with
/// `>= 3` fields (matching `core::panic::Location` via qualified path or O(log N) `crate_is_core`
/// lookup), avoiding `pointee_of`/`is_int` on all other structs and eliminating per-function
/// linear scans over `env.func` and the whole-program `ItemIndex`.
fn try_unique_core_location_keys(
    env: &super::LowerEnv<'_>,
) -> Res<Option<(String, bool, String, String)>> {
    let types = env.table;
    let interns = env.interns;
    let mut found: Option<(String, bool, String, String)> = None;
    for descriptor in types.iter() {
        let TypeKind::Adt {
            def,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &descriptor.kind
        else {
            continue;
        };
        if fields.len() < 3 {
            continue;
        }
        let is_named_location = interns.str(*name) == Some("Location");
        let is_core_path = descriptor
            .name
            .and_then(|id| interns.str(id))
            .is_some_and(is_core_location_path);
        if !is_core_path && !(is_named_location && crate_is_core(env.plans.items, def.crate_id)) {
            continue;
        }
        let is_int = |ty: TypeId| {
            types.int_info(ty).is_some()
                || matches!(
                    types.get(types.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                )
        };
        let f0 = mires_object::jir::types::FieldIdx(0);
        let f1 = mires_object::jir::types::FieldIdx(1);
        let f2 = mires_object::jir::types::FieldIdx(2);
        if !(is_int(fields[f1].ty) && is_int(fields[f2].ty)) {
            continue;
        }
        if !value::pointee_of(types, fields[f0].ty)
            .is_some_and(|pointee| value::is_str(types, pointee))
        {
            continue;
        }
        let key_name = |key: FieldKey| -> Res<Option<String>> {
            match key {
                FieldKey::Name(id) => Ok(interns.str(id).map(str::to_owned)),
                FieldKey::Index(index) => Ok(Some(format!("_{index}"))),
                FieldKey::Transparent => Err(decline(
                    OpClass::Constant,
                    "a named field of a zero-sized aggregate has no key in the type table",
                )),
            }
        };
        let file_is_mut_str = value::is_mut_str_ptr(types, fields[f0].ty);
        if let (Some(k0), Some(k1), Some(k2)) = (
            key_name(fields[f0].key)?,
            key_name(fields[f1].key)?,
            key_name(fields[f2].key)?,
        ) {
            let keys = (k0, file_is_mut_str, k1, k2);
            match &found {
                None => found = Some(keys),
                Some(prev) if *prev == keys => {}
                Some(_) => return Ok(None),
            }
        }
    }
    Ok(found)
}

fn compute_location_field_keys(env: &super::LowerEnv<'_>) -> Res<(String, bool, String, String)> {
    if let Some(keys) = try_unique_core_location_keys(env)? {
        return Ok(keys);
    }
    let candidates = collect_location_candidates(env.table, env.interns, true)?;
    if candidates.is_empty() {
        return Err(decline(
            OpClass::Constant,
            "a caller location is needed, but the type table describes no `Location` struct",
        ));
    }
    // When every candidate struct in the type table agrees on field keys (the common case),
    // every filter tier in `select_location_field_keys` resolves to that unique tuple without
    // scanning the body or the whole-program `ItemIndex`.
    if let Some(keys) = unanimous_location_keys(candidates.iter()) {
        return Ok(keys);
    }

    let mut exact_tys = BTreeSet::new();
    let mut std_core_crates = BTreeSet::new();
    for block in &env.func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                mires_jir_ssa::repr::OpKind::Intrinsic { name, .. }
                    if env.interns.str(*name) == Some("caller_location") =>
                {
                    if let Some(res_val) = op.result {
                        if let Some(info) = env.func.values.get(res_val) {
                            let loc_ty = value::pointee_of(env.table, info.ty).unwrap_or(info.ty);
                            exact_tys.insert(env.table.peeled(loc_ty));
                        }
                    }
                }
                mires_jir_ssa::repr::OpKind::Call {
                    callee: mires_jir_ssa::repr::RCallee::Direct { item, .. },
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if std_op.is_str()
                    || matches!(
                        std_op,
                        mires_object::jir::semantic::StandardOperation::SliceSwap
                    ) =>
                {
                    std_core_crates.insert(item.definition.crate_id);
                }
                _ => {}
            }
        }
    }
    if !exact_tys.is_empty() {
        if let Some(keys) = unanimous_location_keys(
            candidates
                .iter()
                .filter(|cand| exact_tys.contains(&env.table.peeled(cand.ty_id))),
        ) {
            return Ok(keys);
        }
    }

    let mut global_loc_defs = BTreeSet::new();
    let mut named_core_crates = BTreeSet::new();
    for (item_id, entry) in env.plans.items {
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
                    mires_object::jir::semantic::StandardOperation::SliceSwap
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
    match select_location_field_keys(
        env.table,
        &candidates,
        &exact_tys,
        &global_loc_defs,
        &core_crate_ids,
        Some(env.func.item.definition.crate_id),
    ) {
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

fn unanimous_location_keys<'a, 'b: 'a>(
    mut iter: impl Iterator<Item = &'a LocationCandidate<'b>>,
) -> Option<(String, bool, String, String)> {
    let first = iter.next()?;
    if iter.all(|other| other.keys == first.keys) {
        Some(first.keys.clone())
    } else {
        None
    }
}

fn collect_location_candidates<'a>(
    types: &'a TypeTable,
    interns: &'a Interns,
    decline_on_transparent: bool,
) -> Res<Vec<LocationCandidate<'a>>> {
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

    let mut candidates: Vec<LocationCandidate<'a>> = Vec::new();
    for descriptor in types.iter() {
        let TypeKind::Adt {
            def,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &descriptor.kind
        else {
            continue;
        };
        if fields.len() < 3 {
            continue;
        }
        let f0 = mires_object::jir::types::FieldIdx(0);
        let f1 = mires_object::jir::types::FieldIdx(1);
        let f2 = mires_object::jir::types::FieldIdx(2);
        // Check cheap integer fields (`line`, `col`) before calling `pointee_of` (`ptr_info`).
        if !(is_int(fields[f1].ty) && is_int(fields[f2].ty)) {
            continue;
        }
        let file_points_at_str = value::pointee_of(types, fields[f0].ty)
            .is_some_and(|pointee| value::is_str(types, pointee));
        if !file_points_at_str {
            continue;
        }
        let file_is_mut_str = value::is_mut_str_ptr(types, fields[f0].ty);
        if let (Some(k0), Some(k1), Some(k2)) = (
            key_name(fields[f0].key)?,
            key_name(fields[f1].key)?,
            key_name(fields[f2].key)?,
        ) {
            candidates.push(LocationCandidate {
                ty_id: descriptor.id,
                def: *def,
                desc_name: descriptor.name.and_then(|id| interns.str(id)),
                variant_name: super::require_interned_str(
                    interns,
                    *name,
                    OpClass::Constant,
                    "location struct name",
                )?,
                keys: (k0, file_is_mut_str, k1, k2),
            });
        }
    }
    Ok(candidates)
}

fn select_location_field_keys(
    types: &TypeTable,
    candidates: &[LocationCandidate<'_>],
    exact_tys: &BTreeSet<TypeId>,
    global_loc_defs: &BTreeSet<DefinitionId>,
    core_crate_ids: &BTreeSet<u64>,
    exclude_same_crate: Option<u64>,
) -> LocationKeysOutcome {
    if candidates.is_empty() {
        return LocationKeysOutcome::Missing;
    }

    if !exact_tys.is_empty() {
        if let Some(keys) = unanimous_location_keys(
            candidates
                .iter()
                .filter(|cand| exact_tys.contains(&types.peeled(cand.ty_id))),
        ) {
            return LocationKeysOutcome::Found(keys);
        }
    }

    if !global_loc_defs.is_empty() {
        if let Some(keys) = unanimous_location_keys(
            candidates
                .iter()
                .filter(|cand| global_loc_defs.contains(&cand.def)),
        ) {
            return LocationKeysOutcome::Found(keys);
        }
    }

    if let Some(keys) = unanimous_location_keys(
        candidates
            .iter()
            .filter(|cand| cand.desc_name.is_some_and(is_core_location_path)),
    ) {
        return LocationKeysOutcome::Found(keys);
    }

    if !core_crate_ids.is_empty() {
        if let Some(keys) = unanimous_location_keys(candidates.iter().filter(|cand| {
            cand.variant_name == "Location" && core_crate_ids.contains(&cand.def.crate_id)
        })) {
            return LocationKeysOutcome::Found(keys);
        }
    }

    let named: Vec<&LocationCandidate<'_>> = candidates
        .iter()
        .filter(|cand| cand.variant_name == "Location")
        .collect();
    if let Some(keys) = unanimous_location_keys(named.iter().copied()) {
        return LocationKeysOutcome::Found(keys);
    }

    if let Some(own_crate) = exclude_same_crate {
        if named.len() > 1 && named.iter().any(|cand| cand.def.crate_id == own_crate) {
            if let Some(keys) = unanimous_location_keys(
                named
                    .iter()
                    .copied()
                    .filter(|cand| cand.def.crate_id != own_crate),
            ) {
                return LocationKeysOutcome::Found(keys);
            }
        }
    }

    if let Some(keys) = unanimous_location_keys(candidates.iter()) {
        return LocationKeysOutcome::Found(keys);
    }

    LocationKeysOutcome::Ambiguous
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
    let candidates = collect_location_candidates(types, interns, decline_on_transparent)?;
    Ok(select_location_field_keys(
        types,
        &candidates,
        exact_tys,
        global_loc_defs,
        core_crate_ids,
        exclude_same_crate,
    ))
}

fn pod_flat_bytes_expr(bytes: &[u8], elem: crate::plan::pod_flat::PodFlatElem) -> Expr {
    let ctor = jsast::id(elem.ta_ctor());
    if bytes.iter().all(|&b| b == 0) {
        return jsast::new(ctor, vec![jsast::num(bytes.len() as f64)]);
    }
    let items = bytes
        .iter()
        .map(|&b| {
            if elem.signed() {
                jsast::num(f64::from(b as i8))
            } else {
                jsast::num(f64::from(b))
            }
        })
        .collect();
    jsast::new(ctor, vec![jsast::array(items)])
}

fn pod_flat_scalar_expr(bits: u128, layout: &crate::plan::pod_flat::PodFlatLayout) -> Res<Expr> {
    if layout.len > 16 {
        return Err(decline(
            OpClass::Constant,
            "scalar constant for PodFlat type wider than 16 bytes",
        ));
    }
    let len = layout.len as usize;
    if bits == 0 {
        return Ok(jsast::new(
            jsast::id(layout.elem.ta_ctor()),
            vec![jsast::num(len as f64)],
        ));
    }
    let mut bytes = Vec::with_capacity(len);
    for i in 0..len {
        bytes.push(((bits >> (8 * i)) & 0xFF) as u8);
    }
    Ok(pod_flat_bytes_expr(&bytes, layout.elem))
}

fn fill_pod_flat_zeros(out: &mut [Option<u8>], base_off: usize, len: usize) -> Res<()> {
    let end = base_off
        .checked_add(len)
        .ok_or_else(|| decline(OpClass::Constant, "PodFlat zero-fill range overflow"))?;
    let dst = out
        .get_mut(base_off..end)
        .ok_or_else(|| decline(OpClass::Constant, "PodFlat zero-fill out of bounds"))?;
    dst.fill(Some(0));
    Ok(())
}

fn unpack_pod_flat_scalar_into(
    bits: u128,
    out: &mut [Option<u8>],
    base_off: usize,
    len: usize,
) -> Res<()> {
    if len > 16 {
        return Err(decline(
            OpClass::Constant,
            "scalar constant inside PodFlat wider than 16 bytes",
        ));
    }
    let end = base_off
        .checked_add(len)
        .ok_or_else(|| decline(OpClass::Constant, "PodFlat scalar range overflow"))?;
    let dst = out
        .get_mut(base_off..end)
        .ok_or_else(|| decline(OpClass::Constant, "PodFlat scalar out of bounds"))?;
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = Some(((bits >> (8 * i)) & 0xFF) as u8);
    }
    Ok(())
}

/// Returns `new Int32Array(2 * N)` for an all-zero or uninitialized committed `FlatI64Array`.
pub(super) fn flat_i64_array_zero_expr(
    info: crate::plan::flat_i64_array::FlatI64ArrayInfo,
) -> Expr {
    jsast::new(
        jsast::id("Int32Array"),
        vec![jsast::num((info.len * 2) as f64)],
    )
}

/// Lowers a `ConstTree` (`Aggregate`, `Slice`, `Unit`, or length-1 `Scalar`) of a committed
/// `FlatI64Array` into `new Int32Array([lo0, hi0, ...])` or `new Int32Array(2 * N)` when all-zero.
pub(super) fn flat_i64_array_const_expr(
    info: crate::plan::flat_i64_array::FlatI64ArrayInfo,
    tree: &ConstTree,
    table: &TypeTable,
) -> Option<Expr> {
    let values = crate::plan::flat_i64_array::extract_const_i64_array_bits(info, tree, table)?;
    if values.iter().all(|&bits| bits == 0) {
        return Some(flat_i64_array_zero_expr(info));
    }
    let mut lanes = Vec::with_capacity(values.len() * 2);
    for bits in values {
        let (lo, hi) = super::i64_pair::I64PairExpr::literal(u128::from(bits)).into_pair();
        lanes.push(lo);
        lanes.push(hi);
    }
    Some(jsast::new(
        jsast::id("Int32Array"),
        vec![jsast::array(lanes)],
    ))
}

fn is_pure_byte_typed_array_new(expr: &Expr, allow_bigint: bool) -> bool {
    let Expr::New(callee, args) = expr else {
        return false;
    };
    if !matches!(
        callee.as_ref(),
        Expr::Ident(name) if matches!(name.as_str(), "Uint8Array" | "Int8Array" | "Int32Array")
    ) {
        return false;
    }
    match args.as_slice() {
        [arg] => arg.as_value().is_some_and(|a| match a {
            Expr::Num(_) => true,
            Expr::Array(elems) => elems.iter().all(|e| {
                e.as_value()
                    .is_some_and(|e| expr_hoistable_const_ref(e, allow_bigint))
            }),
            _ => false,
        }),
        _ => false,
    }
}

fn is_nonempty_byte_typed_array_new(expr: &Expr) -> bool {
    let Expr::New(callee, args) = expr else {
        return false;
    };
    if !matches!(
        callee.as_ref(),
        Expr::Ident(name) if matches!(name.as_str(), "Uint8Array" | "Int8Array" | "Int32Array")
    ) {
        return false;
    }
    match args.as_slice() {
        [arg] => arg.as_value().is_some_and(|a| match a {
            Expr::Num(n) => *n > 0.0,
            Expr::Array(elems) => !elems.is_empty(),
            _ => false,
        }),
        _ => false,
    }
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
            GlobalReference::Function(_) | GlobalReference::Type(_)
        ),
        ConstTree::StaticField { .. } | ConstTree::StaticSlice { .. } => false,
        ConstTree::Aggregate(fields)
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields.iter().all(const_tree_pure_for_hoist),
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
        Expr::Array(elems) => elems.iter().all(|e| {
            e.as_value()
                .is_some_and(|e| expr_hoistable_const_ref(e, allow_bigint))
        }),
        Expr::Arrow(_, jsast::ArrowBody::Expr(body)) => {
            expr_hoistable_const_ref(body, allow_bigint)
        }
        Expr::Call(callee, args) => {
            matches!(callee.as_ref(), Expr::Ident(name) if name != "BigInt")
                && args.iter().all(|a| {
                    a.as_value()
                        .is_some_and(|a| expr_hoistable_const_ref(a, allow_bigint))
                })
        }
        Expr::New(_, _) if is_pure_byte_typed_array_new(expr, allow_bigint) => true,
        _ => false,
    }
}

/// The tag key, re-exported for the constant tests.
#[expect(dead_code, reason = "re-exported for constant lowering tests")]
pub const TAG_KEY: &str = TAG;

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};
    use mires_object::jir::ItemId;
    use mires_object::opts::Opts;

    use super::*;
    use crate::lower::js::host;
    use crate::lower::plan::Plan;

    fn mk_desc(
        id: TypeId,
        kind: TypeKind,
        layout: LayoutFacts,
        is_indirect: bool,
        int: Option<IntFacts>,
    ) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
                is_freeze: false,
            },
        }
    }

    struct SliceFixtureTypes {
        unit: TypeId,
        ref_slice_pair: TypeId,
        mut_slice_pair: TypeId,
        raw_mut_slice_pair: TypeId,
        ref_slice_named: TypeId,
        ref_slice_pair_ref: TypeId,
    }

    fn build_slice_fixture_interns() -> (Interns, SliceFixtureTypes) {
        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_pair = TypeId(3);
        let t_slice_pair = TypeId(4);
        let t_ref_slice_pair = TypeId(5);
        let t_mut_slice_pair = TypeId(6);
        let t_raw_mut_slice_pair = TypeId(7);
        let t_str = TypeId(8);
        let t_ref_str = TypeId(9);
        let t_named_entry = TypeId(10);
        let t_slice_named = TypeId(11);
        let t_ref_slice_named = TypeId(12);
        let t_ref_u32 = TypeId(13);
        let t_pair_with_ref = TypeId(14);
        let t_slice_pair_ref = TypeId(15);
        let t_ref_slice_pair_ref = TypeId(16);

        let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
        let unsized_ = |al: u64| LayoutFacts::unsized_layout(0, NonZeroU64::new(al).unwrap());
        let ref_to = |pointee: TypeId, mutable: bool| TypeKind::Reference { pointee, mutable };

        let u32_int = Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        let defs = [
            (
                t_unit,
                TypeKind::Tuple(Vec::new()),
                sized(0, 1),
                false,
                None,
            ),
            (
                t_u32,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                sized(4, 4),
                false,
                u32_int,
            ),
            (
                t_pair,
                TypeKind::Tuple(vec![t_u32, t_u32]),
                sized(8, 4),
                true,
                None,
            ),
            (
                t_slice_pair,
                TypeKind::Slice(t_pair),
                unsized_(4),
                true,
                None,
            ),
            (
                t_ref_slice_pair,
                ref_to(t_slice_pair, false),
                sized(8, 4),
                false,
                None,
            ),
            (
                t_mut_slice_pair,
                ref_to(t_slice_pair, true),
                sized(8, 4),
                false,
                None,
            ),
            (
                t_raw_mut_slice_pair,
                TypeKind::RawPointer {
                    pointee: t_slice_pair,
                    mutable: true,
                },
                sized(8, 4),
                false,
                None,
            ),
            (t_str, TypeKind::Str, unsized_(1), true, None),
            (t_ref_str, ref_to(t_str, false), sized(8, 4), false, None),
            (
                t_named_entry,
                TypeKind::Tuple(vec![t_ref_str, t_ref_slice_pair]),
                sized(16, 4),
                true,
                None,
            ),
            (
                t_slice_named,
                TypeKind::Slice(t_named_entry),
                unsized_(4),
                true,
                None,
            ),
            (
                t_ref_slice_named,
                ref_to(t_slice_named, false),
                sized(8, 4),
                false,
                None,
            ),
            (t_ref_u32, ref_to(t_u32, false), sized(4, 4), false, None),
            (
                t_pair_with_ref,
                TypeKind::Tuple(vec![t_ref_u32, t_u32]),
                sized(8, 4),
                true,
                None,
            ),
            (
                t_slice_pair_ref,
                TypeKind::Slice(t_pair_with_ref),
                unsized_(4),
                true,
                None,
            ),
            (
                t_ref_slice_pair_ref,
                ref_to(t_slice_pair_ref, false),
                sized(8, 4),
                false,
                None,
            ),
        ];
        for (id, kind, layout, is_indirect, int) in defs {
            interns.intern_type(mk_desc(id, kind, layout, is_indirect, int));
        }
        (
            interns,
            SliceFixtureTypes {
                unit: t_unit,
                ref_slice_pair: t_ref_slice_pair,
                mut_slice_pair: t_mut_slice_pair,
                raw_mut_slice_pair: t_raw_mut_slice_pair,
                ref_slice_named: t_ref_slice_named,
                ref_slice_pair_ref: t_ref_slice_pair_ref,
            },
        )
    }

    #[test]
    fn hoists_immutable_indirect_element_slices_and_rejects_mutable_empty_and_impure() {
        let (mut interns, tys) = build_slice_fixture_interns();
        let label_id = interns.intern_str("Greek");
        let static_link = interns.intern_str("STATIC_CELL");
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let func = Func {
            item: item_id,
            sig: Signature {
                arguments: Vec::new(),
                result: tys.unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
            cells: IndexVec::new(),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let mut items = host::ItemIndex::new();
        items.insert(
            item_id,
            host::ItemEntry {
                name: "test_fn".to_owned(),
                params: Some(0),
                result: Some(tys.unit),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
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

        let pairs = ConstTree::Slice(vec![
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 65,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 90,
                    width: mires_object::jir::types::IntWidth::W32,
                },
            ]),
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 97,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 122,
                    width: mires_object::jir::types::IntWidth::W32,
                },
            ]),
        ]);

        // 1. Immutable `&'static [(u32, u32)]` hoists its backing array to a shared `$cr$h*` const.
        let immut_expr = cx.const_expr(&pairs, tys.ref_slice_pair).unwrap();
        let immut_js = jsast::expr_to_string(&immut_expr);
        assert!(
            immut_js.starts_with("{ $b: $cr$h") && immut_js.ends_with(", $o: 0, $l: 2 }"),
            "immutable indirect slice must hoist backing array: {immut_js}"
        );
        // Repeated use produces the exact same hoisted `$cr$h*` binding.
        let immut_expr_2 = cx.const_expr(&pairs, tys.ref_slice_pair).unwrap();
        assert_eq!(jsast::expr_to_string(&immut_expr_2), immut_js);
        assert_eq!(cx.state.hoisted_consts.len(), 1);
        let hoisted_pairs_val =
            jsast::expr_to_string(cx.state.hoisted_consts.values().next().unwrap());
        assert_eq!(hoisted_pairs_val, "[[65, 90], [97, 122]]");

        // 2. Nested `&'static [(&str, &[(u32, u32)])]` hoists both inner and outer backing arrays.
        let nested = ConstTree::Slice(vec![ConstTree::Aggregate(vec![
            ConstTree::Str(label_id),
            pairs.clone(),
        ])]);
        let nested_expr = cx.const_expr(&nested, tys.ref_slice_named).unwrap();
        let nested_js = jsast::expr_to_string(&nested_expr);
        assert!(
            nested_js.starts_with("{ $b: $cr$h") && nested_js.ends_with(", $o: 0, $l: 1 }"),
            "nested immutable indirect slice must hoist: {nested_js}"
        );
        assert_eq!(
            cx.state.hoisted_consts.len(),
            2,
            "expected inner + outer hoisted consts"
        );

        let before_neg = cx.state.hoisted_consts.len();

        // 3. Mutable `&mut [(u32, u32)]` and `*mut [(u32, u32)]` MUST NOT hoist.
        let mut_expr = cx.const_expr(&pairs, tys.mut_slice_pair).unwrap();
        let mut_js = jsast::expr_to_string(&mut_expr);
        assert_eq!(mut_js, "{ $b: [[65, 90], [97, 122]], $o: 0, $l: 2 }");
        let raw_mut_expr = cx.const_expr(&pairs, tys.raw_mut_slice_pair).unwrap();
        let raw_mut_js = jsast::expr_to_string(&raw_mut_expr);
        assert_eq!(raw_mut_js, "{ $b: [[65, 90], [97, 122]], $o: 0, $l: 2 }");

        // 4. Empty `&[(u32, u32)]` MUST NOT hoist.
        let empty_expr = cx
            .const_expr(&ConstTree::Slice(Vec::new()), tys.ref_slice_pair)
            .unwrap();
        assert_eq!(
            jsast::expr_to_string(&empty_expr),
            "{ $b: [], $o: 0, $l: 0 }"
        );

        // 5. Slice referencing a `static` MUST NOT hoist (`const_tree_pure_for_hoist == false`).
        let static_ref_slice = ConstTree::Slice(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: item_id.definition,
                    link_name: static_link,
                }),
                offset: 0,
            },
            ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ])]);
        let static_expr = cx
            .const_expr(&static_ref_slice, tys.ref_slice_pair_ref)
            .unwrap();
        let static_js = jsast::expr_to_string(&static_expr);
        assert!(
            static_js.contains("STATIC_CELL") && !static_js.contains("$cr$h"),
            "slice referencing static must NOT hoist: {static_js}"
        );
        assert_eq!(
            cx.state.hoisted_consts.len(),
            before_neg,
            "mutable, empty, and static-referencing slices must not add hoisted consts"
        );
    }

    #[test]
    fn memory_slot_tags_proven_u8_slices_distinct_from_u32_slices() {
        let (mut interns, tys) = build_slice_fixture_interns();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, NonZeroU64::new(a).unwrap());
        let unsized_ = |a: u64| LayoutFacts::unsized_layout(0, NonZeroU64::new(a).unwrap());
        let ref_to = |pointee: TypeId| TypeKind::Reference {
            pointee,
            mutable: false,
        };
        let t_u8 = TypeId(101);
        let t_slice_u8 = TypeId(102);
        let t_ref_slice_u8 = TypeId(103);
        let t_u32 = TypeId(2);
        let t_slice_u32 = TypeId(104);
        let t_ref_slice_u32 = TypeId(105);
        interns.intern_type(mk_desc(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            sized(1, 1),
            false,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
        ));
        interns.intern_type(mk_desc(
            t_slice_u8,
            TypeKind::Slice(t_u8),
            unsized_(1),
            true,
            None,
        ));
        interns.intern_type(mk_desc(
            t_ref_slice_u8,
            ref_to(t_slice_u8),
            sized(8, 4),
            false,
            None,
        ));
        interns.intern_type(mk_desc(
            t_slice_u32,
            TypeKind::Slice(t_u32),
            unsized_(4),
            true,
            None,
        ));
        interns.intern_type(mk_desc(
            t_ref_slice_u32,
            ref_to(t_slice_u32),
            sized(8, 4),
            false,
            None,
        ));

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 1,
        };
        let func = Func {
            item: item_id,
            sig: Signature {
                arguments: Vec::new(),
                result: tys.unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
            cells: IndexVec::new(),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let mut items = host::ItemIndex::new();
        items.insert(
            item_id,
            host::ItemEntry {
                name: "test_fn".to_owned(),
                params: Some(0),
                result: Some(tys.unit),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let t_i8 = TypeId(106);
        let t_slice_i8 = TypeId(107);
        let t_ref_slice_i8 = TypeId(108);
        interns.intern_type(mk_desc(
            t_i8,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            sized(1, 1),
            false,
            Some(IntFacts {
                signed: true,
                width: IntWidth::W8,
            }),
        ));
        interns.intern_type(mk_desc(
            t_slice_i8,
            TypeKind::Slice(t_i8),
            unsized_(1),
            true,
            None,
        ));
        interns.intern_type(mk_desc(
            t_ref_slice_i8,
            ref_to(t_slice_i8),
            sized(8, 4),
            false,
            None,
        ));

        let _plans_2 = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        let bytes_tree = ConstTree::Slice(vec![
            ConstTree::Scalar {
                bits: 65,
                width: mires_object::jir::types::IntWidth::W8,
            },
            ConstTree::Scalar {
                bits: 66,
                width: mires_object::jir::types::IntWidth::W8,
            },
        ]);
        let u32s_tree = ConstTree::Slice(vec![
            ConstTree::Scalar {
                bits: 65,
                width: mires_object::jir::types::IntWidth::W32,
            },
            ConstTree::Scalar {
                bits: 66,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ]);
        let neg_i8_tree = ConstTree::Slice(vec![
            ConstTree::Scalar {
                bits: 255,
                width: mires_object::jir::types::IntWidth::W8,
            },
            ConstTree::Scalar {
                bits: 66,
                width: mires_object::jir::types::IntWidth::W8,
            },
        ]);
        let u8_js = jsast::expr_to_string(&cx.const_expr(&bytes_tree, t_ref_slice_u8).unwrap());
        let i8_ascii_js =
            jsast::expr_to_string(&cx.const_expr(&bytes_tree, t_ref_slice_i8).unwrap());
        let i8_neg_js =
            jsast::expr_to_string(&cx.const_expr(&neg_i8_tree, t_ref_slice_i8).unwrap());
        let u32_js = jsast::expr_to_string(&cx.const_expr(&u32s_tree, t_ref_slice_u32).unwrap());
        assert!(
            u8_js.starts_with(&format!("{{ $b: {U8_MEMORY_SLOT_PREFIX}")),
            "expected u8 slice backing array to carry `$msb$h` prefix: {u8_js}"
        );
        assert_eq!(
            i8_ascii_js, u8_js,
            "non-negative i8 slice must share the same `$msb$h` backing array as identical u8 bytes"
        );
        assert!(
            i8_neg_js.starts_with("{ $b: $ms$h"),
            "negative i8 slice must keep `$ms$h` prefix: {i8_neg_js}"
        );
        assert!(
            u32_js.starts_with("{ $b: $ms$h"),
            "expected u32 slice backing array to keep `$ms$h` prefix: {u32_js}"
        );
    }

    fn build_pod_flat_const_fixture() -> (
        Interns,
        SliceFixtureTypes,
        crate::plan::pod_flat::PodFlatPlan,
    ) {
        use std::collections::BTreeMap;

        use mires_object::jir::types::FieldDescriptor;

        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

        let (mut interns, tys) = build_slice_fixture_interns();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, NonZeroU64::new(a).unwrap());
        let u8_ty = TypeId(201);
        let i8_ty = TypeId(202);
        let arr2_u8 = TypeId(203);
        let leaf_odd = TypeId(204);
        let nested_flat = TypeId(205);
        let ref_nested_flat = TypeId(206);
        let i8_flat = TypeId(207);

        let k_p1 = interns.intern_str("parent1");
        let k_p2 = interns.intern_str("parent2");
        let k_data = interns.intern_str("data");
        let k_arr = interns.intern_str("arr");
        let k_zst = interns.intern_str("zst");
        let n_leaf = interns.intern_str("OddLeaf");
        let n_nested = interns.intern_str("NestedFlat");
        let n_i8 = interns.intern_str("SignedFlat");

        interns.intern_type(mk_desc(
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            sized(1, 1),
            false,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
        ));
        interns.intern_type(mk_desc(
            i8_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            sized(1, 1),
            false,
            Some(IntFacts {
                signed: true,
                width: IntWidth::W8,
            }),
        ));
        interns.intern_type(mk_desc(
            arr2_u8,
            TypeKind::Array {
                element: u8_ty,
                length: 2,
            },
            sized(2, 1),
            true,
            None,
        ));
        interns.intern_type(mk_desc(
            leaf_odd,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_leaf,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_p1),
                            ty: tys.unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_data),
                            ty: u8_ty,
                            offset: 0,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            sized(1, 1),
            true,
            None,
        ));
        // Deliberately store declaration fields out of offset order to verify offset flattening!
        interns.intern_type(mk_desc(
            nested_flat,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_nested,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_p2),
                            ty: u8_ty,
                            offset: 3,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_arr),
                            ty: arr2_u8,
                            offset: 1,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_zst),
                            ty: tys.unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_p1),
                            ty: leaf_odd,
                            offset: 0,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            sized(4, 1),
            true,
            None,
        ));
        interns.intern_type(mk_desc(
            ref_nested_flat,
            TypeKind::Reference {
                pointee: nested_flat,
                mutable: false,
            },
            sized(4, 4),
            false,
            None,
        ));
        interns.intern_type(mk_desc(
            i8_flat,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: n_i8,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_p1),
                            ty: i8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_p2),
                            ty: i8_ty,
                            offset: 1,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            sized(2, 1),
            true,
            None,
        ));

        let mut layouts = BTreeMap::new();
        layouts.insert(
            leaf_odd,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 1,
                depth: 1,
                fields: vec![
                    PodFlatFieldKind::Zst,
                    PodFlatFieldKind::ByteLeaf { offset: 0 },
                ],
                nested_pod_flat: Vec::new(),
            },
        );
        layouts.insert(
            nested_flat,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 2,
                fields: vec![
                    PodFlatFieldKind::ByteLeaf { offset: 3 },
                    PodFlatFieldKind::SubBytes {
                        offset: 1,
                        len: 2,
                        ty: arr2_u8,
                    },
                    PodFlatFieldKind::Zst,
                    PodFlatFieldKind::SubBytes {
                        offset: 0,
                        len: 1,
                        ty: leaf_odd,
                    },
                ],
                nested_pod_flat: vec![leaf_odd],
            },
        );
        layouts.insert(
            i8_flat,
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
        (interns, tys, PodFlatPlan::from_layouts(layouts))
    }

    #[test]
    fn pod_flat_flattens_nested_aggregates_scalars_and_hoists_immutable_refs() {
        let (interns, tys, pf) = build_pod_flat_const_fixture();
        let leaf_odd = TypeId(204);
        let nested_flat = TypeId(205);
        let ref_nested_flat = TypeId(206);
        let i8_flat = TypeId(207);

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 1,
        };
        let func = Func {
            item: item_id,
            sig: Signature {
                arguments: Vec::new(),
                result: tys.unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
            cells: IndexVec::new(),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_pf"), None);
        let mut items = host::ItemIndex::new();
        items.insert(
            item_id,
            host::ItemEntry {
                name: "test_pf".to_owned(),
                params: Some(0),
                result: Some(tys.unit),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let _plans_3 = crate::lower::WholeProgramPlans {
            items: &items,
            pod_flat: Some(&pf),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_3,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. Nested Aggregate flattens by offset (`leaf_odd` at 0, `arr2_u8` at 1..3, `p2` at 3).
        let nested_tree = ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 40,
                width: mires_object::jir::types::IntWidth::W8,
            },
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 20,
                    width: mires_object::jir::types::IntWidth::W8,
                },
                ConstTree::Scalar {
                    bits: 30,
                    width: mires_object::jir::types::IntWidth::W8,
                },
            ]),
            ConstTree::Unit,
            ConstTree::Scalar {
                bits: 10,
                width: mires_object::jir::types::IntWidth::W8,
            },
        ]);
        assert_eq!(
            jsast::expr_to_string(&cx.const_expr(&nested_tree, nested_flat).unwrap()),
            "new Uint8Array([10, 20, 30, 40])"
        );

        // 2. All-zero Aggregate compacts to `new Uint8Array(4)`.
        let zero_tree = ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W8,
            },
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                },
                ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                },
            ]),
            ConstTree::Unit,
            ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W8,
            },
        ]);
        assert_eq!(
            jsast::expr_to_string(&cx.const_expr(&zero_tree, nested_flat).unwrap()),
            "new Uint8Array(4)"
        );

        // 3. Scalar on 1-byte leaf struct and multi-byte signed struct unpacks LE bytes.
        assert_eq!(
            jsast::expr_to_string(
                &cx.const_expr(
                    &ConstTree::Scalar {
                        bits: 77,
                        width: mires_object::jir::types::IntWidth::W8
                    },
                    leaf_odd
                )
                .unwrap()
            ),
            "new Uint8Array([77])"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.const_expr(
                    &ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8
                    },
                    leaf_odd
                )
                .unwrap()
            ),
            "new Uint8Array(1)"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.const_expr(
                    &ConstTree::Scalar {
                        bits: 0x80ff,
                        width: mires_object::jir::types::IntWidth::W16
                    },
                    i8_flat
                )
                .unwrap()
            ),
            "new Int8Array([-1, -128])"
        );

        // 4. Unit (uninit) emits zeroed TypedArray.
        assert_eq!(
            jsast::expr_to_string(&cx.const_expr(&ConstTree::Unit, nested_flat).unwrap()),
            "new Uint8Array(4)"
        );

        // 5. Immutable `&'static NestedFlat` hoists to `$cr$h*`.
        let ref_expr = cx
            .const_expr(
                &ConstTree::Reference(Box::new(nested_tree)),
                ref_nested_flat,
            )
            .unwrap();
        let ref_js = jsast::expr_to_string(&ref_expr);
        assert!(
            ref_js.starts_with("$cr$h"),
            "immutable &'static PodFlat must hoist to $cr$h*: {ref_js}"
        );
        assert_eq!(
            jsast::expr_to_string(cx.state.hoisted_consts.values().next().unwrap()),
            "new Uint8Array([10, 20, 30, 40])"
        );
    }

    #[test]
    fn flat_i64_array_const_helpers_emit_interleaved_int32array_and_compact_zeros() {
        let mut interns = Interns::new();
        let u64_ty = TypeId(300);
        let i64_ty = TypeId(301);
        interns.intern_type(mk_desc(
            u64_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            false,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W64,
            }),
        ));
        interns.intern_type(mk_desc(
            i64_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W64,
            },
            LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            false,
            Some(IntFacts {
                signed: true,
                width: IntWidth::W64,
            }),
        ));

        let info2 = crate::plan::flat_i64_array::FlatI64ArrayInfo {
            len: 2,
            signed: false,
            elem_ty: u64_ty,
        };
        let tree = ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 0x6a09_e667_f3bc_c908,
                width: mires_object::jir::types::IntWidth::W64,
            },
            ConstTree::Scalar {
                bits: 0xffff_ffff_0000_0001,
                width: mires_object::jir::types::IntWidth::W64,
            },
        ]);
        let expr = flat_i64_array_const_expr(info2, &tree, &interns.types).expect("flat const");
        assert_eq!(
            jsast::expr_to_string(&expr),
            format!(
                "new Int32Array([{}, {}, 1, -1])",
                0xf3bc_c908u32 as i32, 0x6a09_e667u32 as i32
            )
        );
        assert!(expr_hoistable_const_ref(&expr, false));
        assert!(is_nonempty_byte_typed_array_new(&expr));

        let zero_tree = ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W64,
            },
            ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W64,
            },
        ]);
        let zero_expr =
            flat_i64_array_const_expr(info2, &zero_tree, &interns.types).expect("zero const");
        assert_eq!(jsast::expr_to_string(&zero_expr), "new Int32Array(4)");
        assert_eq!(
            jsast::expr_to_string(&flat_i64_array_zero_expr(info2)),
            "new Int32Array(4)"
        );

        let info1 = crate::plan::flat_i64_array::FlatI64ArrayInfo {
            len: 1,
            signed: true,
            elem_ty: i64_ty,
        };
        let neg_one = ConstTree::Scalar {
            bits: u128::from(u64::MAX),
            width: mires_object::jir::types::IntWidth::W64,
        };
        assert_eq!(
            jsast::expr_to_string(
                &flat_i64_array_const_expr(info1, &neg_one, &interns.types).expect("len 1 scalar")
            ),
            "new Int32Array([-1, -1])"
        );
        assert!(flat_i64_array_const_expr(info2, &ConstTree::Address(4), &interns.types).is_none());
    }

    #[expect(
        clippy::too_many_lines,
        reason = "unit test constructs AABB/Node/String fixtures and verifies FlatFields and NativeString constants"
    )]
    #[test]
    fn flat_fields_and_native_string_constants_respect_layout_and_string_capacity_observed() {
        use std::collections::BTreeMap;

        use crate::plan::flat_fields::{
            FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeaf, FlatLeafKind, FlatStep,
            FlatStructField, FlatStructLayout,
        };
        use mires_object::jir::types::{
            FieldDescriptor, FloatWidth, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
        };

        let mut interns = Interns::default();
        let f64_ty = TypeId(200);
        let u32_ty = TypeId(201);
        let arr2_ty = TypeId(202);
        let aabb_ty = TypeId(203);
        let node_ty = TypeId(204);
        let str_ty = TypeId(205);
        let unit_ty = TypeId(206);

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_id = interns.intern_str("id");
        let s_aabb = interns.intern_str("AABB");
        let s_node = interns.intern_str("Node");
        let s_string = interns.intern_str("String");
        let s_vec = interns.intern_str("vec");

        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_lower),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_upper),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_bbox),
                            ty: aabb_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: u32_ty,
                            offset: 32,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(node_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: Some(s_string),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_vec),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(str_ty)
            },
        });

        let mut ff_entries = BTreeMap::new();
        ff_entries.insert(
            arr2_ty,
            FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                len: 2,
                elem_ty: f64_ty,
                elem_kind: FlatLeafKind::DirectScalar,
                keys: vec!["_0".into(), "_1".into()],
            }),
        );
        ff_entries.insert(
            node_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatStruct {
                        prefix: "bbox".into(),
                        child_ty: aabb_ty,
                        child_is_flattened: true,
                        leaves: vec![
                            FlatLeaf {
                                suffix: "lower$0".into(),
                                full_key: "bbox$lower$0".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(0), FlatStep::ConstIndex(0)],
                            },
                            FlatLeaf {
                                suffix: "lower$1".into(),
                                full_key: "bbox$lower$1".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(0), FlatStep::ConstIndex(1)],
                            },
                            FlatLeaf {
                                suffix: "upper$0".into(),
                                full_key: "bbox$upper$0".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1), FlatStep::ConstIndex(0)],
                            },
                            FlatLeaf {
                                suffix: "upper$1".into(),
                                full_key: "bbox$upper$1".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1), FlatStep::ConstIndex(1)],
                            },
                        ],
                    },
                    FlatStructField::Direct {
                        key: "id".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 5,
            }),
        );
        let ff = FlatFieldsPlan::from_entries(ff_entries);

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
            cells: IndexVec::new(),
        };
        let plan = Plan::default();
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_ff_const"), None);

        let heap_no_cap = crate::analysis::heap::HeapPlan::test_unregistered()
            .with_string_capacity_observed(false);
        let plans_no_cap = crate::lower::WholeProgramPlans {
            heap: &heap_no_cap,
            flat_fields: Some(&ff),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_no_cap,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let f64_c = |v: f64| ConstTree::Scalar {
            bits: u128::from(v.to_bits()),
            width: mires_object::jir::types::IntWidth::W64,
        };
        let arr_tree = ConstTree::Aggregate(vec![f64_c(1.0), f64_c(2.0)]);
        assert_eq!(
            jsast::expr_to_string(&cx.const_expr(&arr_tree, arr2_ty).unwrap()),
            "{ _0: 1, _1: 2 }"
        );
        let node_tree = ConstTree::Aggregate(vec![
            ConstTree::Aggregate(vec![
                ConstTree::Aggregate(vec![f64_c(1.0), f64_c(2.0)]),
                ConstTree::Aggregate(vec![f64_c(3.0), f64_c(4.0)]),
            ]),
            ConstTree::Scalar {
                bits: 9,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ]);
        assert_eq!(
            jsast::expr_to_string(&cx.const_expr(&node_tree, node_ty).unwrap()),
            "{ bbox$lower$0: 1, bbox$lower$1: 2, bbox$upper$0: 3, bbox$upper$1: 4, id: 9 }"
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx.const_expr(&ConstTree::Aggregate(Vec::new()), str_ty)
                    .unwrap()
            ),
            r#"{ s: "" }"#
        );

        let heap_cap = crate::analysis::heap::HeapPlan::test_unregistered()
            .with_string_capacity_observed(true);
        let plans_cap = crate::lower::WholeProgramPlans {
            heap: &heap_cap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_cap = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans_cap,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(
                &cx_cap
                    .const_expr(&ConstTree::Aggregate(Vec::new()), str_ty)
                    .unwrap()
            ),
            r#"{ s: "", cap: 0 }"#
        );
    }
}
