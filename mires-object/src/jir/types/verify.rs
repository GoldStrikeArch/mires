//! Structural verification for [`TypeTable`] and its [`TypeDescriptor`] entries.

use std::collections::BTreeSet;

use super::super::verify::VerifyError;
use super::{
    AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, JsShape, TypeDescriptor, TypeId, TypeKind,
    TypeTable,
};

impl TypeTable {
    /// Checks the table's own invariants: unique ids consistent with the lookup index, every
    /// referenced type present, coroutine state saved-local indices in range, unique named field
    /// keys, consistent heap allocator metadata, and valid [`JsShape`] attachments.
    pub fn verify(&self) -> Result<(), VerifyError> {
        if self.base.by_id.len() != self.base.entries.len()
            || self.extra_by_id.len() != self.extra.len()
        {
            return Err(VerifyError::new(
                "type table index length does not match descriptor count",
            ));
        }
        let overrides = self.overrides.as_deref();
        match overrides {
            None => {
                if !self.override_bits.is_empty() {
                    return Err(VerifyError::new(
                        "type table override bitset is non-empty without overrides map",
                    ));
                }
            }
            Some(map) => {
                if map.is_empty() {
                    return Err(VerifyError::new(
                        "type table overrides map is empty but still allocated",
                    ));
                }
                if self.override_bits.len() != self.base.entries.len().div_ceil(64) {
                    return Err(VerifyError::new(
                        "type table override bitset length does not match base size",
                    ));
                }
            }
        }
        for (position, descriptor) in self.base.entries.iter().enumerate() {
            if self.base.by_id.get(&descriptor.id) != Some(&position) {
                return Err(VerifyError::new(format!(
                    "type table index for {:032x} does not match its position",
                    descriptor.id.0
                )));
            }
            if self.extra_by_id.contains_key(&descriptor.id) {
                return Err(VerifyError::new(format!(
                    "type table id {:032x} appears in both base and delta",
                    descriptor.id.0
                )));
            }
            let bit_set = self.has_override(position);
            let override_entry = overrides.and_then(|map| map.get(&position));
            if bit_set != override_entry.is_some() {
                return Err(VerifyError::new(format!(
                    "type table override bitset disagrees with overrides map at position {position}"
                )));
            }
            let effective = override_entry.unwrap_or(descriptor);
            if effective.id != descriptor.id {
                return Err(VerifyError::new(format!(
                    "type table override for {:032x} carries mismatched id {:032x}",
                    descriptor.id.0, effective.id.0
                )));
            }
            self.verify_descriptor(effective)?;
        }
        for (position, descriptor) in self.extra.iter().enumerate() {
            if self.extra_by_id.get(&descriptor.id) != Some(&position) {
                return Err(VerifyError::new(format!(
                    "type table delta index for {:032x} does not match its position",
                    descriptor.id.0
                )));
            }
            if self.base.by_id.contains_key(&descriptor.id) {
                return Err(VerifyError::new(format!(
                    "type table id {:032x} appears in both base and delta",
                    descriptor.id.0
                )));
            }
            self.verify_descriptor(descriptor)?;
        }
        if let Some(map) = overrides {
            if let Some(idx) = map
                .keys()
                .copied()
                .filter(|&idx| idx >= self.base.entries.len())
                .min()
            {
                return Err(VerifyError::new(format!(
                    "type table override index {idx} is out of range"
                )));
            }
        }
        if let Some(specs) = self.specialized_enum_reprs.as_deref() {
            if let Some(id) = specs.keys().copied().filter(|id| !self.contains(*id)).min() {
                return Err(VerifyError::missing_type(
                    id,
                    "specialized enum representation",
                ));
            }
        }
        Ok(())
    }

    fn verify_descriptor(&self, descriptor: &TypeDescriptor) -> Result<(), VerifyError> {
        let check = |id: TypeId| self.require(id, "type definition").map(|_| ());
        let check_fields =
            |fields: &[FieldDescriptor]| fields.iter().try_for_each(|field| check(field.ty));
        match &descriptor.kind {
            TypeKind::Tuple(elements) => elements.iter().try_for_each(|id| check(*id))?,
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            }
            | TypeKind::Pattern(element) => check(*element)?,
            TypeKind::Adt { args, kind, .. } => {
                args.iter().try_for_each(|id| check(*id))?;
                match kind {
                    AdtKind::Struct { fields, meta, .. } => {
                        check_fields(fields.as_slice())?;
                        check_unique_field_names(fields.as_slice(), "struct")?;
                        if let (Some(c_alloc), Some(b_alloc)) = (
                            meta.candidate.heap_allocator(),
                            meta.boundary_kind.heap_allocator(),
                        ) {
                            if c_alloc != b_alloc {
                                return Err(VerifyError::new(
                                    "late-IR struct candidate and boundary kind disagree on heap allocator",
                                ));
                            }
                        }
                    }
                    AdtKind::Union { fields, .. } => {
                        check_fields(fields.as_slice())?;
                    }
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        result_ok_variant,
                        ..
                    } => {
                        for variant in variants {
                            check_fields(variant.fields.as_slice())?;
                            check_unique_field_names(variant.fields.as_slice(), "enum variant")?;
                        }
                        if let Some(ok_idx) = *result_ok_variant {
                            if variants.get(ok_idx).is_none() {
                                return Err(VerifyError::new(
                                    "late-IR enum Result::Ok variant index is out of range",
                                ));
                            }
                        }
                        if let EnumTagLayout::Niche(niche) = tag_layout {
                            if variants.get(niche.untagged_variant).is_none() {
                                return Err(VerifyError::new(
                                    "late-IR enum niche untagged_variant index is out of range",
                                ));
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().try_for_each(|id| check(*id))?;
            }
            TypeKind::Coroutine(coro) => {
                coro.upvars.iter().try_for_each(|id| check(*id))?;
                coro.saved_locals
                    .iter()
                    .try_for_each(|saved| check(saved.ty))?;
                for state in &coro.states {
                    for &saved_id in state {
                        if coro.saved_locals.get(saved_id).is_none() {
                            return Err(VerifyError::new(
                                "late-IR coroutine state names a missing saved local",
                            ));
                        }
                    }
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
        check(descriptor.js.peeled)?;
        if let Some(inner) = descriptor.js.transparent {
            check(inner.ty)?;
        }
        match &descriptor.js.shape {
            JsShape::Plain | JsShape::Int(_) | JsShape::Pointer(_) | JsShape::Enum(_) => {}
            JsShape::UnsizedTail(tail) => check(tail.ty)?,
            JsShape::PositionalFields(fields) => {
                if matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                        ..
                    }
                ) {
                    return Err(VerifyError::new(
                        "late-IR struct or union descriptor must not duplicate fields in JsShape::PositionalFields",
                    ));
                }
                check_fields(fields.as_slice())?;
            }
            JsShape::Coroutine { upvar_fields } => {
                if !matches!(descriptor.kind, TypeKind::Coroutine(_)) {
                    return Err(VerifyError::new(
                        "late-IR non-coroutine descriptor must not attach JsShape::Coroutine",
                    ));
                }
                check_fields(upvar_fields.as_slice())?;
            }
        }
        Ok(())
    }
}

fn check_unique_field_names(fields: &[FieldDescriptor], context: &str) -> Result<(), VerifyError> {
    if fields.len() <= 1 {
        return Ok(());
    }
    if fields.len() <= 16 {
        for (i, field) in fields.iter().enumerate() {
            let FieldKey::Name(name) = field.key else {
                continue;
            };
            if fields[i + 1..]
                .iter()
                .any(|other| other.key == FieldKey::Name(name))
            {
                return Err(VerifyError::new(format!(
                    "late-IR {context} has duplicate field name StrId({})",
                    name.0
                )));
            }
        }
        return Ok(());
    }
    let mut seen = BTreeSet::new();
    for field in fields {
        if let FieldKey::Name(name) = field.key {
            if !seen.insert(name) {
                return Err(VerifyError::new(format!(
                    "late-IR {context} has duplicate field name StrId({})",
                    name.0
                )));
            }
        }
    }
    Ok(())
}
