//! Operator, cast, and constant evaluation shared by the two interpreters.

use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    AssertMessage, BinaryOp, CastKind, ConstTree, GlobalReference, TypeId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FloatWidth, TypeKind, TypeTable, VariantIdx, WireEnumRepr,
};

use super::heap::{field_count, pointee_type, Heap, HeapSlot};
use super::value::{FloatVal, IntRange, IntWidth, OpaqueKind, Value};
use super::{AssertKind, Trap};

/// The `(signed, width)` of an integer type, or of the discriminant type of a `Number` enum.
fn int_kind(ty: TypeId, table: &TypeTable) -> Option<(bool, IntWidth)> {
    if let Some(int) = table.int_facts(ty) {
        return Some((int.signed, int.width));
    }
    match table.enum_repr(ty) {
        Some(EnumRepr::Wire(WireEnumRepr::Number { width, signed })) => Some((signed, width)),
        _ => None,
    }
}

/// A scalar of type `ty` from raw bits.
pub fn scalar(bits: u128, ty: TypeId, table: &TypeTable) -> Result<Value, Trap> {
    let descriptor = table
        .get(ty)
        .ok_or(Trap::Malformed("scalar constant at an unknown type"))?;
    match &descriptor.kind {
        TypeKind::Bool => Ok(Value::Bool(bits != 0)),
        TypeKind::Char => char::from_u32(bits as u32)
            .map(Value::Char)
            .ok_or(Trap::Ub("invalid char constant")),
        TypeKind::Integer { signed, width } => Ok(Value::from_int(bits, *width, *signed)),
        TypeKind::Float(FloatWidth::F32) => Ok(Value::from_float(FloatVal::F32(f32::from_bits(
            bits as u32,
        )))),
        TypeKind::Float(FloatWidth::F64) => Ok(Value::from_float(FloatVal::F64(f64::from_bits(
            bits as u64,
        )))),
        TypeKind::Float(FloatWidth::F16 | FloatWidth::F128) => {
            Err(Trap::Unsupported("f16/f128 constant"))
        }
        TypeKind::Pattern(base) => scalar(bits, *base, table),
        TypeKind::Adt { kind, .. } => {
            if let Some(inner) = descriptor.js.transparent {
                let field = scalar(bits, inner.ty, table)?;
                let count = match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => fields.len(),
                    AdtKind::Enum { variants, .. } => {
                        variants.first().map_or(1, |variant| variant.fields.len())
                    }
                    AdtKind::Opaque => 1,
                };
                let mut fields = vec![Value::Unit; count.max(1)];
                fields[inner.field.as_usize()] = field;
                return Ok(Value::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                });
            }
            let variant = table
                .variant_with_discriminant(ty, bits)
                .ok_or(Trap::Ub("scalar constant names no variant of the enum"))?;
            Ok(Value::Aggregate {
                ty,
                variant: variant.as_u32(),
                fields: Vec::new(),
            })
        }
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => {
            Err(Trap::Unsupported("integer-valued pointer constant"))
        }
        _ => Err(Trap::Unsupported("scalar constant at a non-scalar type")),
    }
}

/// The value of a zero-sized type: `()` for the unit tuple, an aggregate of zero-sized fields
/// otherwise.
pub fn zero_sized(ty: TypeId, table: &TypeTable) -> Result<Value, Trap> {
    let descriptor = table
        .get(ty)
        .ok_or(Trap::Malformed("zero-sized constant at an unknown type"))?;
    match &descriptor.kind {
        TypeKind::Tuple(elements) if elements.is_empty() => Ok(Value::Unit),
        TypeKind::FnDef { .. } => Ok(Value::opaque(OpaqueKind::FnItem)),
        TypeKind::Never => Err(Trap::Ub("value of the never type")),
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                let fields = fields
                    .iter()
                    .map(|field| zero_sized(field.ty, table))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Aggregate {
                    ty,
                    variant: 0,
                    fields,
                })
            }
            AdtKind::Enum { variants, .. } => {
                for (idx, variant) in variants.iter_enumerated() {
                    let mut built = Vec::with_capacity(variant.fields.len());
                    let mut inhabited = true;
                    for field in &variant.fields {
                        match zero_sized(field.ty, table) {
                            Ok(val) => built.push(val),
                            Err(Trap::Ub(_)) => {
                                inhabited = false;
                                break;
                            }
                            Err(other) => return Err(other),
                        }
                    }
                    if inhabited {
                        return Ok(Value::Aggregate {
                            ty,
                            variant: idx.as_u32(),
                            fields: built,
                        });
                    }
                }
                Err(Trap::Ub("value of an uninhabited enum"))
            }
            AdtKind::Opaque => Ok(Value::Aggregate {
                ty,
                variant: 0,
                fields: Vec::new(),
            }),
        },
        TypeKind::Tuple(elements) => Ok(Value::Aggregate {
            ty,
            variant: 0,
            fields: elements
                .iter()
                .map(|element| zero_sized(*element, table))
                .collect::<Result<Vec<_>, _>>()?,
        }),
        TypeKind::Array { element, length } => Ok(Value::Aggregate {
            ty,
            variant: 0,
            fields: if *length == 0 {
                Vec::new()
            } else {
                vec![zero_sized(*element, table)?; *length as usize]
            },
        }),
        TypeKind::Closure { upvars, .. } => Ok(Value::Aggregate {
            ty,
            variant: 0,
            fields: upvars
                .iter()
                .map(|upvar| zero_sized(*upvar, table))
                .collect::<Result<Vec<_>, _>>()?,
        }),
        _ if descriptor.layout.is_zst() => Ok(Value::Unit),
        _ => Err(Trap::Unsupported("zero-sized constant at a sized type")),
    }
}

/// The value of a constant tree at type `ty`.
pub fn const_tree(
    tree: &ConstTree,
    ty: TypeId,
    table: &TypeTable,
    interns: &Interns,
) -> Result<Value, Trap> {
    let descriptor = table
        .get(ty)
        .ok_or(Trap::Malformed("constant at an unknown type"))?;
    // The producer encodes transparent constants at the field's type. The interpreter
    // keeps semantic aggregates, so reconstruct the wrapper around that field value.
    if let Some(inner) = descriptor.js.transparent {
        let value = const_tree(tree, inner.ty, table, interns)?;
        let count = field_count(ty, 0, table)
            .ok_or(Trap::Malformed("transparent constant without fields"))?;
        if inner.field.as_usize() >= count {
            return Err(Trap::Malformed(
                "transparent constant names a missing field",
            ));
        }
        let mut fields = Vec::with_capacity(count);
        for index in 0..count {
            fields.push(if index == inner.field.as_usize() {
                value.clone()
            } else {
                let field_ty = super::heap::field_type(ty, Some(0), index as u32, table)
                    .ok_or(Trap::Malformed("transparent constant field type missing"))?;
                if table.is_zst(field_ty) {
                    zero_sized(field_ty, table)?
                } else {
                    Value::Undef
                }
            });
        }
        return Ok(Value::Aggregate {
            ty,
            variant: 0,
            fields,
        });
    }
    if let TypeKind::Pattern(base) = descriptor.kind {
        return const_tree(tree, base, table, interns);
    }
    match tree {
        ConstTree::Unit => zero_sized(ty, table),
        ConstTree::Scalar { bits, .. } => scalar(*bits, ty, table),
        ConstTree::Str(id) => interns
            .str(*id)
            .map(|s| Value::Str(s.to_owned()))
            .ok_or(Trap::Malformed("string constant names a missing string")),
        ConstTree::Aggregate(fields) => {
            let descriptor = table
                .get(ty)
                .ok_or(Trap::Malformed("aggregate constant at an unknown type"))?;
            let field_types: Vec<TypeId> = match &descriptor.kind {
                TypeKind::Adt { kind, .. } => match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.iter().map(|field| field.ty).collect()
                    }
                    AdtKind::Enum { variants, .. } => variants
                        .first()
                        .map(|variant| variant.fields.iter().map(|field| field.ty).collect())
                        .unwrap_or_default(),
                    AdtKind::Opaque => Vec::new(),
                },
                TypeKind::Tuple(elements) => elements.clone(),
                TypeKind::Array { element, .. } => vec![*element; fields.len()],
                TypeKind::Closure { upvars, .. } => upvars.clone(),
                _ => {
                    return Err(Trap::Unsupported(
                        "aggregate constant at a non-aggregate type",
                    ));
                }
            };
            if field_types.len() != fields.len() {
                return Err(Trap::Malformed(
                    "aggregate constant with the wrong field count",
                ));
            }
            Ok(Value::Aggregate {
                ty,
                variant: 0,
                fields: fields
                    .iter()
                    .zip(field_types)
                    .map(|(field, field_ty)| const_tree(field, field_ty, table, interns))
                    .collect::<Result<Vec<_>, _>>()?,
            })
        }
        ConstTree::Variant { variant, fields } => {
            let field_types: Vec<TypeId> = table
                .variant(ty, *variant)
                .ok_or(Trap::Malformed("variant constant names a missing variant"))?
                .fields
                .iter()
                .map(|field| field.ty)
                .collect();
            if field_types.len() != fields.len() {
                return Err(Trap::Malformed(
                    "variant constant with the wrong field count",
                ));
            }
            Ok(Value::Aggregate {
                ty,
                variant: variant.as_u32(),
                fields: fields
                    .iter()
                    .zip(field_types)
                    .map(|(field, field_ty)| const_tree(field, field_ty, table, interns))
                    .collect::<Result<Vec<_>, _>>()?,
            })
        }
        ConstTree::Global {
            target: GlobalReference::Function(item),
            ..
        } => Ok(Value::Fn(item.link_name)),
        ConstTree::Reference(_)
        | ConstTree::Dyn { .. }
        | ConstTree::Slice(_)
        | ConstTree::ConstSlot { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => Err(Trap::Unsupported("constant memory reference")),
    }
}

/// `left op right` where the operands have type `ty` and the result type `result_ty`.
pub fn binary(
    op: BinaryOp,
    left: &Value,
    right: &Value,
    ty: TypeId,
    result_ty: TypeId,
    table: &TypeTable,
) -> Result<Value, Trap> {
    if let (Some(l), Some(r)) = (int_of(left), int_of(right)) {
        let (signed, width) = int_kind(ty, table)
            .or(match left {
                Value::Int { width, signed, .. } => Some((*signed, *width)),
                Value::Bool(_) => Some((false, IntWidth::W8)),
                Value::Char(_) => Some((false, IntWidth::W32)),
                _ => None,
            })
            .ok_or(Trap::Unsupported("integer operator at a non-integer type"))?;
        return binary_int(
            IntBinaryInput {
                op,
                l,
                r,
                signed,
                width,
                result_ty,
            },
            table,
        );
    }
    if let (Some(lf), Some(rf)) = (left.as_float(), right.as_float()) {
        return binary_float(op, lf, rf);
    }
    match (op, left, right) {
        (BinaryOp::Eq, Value::Ptr(l), Value::Ptr(r)) => Ok(Value::Bool(l == r)),
        (BinaryOp::Ne, Value::Ptr(l), Value::Ptr(r)) => Ok(Value::Bool(l != r)),
        (BinaryOp::Eq, Value::Str(l), Value::Str(r)) => Ok(Value::Bool(l == r)),
        (BinaryOp::Ne, Value::Str(l), Value::Str(r)) => Ok(Value::Bool(l != r)),
        (BinaryOp::Offset, Value::Ptr(location), Value::Int { value, .. }) => {
            let mut location = location.clone();
            match location.path.last_mut() {
                Some(super::value::Step::Index(index)) => {
                    let moved = i128::from(*index) + value;
                    if moved < 0 {
                        return Err(Trap::Ub("pointer offset before the array"));
                    }
                    *index = moved as u64;
                    Ok(Value::Ptr(location))
                }
                _ if *value == 0 => Ok(Value::Ptr(location)),
                _ => Err(Trap::Ub("pointer offset outside an array")),
            }
        }
        _ => Err(Trap::Unsupported("binary operator on these operand kinds")),
    }
}

fn binary_float(op: BinaryOp, left: FloatVal, right: FloatVal) -> Result<Value, Trap> {
    match (left, right) {
        (FloatVal::F32(l), FloatVal::F32(r)) => Ok(match op {
            BinaryOp::Add => Value::from_float(FloatVal::F32(l + r)),
            BinaryOp::Sub => Value::from_float(FloatVal::F32(l - r)),
            BinaryOp::Mul => Value::from_float(FloatVal::F32(l * r)),
            BinaryOp::Div => Value::from_float(FloatVal::F32(l / r)),
            BinaryOp::Rem => Value::from_float(FloatVal::F32(l % r)),
            BinaryOp::Eq => Value::Bool(l == r),
            BinaryOp::Ne => Value::Bool(l != r),
            BinaryOp::Lt => Value::Bool(l < r),
            BinaryOp::Le => Value::Bool(l <= r),
            BinaryOp::Gt => Value::Bool(l > r),
            BinaryOp::Ge => Value::Bool(l >= r),
            _ => return Err(Trap::Unsupported("float operator")),
        }),
        (FloatVal::F64(l), FloatVal::F64(r)) => Ok(match op {
            BinaryOp::Add => Value::from_float(FloatVal::F64(l + r)),
            BinaryOp::Sub => Value::from_float(FloatVal::F64(l - r)),
            BinaryOp::Mul => Value::from_float(FloatVal::F64(l * r)),
            BinaryOp::Div => Value::from_float(FloatVal::F64(l / r)),
            BinaryOp::Rem => Value::from_float(FloatVal::F64(l % r)),
            BinaryOp::Eq => Value::Bool(l == r),
            BinaryOp::Ne => Value::Bool(l != r),
            BinaryOp::Lt => Value::Bool(l < r),
            BinaryOp::Le => Value::Bool(l <= r),
            BinaryOp::Gt => Value::Bool(l > r),
            BinaryOp::Ge => Value::Bool(l >= r),
            _ => return Err(Trap::Unsupported("float operator")),
        }),
        _ => Err(Trap::Unsupported("mismatched float operand widths")),
    }
}

fn int_of(value: &Value) -> Option<i128> {
    match value {
        Value::Int { value, .. } => Some(*value),
        Value::Bool(b) => Some(i128::from(*b)),
        Value::Char(c) => Some(i128::from(u32::from(*c))),
        _ => None,
    }
}

struct IntBinaryInput {
    op: BinaryOp,
    l: i128,
    r: i128,
    signed: bool,
    width: IntWidth,
    result_ty: TypeId,
}

fn binary_int(input: IntBinaryInput, table: &TypeTable) -> Result<Value, Trap> {
    let IntBinaryInput {
        op,
        l,
        r,
        signed,
        width,
        result_ty,
    } = input;
    let wrap = |v: i128| Value::from_int(v as u128, width, signed);
    let range = width.range(signed);
    let overflowing_signed = |v: i128, wide_overflow: bool| -> Value {
        let overflow = match range {
            IntRange::Signed(min, max) => wide_overflow || v < min || v > max,
            IntRange::Unsigned(_, max) => wide_overflow || v < 0 || (v as u128) > max,
        };
        Value::Aggregate {
            ty: result_ty,
            variant: 0,
            fields: vec![wrap(v), Value::Bool(overflow)],
        }
    };
    let overflowing_unsigned = |v: u128, wide_overflow: bool| -> Value {
        let overflow = match range {
            IntRange::Unsigned(_, max) => wide_overflow || v > max,
            IntRange::Signed(..) => true,
        };
        Value::Aggregate {
            ty: result_ty,
            variant: 0,
            fields: vec![wrap(v as i128), Value::Bool(overflow)],
        }
    };
    let shift_amount = || {
        // MIR `Shl`/`Shr` mask the amount to the width; `width.bits()` is statically `8..=128`.
        ((r as u128) % u128::from(width.bits())) as u32
    };
    let bool_result = |b: bool| Ok(Value::Bool(b));
    let cmp_ord = || {
        if !signed {
            width.truncate(l as u128).cmp(&width.truncate(r as u128))
        } else {
            l.cmp(&r)
        }
    };
    match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => Ok(wrap(l.wrapping_add(r))),
        BinaryOp::Sub | BinaryOp::SubUnchecked => Ok(wrap(l.wrapping_sub(r))),
        BinaryOp::Mul | BinaryOp::MulUnchecked => {
            if !signed && width == IntWidth::W128 {
                return Ok(wrap((l as u128).wrapping_mul(r as u128) as i128));
            }
            Ok(wrap(l.wrapping_mul(r)))
        }
        BinaryOp::AddWithOverflow => {
            if !signed {
                let (v, wide) = width
                    .truncate(l as u128)
                    .overflowing_add(width.truncate(r as u128));
                Ok(overflowing_unsigned(v, wide))
            } else {
                let (v, wide) = l.overflowing_add(r);
                Ok(overflowing_signed(v, wide))
            }
        }
        BinaryOp::SubWithOverflow => {
            if !signed {
                let (v, wide) = width
                    .truncate(l as u128)
                    .overflowing_sub(width.truncate(r as u128));
                Ok(overflowing_unsigned(v, wide))
            } else {
                let (v, wide) = l.overflowing_sub(r);
                Ok(overflowing_signed(v, wide))
            }
        }
        BinaryOp::MulWithOverflow => {
            if !signed {
                let (v, wide) = width
                    .truncate(l as u128)
                    .overflowing_mul(width.truncate(r as u128));
                Ok(overflowing_unsigned(v, wide))
            } else {
                let (v, wide) = l.overflowing_mul(r);
                Ok(overflowing_signed(v, wide))
            }
        }
        BinaryOp::Div => {
            if r == 0 {
                return Err(Trap::Ub("division by zero"));
            }
            if width == IntWidth::W128 && !signed {
                return Ok(wrap(((l as u128) / (r as u128)) as i128));
            }
            Ok(wrap(l.wrapping_div(r)))
        }
        BinaryOp::Rem => {
            if r == 0 {
                return Err(Trap::Ub("remainder by zero"));
            }
            if width == IntWidth::W128 && !signed {
                return Ok(wrap(((l as u128) % (r as u128)) as i128));
            }
            Ok(wrap(l.wrapping_rem(r)))
        }
        BinaryOp::BitXor => Ok(wrap(l ^ r)),
        BinaryOp::BitAnd => Ok(wrap(l & r)),
        BinaryOp::BitOr => Ok(wrap(l | r)),
        BinaryOp::Shl | BinaryOp::ShlUnchecked => {
            let amount = shift_amount();
            Ok(wrap(if amount >= 128 {
                0
            } else {
                l.wrapping_shl(amount)
            }))
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            let amount = shift_amount();
            if signed {
                Ok(wrap(l.wrapping_shr(amount)))
            } else {
                Ok(wrap((width.truncate(l as u128) >> amount) as i128))
            }
        }
        BinaryOp::Eq => bool_result(cmp_ord().is_eq()),
        BinaryOp::Ne => bool_result(cmp_ord().is_ne()),
        BinaryOp::Lt => bool_result(cmp_ord().is_lt()),
        BinaryOp::Le => bool_result(cmp_ord().is_le()),
        BinaryOp::Gt => bool_result(cmp_ord().is_gt()),
        BinaryOp::Ge => bool_result(cmp_ord().is_ge()),
        BinaryOp::Cmp => {
            let ordering: i128 = match cmp_ord() {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
            let variant = table
                .variant_with_discriminant(result_ty, ordering as u128)
                .ok_or(Trap::Unsupported(
                    "Cmp without an Ordering type in the table",
                ))?;
            Ok(Value::Aggregate {
                ty: result_ty,
                variant: variant.as_u32(),
                fields: Vec::new(),
            })
        }
        BinaryOp::Offset => Err(Trap::Unsupported("integer Offset")),
    }
}

/// `op v` at operand type `ty`.
pub fn unary(op: UnaryOp, v: &Value) -> Result<Value, Trap> {
    match (op, v) {
        (UnaryOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
        (
            UnaryOp::Not,
            Value::Int {
                value,
                width,
                signed,
            },
        ) => Ok(Value::from_int((!value) as u128, *width, *signed)),
        (
            UnaryOp::Neg,
            Value::Int {
                value,
                width,
                signed,
            },
        ) => Ok(Value::from_int(
            value.wrapping_neg() as u128,
            *width,
            *signed,
        )),
        (UnaryOp::Neg, Value::Float(float)) => Ok(Value::Float(-*float)),
        (UnaryOp::PtrMetadata, Value::Slice { len, .. }) => Ok(Value::usize(*len)),
        (UnaryOp::PtrMetadata, Value::Str(s)) => Ok(Value::usize(s.len() as u64)),
        (UnaryOp::PtrMetadata, Value::Ptr(_)) => Ok(Value::Unit),
        (UnaryOp::PtrMetadata, Value::Aggregate { fields, .. }) if fields.len() == 1 => {
            unary(op, &fields[0])
        }
        _ => Err(Trap::Unsupported("unary operator on this operand kind")),
    }
}

/// `v as to`.
pub fn cast(
    kind: CastKind,
    v: &Value,
    to: TypeId,
    table: &TypeTable,
    heap: &Heap,
) -> Result<Value, Trap> {
    let target = table
        .get(to)
        .ok_or(Trap::Malformed("cast to an unknown type"))?;
    match kind {
        CastKind::IntToInt => {
            let bits_value: u128 = match v {
                Value::Int { value, width, .. } => width.truncate(*value as u128),
                Value::Bool(b) => u128::from(*b),
                Value::Char(c) => u128::from(u32::from(*c)),
                Value::Aggregate { ty, variant, .. } => {
                    match table.logical_discriminant(*ty, VariantIdx(*variant)) {
                        Some(discr) => discr as u128,
                        None => return Err(Trap::Ub("cast of an enum with a missing variant")),
                    }
                }
                _ => return Err(Trap::Unsupported("IntToInt from a non-integer")),
            };
            // A signed source sign-extends into a wider target.
            let source_signed_value: i128 = match v {
                Value::Int { value, .. } => *value,
                _ => bits_value as i128,
            };
            match &target.kind {
                TypeKind::Integer { signed, width } => Ok(Value::from_int(
                    source_signed_value as u128,
                    *width,
                    *signed,
                )),
                TypeKind::Char => char::from_u32(bits_value as u32)
                    .map(Value::Char)
                    .ok_or(Trap::Ub("cast to an invalid char")),
                TypeKind::Bool => Ok(Value::Bool(bits_value != 0)),
                _ => Err(Trap::Unsupported("IntToInt to a non-integer type")),
            }
        }
        CastKind::FloatToInt => {
            let Some(float) = v.as_float() else {
                return Err(Trap::Unsupported("FloatToInt from a non-float"));
            };
            let TypeKind::Integer { signed, width } = target.kind else {
                return Err(Trap::Unsupported("FloatToInt to a non-integer"));
            };
            let truncated = float.as_f64().trunc();
            let clamped: i128 = if truncated.is_nan() {
                0
            } else {
                match width.range(signed) {
                    IntRange::Signed(min, max) => {
                        if truncated >= max as f64 {
                            max
                        } else if truncated <= min as f64 {
                            min
                        } else {
                            truncated as i128
                        }
                    }
                    IntRange::Unsigned(min, max) => {
                        if truncated >= max as f64 {
                            max as i128
                        } else if truncated <= min as f64 {
                            min as i128
                        } else {
                            (truncated as u128) as i128
                        }
                    }
                }
            };
            Ok(Value::from_int(clamped as u128, width, signed))
        }
        CastKind::IntToFloat => {
            let TypeKind::Float(width) = target.kind else {
                return Err(Trap::Unsupported("IntToFloat to a non-float"));
            };
            let value = match v {
                Value::Int {
                    value,
                    signed,
                    width: from_width,
                } => {
                    if *signed || *from_width != IntWidth::W128 {
                        *value as f64
                    } else {
                        (*value as u128) as f64
                    }
                }
                _ => return Err(Trap::Unsupported("IntToFloat from a non-integer")),
            };
            FloatVal::from_bits(value, width.bits())
                .map(Value::from_float)
                .ok_or(Trap::Unsupported("f16/f128 cast"))
        }
        CastKind::FloatToFloat => {
            let (Some(float), TypeKind::Float(width)) = (v.as_float(), &target.kind) else {
                return Err(Trap::Unsupported("FloatToFloat on non-floats"));
            };
            FloatVal::from_bits(float.as_f64(), width.bits())
                .map(Value::from_float)
                .ok_or(Trap::Unsupported("f16/f128 cast"))
        }
        CastKind::PointerCoercion
        | CastKind::DynUpcast { .. }
        | CastKind::PtrToPtr
        | CastKind::Subtype
        | CastKind::FnPtrToPtr => unsize_or_identity(v, to, table, heap),
        CastKind::Transmute => match (v, &target.kind) {
            (
                Value::Int { value, width, .. },
                TypeKind::Integer {
                    signed,
                    width: to_width,
                },
            ) if width == to_width => Ok(Value::from_int(*value as u128, *width, *signed)),
            (
                Value::Int {
                    value,
                    width: IntWidth::W32,
                    ..
                },
                TypeKind::Float(FloatWidth::F32),
            ) => Ok(Value::Float(FloatVal::F32(f32::from_bits(*value as u32)))),
            (
                Value::Int {
                    value,
                    width: IntWidth::W64,
                    ..
                },
                TypeKind::Float(FloatWidth::F64),
            ) => Ok(Value::Float(FloatVal::F64(f64::from_bits(*value as u64)))),
            (
                Value::Float(FloatVal::F32(f)),
                TypeKind::Integer {
                    signed,
                    width: IntWidth::W32,
                },
            ) => Ok(Value::from_int(
                u128::from(f.to_bits()),
                IntWidth::W32,
                *signed,
            )),
            (
                Value::Float(FloatVal::F64(f)),
                TypeKind::Integer {
                    signed,
                    width: IntWidth::W64,
                },
            ) => Ok(Value::from_int(
                u128::from(f.to_bits()),
                IntWidth::W64,
                *signed,
            )),
            _ => Err(Trap::Unsupported("transmute between these types")),
        },
        CastKind::PointerExposeProvenance | CastKind::PointerWithExposedProvenance => {
            Err(Trap::Unsupported("pointer/integer provenance cast"))
        }
    }
}

/// An array pointer to slice pointer unsizing (the array length read from the heap), or the
/// pointer itself for every other pointer cast the abstract model does not distinguish.
fn unsize_or_identity(
    v: &Value,
    to: TypeId,
    table: &TypeTable,
    heap: &Heap,
) -> Result<Value, Trap> {
    let Some(pointee) = pointee_type(to, table) else {
        return Ok(v.clone());
    };
    let Some(pointee_descriptor) = table.get(pointee) else {
        return Ok(v.clone());
    };
    match (&pointee_descriptor.kind, v) {
        (TypeKind::Slice(_), Value::Ptr(location)) => {
            let len = match heap.get(location)? {
                Value::Aggregate { fields, .. } => fields.len() as u64,
                _ => return Err(Trap::Ub("unsizing a pointer to a non-array")),
            };
            Ok(Value::Slice {
                buf: location.clone(),
                off: 0,
                len,
            })
        }
        (TypeKind::Slice(_), Value::Slice { .. }) => Ok(v.clone()),
        (TypeKind::Dynamic { .. }, Value::Dyn { .. }) => Ok(v.clone()),
        (TypeKind::Dynamic { .. }, _) => Err(Trap::Unsupported("unsize to dyn")),
        // Thinning a slice pointer (`&[T]` / `*const [T]`) to `*const T` (`slice.as_ptr()`)
        // yields a pointer to element `off` of the backing array.
        (_, Value::Slice { buf, off, .. }) if !matches!(pointee_descriptor.kind, TypeKind::Str) => {
            Ok(Value::Ptr(buf.child(super::value::Step::Index(*off))))
        }
        _ => Ok(v.clone()),
    }
}

/// The logical discriminant of an aggregate, as an integer of `result_ty`.
pub fn discriminant(v: &Value, result_ty: TypeId, table: &TypeTable) -> Result<Value, Trap> {
    let discr = match v {
        Value::Aggregate { ty, variant, .. } => table
            .logical_discriminant(*ty, VariantIdx(*variant))
            .unwrap_or(0),
        _ => 0,
    };
    let (signed, width) = int_kind(result_ty, table)
        .ok_or(Trap::Unsupported("discriminant at a non-integer type"))?;
    Ok(Value::from_int(discr as u128, width, signed))
}

/// Sets the active variant of an aggregate in place, keeping the fields already written and
/// resizing to the variant's field count.
pub fn set_discriminant(
    slot: &mut HeapSlot<'_>,
    variant: u32,
    ty: TypeId,
    table: &TypeTable,
) -> Result<(), Trap> {
    slot.set_discriminant(variant, ty, table)
}

/// Evaluates a pure or memory `OpKind::Intrinsic` over `args` and `heap`.
pub fn intrinsic(
    name: &str,
    types: &[TypeId],
    args: &[Value],
    result_ty: Option<TypeId>,
    table: &TypeTable,
    heap: &mut Heap,
) -> Result<Value, Trap> {
    let require_int = |v: &Value| -> Result<(i128, IntWidth, bool), Trap> {
        match *v {
            Value::Int {
                value,
                width,
                signed,
            } => Ok((value, width, signed)),
            _ => Err(Trap::Unsupported("intrinsic expects integer operand")),
        }
    };
    let count_result = |count: u32| -> Value {
        if let Some((signed, width)) = result_ty.and_then(|ty| int_kind(ty, table)) {
            Value::from_int(u128::from(count), width, signed)
        } else {
            Value::from_int(u128::from(count), IntWidth::W32, false)
        }
    };

    match name {
        "wrapping_add" | "unchecked_add" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            Ok(Value::from_int(l.wrapping_add(r) as u128, width, signed))
        }
        "wrapping_sub" | "unchecked_sub" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            Ok(Value::from_int(l.wrapping_sub(r) as u128, width, signed))
        }
        "wrapping_mul" | "unchecked_mul" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            let prod = if !signed && width == IntWidth::W128 {
                (l as u128).wrapping_mul(r as u128) as i128
            } else {
                l.wrapping_mul(r)
            };
            Ok(Value::from_int(prod as u128, width, signed))
        }
        "saturating_add" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            let value = match width.range(signed) {
                IntRange::Signed(min, max) => l.saturating_add(r).clamp(min, max),
                IntRange::Unsigned(_, max) => {
                    let lu = width.truncate(l as u128);
                    let ru = width.truncate(r as u128);
                    lu.saturating_add(ru).min(max) as i128
                }
            };
            Ok(Value::from_int(value as u128, width, signed))
        }
        "saturating_sub" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            let value = match width.range(signed) {
                IntRange::Signed(min, max) => l.saturating_sub(r).clamp(min, max),
                IntRange::Unsigned(_, max) => {
                    let lu = width.truncate(l as u128);
                    let ru = width.truncate(r as u128);
                    lu.saturating_sub(ru).min(max) as i128
                }
            };
            Ok(Value::from_int(value as u128, width, signed))
        }
        "integer_min" | "integer_max" if args.len() == 2 => {
            let (l, width, signed) = require_int(&args[0])?;
            let (r, _, _) = require_int(&args[1])?;
            let lt = if signed {
                l < r
            } else {
                width.truncate(l as u128) < width.truncate(r as u128)
            };
            let chosen = if (name == "integer_min") == lt { l } else { r };
            Ok(Value::from_int(chosen as u128, width, signed))
        }
        "ctlz" | "ctlz_nonzero" if args.len() == 1 => {
            let (v, width, _) = require_int(&args[0])?;
            let u = width.truncate(v as u128);
            if name == "ctlz_nonzero" && u == 0 {
                return Err(Trap::Ub("ctlz_nonzero(0)"));
            }
            let bits = width.bits();
            let lz = if u == 0 {
                bits
            } else {
                u.leading_zeros().saturating_sub(128 - bits)
            };
            Ok(count_result(lz))
        }
        "cttz" | "cttz_nonzero" if args.len() == 1 => {
            let (v, width, _) = require_int(&args[0])?;
            let u = width.truncate(v as u128);
            if name == "cttz_nonzero" && u == 0 {
                return Err(Trap::Ub("cttz_nonzero(0)"));
            }
            let tz = if u == 0 {
                width.bits()
            } else {
                u.trailing_zeros()
            };
            Ok(count_result(tz))
        }
        "ctpop" if args.len() == 1 => {
            let (v, width, _) = require_int(&args[0])?;
            let u = width.truncate(v as u128);
            Ok(count_result(u.count_ones()))
        }
        "bswap" if args.len() == 1 => {
            let (v, width, signed) = require_int(&args[0])?;
            let u = width.truncate(v as u128);
            let swapped = match width {
                IntWidth::W8 => u,
                IntWidth::W16 => u128::from((u as u16).swap_bytes()),
                IntWidth::W32 => u128::from((u as u32).swap_bytes()),
                IntWidth::W64 => u128::from((u as u64).swap_bytes()),
                IntWidth::W128 => u.swap_bytes(),
            };
            Ok(Value::from_int(swapped, width, signed))
        }
        "bitreverse" if args.len() == 1 => {
            let (v, width, signed) = require_int(&args[0])?;
            let u = width.truncate(v as u128);
            let rev = match width {
                IntWidth::W128 => u.reverse_bits(),
                other => u.reverse_bits() >> (128 - other.bits()),
            };
            Ok(Value::from_int(rev, width, signed))
        }
        "rotate_left" | "rotate_right" if args.len() == 2 => {
            let (v, width, signed) = require_int(&args[0])?;
            let (n, _, _) = require_int(&args[1])?;
            let bits = width.bits();
            let shift = ((n as u128) % u128::from(bits)) as u32;
            let u = width.truncate(v as u128);
            let rot = if shift == 0 {
                u
            } else if name == "rotate_left" {
                width.truncate((u << shift) | (u >> (bits - shift)))
            } else {
                width.truncate((u >> shift) | (u << (bits - shift)))
            };
            Ok(Value::from_int(rot, width, signed))
        }
        "black_box" | "likely" | "unlikely" if args.len() == 1 => Ok(args[0].clone()),
        "assume" if args.len() == 1 => {
            if args[0].as_bool() == Some(false) {
                return Err(Trap::Ub("assume(false)"));
            }
            Ok(Value::Unit)
        }
        "forget" if args.len() == 1 => Ok(Value::Unit),
        "size_of" if !types.is_empty() => {
            let size = table
                .get(types[0])
                .and_then(|d| d.layout.size())
                .ok_or(Trap::Unsupported("size_of unsized/unknown type"))?;
            Ok(Value::usize(size))
        }
        "min_align_of" | "align_of" if !types.is_empty() => {
            let align = table
                .get(types[0])
                .and_then(|d| d.layout.align())
                .ok_or(Trap::Unsupported("align_of unsized/unknown type"))?;
            Ok(Value::usize(align))
        }
        "offset" | "arith_offset" if args.len() == 2 => {
            let res_ty = result_ty.unwrap_or(TypeId(0));
            binary(BinaryOp::Offset, &args[0], &args[1], res_ty, res_ty, table)
        }
        "copy_nonoverlapping" if args.len() == 3 => {
            let count = args[2]
                .as_int()
                .ok_or(Trap::Ub("copy_nonoverlapping count is not an integer"))?;
            if count < 0 {
                return Err(Trap::Ub("negative copy_nonoverlapping count"));
            }
            if count == 0 {
                return Ok(Value::Unit);
            }
            let src_place = Heap::place_of(&args[0])?;
            let dst_place = Heap::place_of(&args[1])?;
            let (super::heap::PlaceRef::Loc(src_loc), super::heap::PlaceRef::Loc(dst_loc)) =
                (src_place, dst_place)
            else {
                return Err(Trap::Unsupported("copy_nonoverlapping on unsized place"));
            };
            if count == 1 {
                let val = heap.read(&src_loc)?;
                heap.write(&dst_loc, val)?;
                return Ok(Value::Unit);
            }
            let (
                Some(super::value::Step::Index(src_base)),
                Some(super::value::Step::Index(dst_base)),
            ) = (src_loc.path.last().copied(), dst_loc.path.last().copied())
            else {
                return Err(Trap::Unsupported(
                    "copy_nonoverlapping with count > 1 on non-indexed pointer",
                ));
            };
            let mut buf = Vec::with_capacity(count as usize);
            for i in 0..(count as u64) {
                let mut loc = src_loc.clone();
                if let Some(last) = loc.path.last_mut() {
                    *last = super::value::Step::Index(src_base + i);
                }
                buf.push(heap.read(&loc)?);
            }
            for (i, val) in buf.into_iter().enumerate() {
                let mut loc = dst_loc.clone();
                if let Some(last) = loc.path.last_mut() {
                    *last = super::value::Step::Index(dst_base + i as u64);
                }
                heap.write(&loc, val)?;
            }
            Ok(Value::Unit)
        }
        _ => Err(Trap::Unsupported("intrinsic")),
    }
}

/// Evaluates [`mires_jir_ssa::repr::OpKind::VtableEq`]: returns `true` iff `fat` is a
/// [`Value::Dyn`] whose vtable symbol equals `expected`.
pub fn vtable_eq(fat: &Value, expected: StrId) -> Result<Value, Trap> {
    match fat {
        Value::Dyn { vtable, .. } => Ok(Value::Bool(*vtable == expected)),
        _ => Err(Trap::Ub("vtable equality on a non-dyn value")),
    }
}

/// Typed assertion failure kind for a failed `Assert` terminator or op.
pub(crate) fn assert_kind<V>(message: &AssertMessage<V>) -> AssertKind {
    match message {
        AssertMessage::BoundsCheck { .. } => AssertKind::BoundsCheck,
        AssertMessage::Overflow { .. } => AssertKind::Overflow,
        AssertMessage::OverflowNeg(_) => AssertKind::OverflowNeg,
        AssertMessage::DivisionByZero(_) => AssertKind::DivisionByZero,
        AssertMessage::RemainderByZero(_) => AssertKind::RemainderByZero,
        AssertMessage::ResumedAfterReturn(_) => AssertKind::ResumedAfterReturn,
        AssertMessage::ResumedAfterPanic(_) => AssertKind::ResumedAfterPanic,
        AssertMessage::ResumedAfterDrop(_) => AssertKind::ResumedAfterDrop,
        AssertMessage::MisalignedPointer { .. } => AssertKind::MisalignedPointer,
        AssertMessage::NullPointer => AssertKind::NullPointer,
        AssertMessage::NullReference => AssertKind::NullReference,
        AssertMessage::InvalidEnum(_) => AssertKind::InvalidEnum,
    }
}
