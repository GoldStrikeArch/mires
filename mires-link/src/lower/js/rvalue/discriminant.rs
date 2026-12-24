//! Enum discriminant reads, tag writes (`SetDiscriminant`), and switch-case constant lowering.

use crate::jir::decline::OpClass;
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, Expr};
use mires_object::jir::types::{AdtKind, EnumRepr, EnumTagLayout, TypeId, TypeKind};

use super::super::call::Lowered;
use super::super::value::{self, TAG};
use super::super::{decline, JsCx, Res};

impl<'a> JsCx<'a> {
    /// `Discriminant(base)` (`rvalue.rs::codegen_discriminant`): the tag when `as_tag`, the
    /// number otherwise, `discr_ty` being the result's integer type.
    pub fn discriminant(
        &mut self,
        ty: TypeId,
        value: Expr,
        discr_ty: TypeId,
        as_tag: bool,
    ) -> Res<Expr> {
        let (setup, mut operands) =
            OperandEvaluation::Materialize.capture(vec![value], |value| self.temp(value));
        let value = self.discriminant_value(
            ty,
            operands.pop().expect("one discriminant operand"),
            discr_ty,
            as_tag,
        )?;
        Ok(Lowered::Value(setup, value)
            .into_expr()
            .expect("operand captures are assignments"))
    }

    fn discriminant_value(
        &self,
        ty: TypeId,
        value: Expr,
        discr_ty: TypeId,
        as_tag: bool,
    ) -> Res<Expr> {
        let table = self.table;
        if table.transparent_field(ty).is_some() {
            // A transparent single-field wrapper struct/single-variant enum has one variant (0),
            // never its wrapped field's discriminant.
            return Ok(jsast::num(0));
        }
        let peeled = table.peeled(ty);
        let Some(repr) = table.enum_repr(peeled) else {
            // Everything else has exactly one variant, whose discriminant is zero.
            return Ok(jsast::num(0));
        };
        let discr_repr = table.int_repr(discr_ty);
        if repr == EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::State) {
            if table.variant_count(peeled) <= 1 {
                if as_tag {
                    if let Some(tag) = value::variant_tag(table, self.interns, peeled, 0) {
                        return Ok(tag);
                    }
                }
                return Ok(value::discriminant_literal_for(
                    table,
                    peeled,
                    0,
                    Some(discr_ty),
                    discr_repr,
                ));
            }
            if as_tag {
                return Ok(value::tag_expr(repr, value));
            }
            return value::discriminant_number_for(
                table,
                self.interns,
                peeled,
                value,
                Some(discr_ty),
                discr_repr,
            )
            .ok_or_else(|| decline(OpClass::Rvalue, "discriminant of a non-enum"));
        }
        let variants = table.variants(peeled);
        // A layout with one possible variant (`Variants::Single`) has no tag in the value; the
        // discriminant is that variant's, known at compile time. `ControlFlow<Infallible, T>` is
        // the case that matters: one variant is uninhabited, so the enum has two variants and one
        // layout, and every `?` reaches it. The table says so by `EnumTagLayout::None` (a
        // `Number` enum keeps its discriminant as the value regardless).
        let inhabited: Vec<usize> = variants
            .iter()
            .enumerate()
            .filter(|(_, variant)| {
                !variant
                    .fields
                    .iter()
                    .any(|field| self.is_uninhabited(field.ty))
            })
            .map(|(index, _)| index)
            .collect();
        let untagged = matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::None,
                    ..
                },
                ..
            }) if !matches!(
                repr,
                EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number { .. })
            )
        );
        if inhabited.len() <= 1 || untagged {
            let index = inhabited.first().copied().unwrap_or(0) as u32;
            if as_tag {
                if let Some(tag) = value::variant_tag(table, self.interns, peeled, index) {
                    return Ok(tag);
                }
            }
            return Ok(value::discriminant_literal_for(
                table,
                peeled,
                index,
                Some(discr_ty),
                discr_repr,
            ));
        }
        if variants.is_empty() {
            return Ok(jsast::num(0));
        }
        if as_tag {
            return Ok(value::tag_expr(repr, value));
        }
        value::discriminant_number_for(
            table,
            self.interns,
            peeled,
            value,
            Some(discr_ty),
            discr_repr,
        )
        .ok_or_else(|| decline(OpClass::Rvalue, "discriminant of a non-enum"))
    }

    /// Whether a type is uninhabited (`!` or an enum with no variants), shallowly.
    fn is_uninhabited(&self, ty: TypeId) -> bool {
        value::is_uninhabited(self.table, ty)
    }

    /// `SetDiscriminant`: the statements that change the variant of `place` (of type `ty`).
    pub fn set_discriminant(
        &mut self,
        place: super::super::place::JsPlace,
        ty: TypeId,
        variant: u32,
    ) -> Res<Vec<jsast::Stmt>> {
        let table = self.table;
        let Some(repr) = table.enum_repr(table.peeled(ty)) else {
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of a type that is not an enum",
            ));
        };
        if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
            if variant == some_variant.as_u32() {
                return Ok(Vec::new());
            }
            if variant == none_variant.as_u32() {
                let Some(none_expr) = value::niche_none_expr(table, repr) else {
                    return Err(decline(
                        OpClass::Statement,
                        "SetDiscriminant of a SentinelNiche enum without a sentinel binding",
                    ));
                };
                return self.write_place(place, ty, none_expr);
            }
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of an out-of-range niche enum variant",
            ));
        }
        if let Some((ok_variant, _, err_variant, _)) = repr.err_box_variants() {
            if variant == ok_variant.as_u32() || variant == err_variant.as_u32() {
                return Ok(Vec::new());
            }
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of an out-of-range ErrBox enum variant",
            ));
        }
        if let Some(tu) = repr.typeof_union() {
            let Some(tv) = tu.variant(mires_object::jir::types::VariantIdx(variant)) else {
                return Err(decline(
                    OpClass::Statement,
                    "SetDiscriminant of an out-of-range TypeofUnion enum variant",
                ));
            };
            if tv.tag == mires_object::jir::types::TypeofTag::Null {
                return self.write_place(place, ty, jsast::null());
            }
            return Ok(Vec::new());
        }
        if let Some(ti) = repr.tagged_int() {
            let Some(tv) = ti.variant(mires_object::jir::types::VariantIdx(variant)) else {
                return Err(decline(
                    OpClass::Statement,
                    "SetDiscriminant of an out-of-range TaggedInt enum variant",
                ));
            };
            if tv.is_unit() {
                return self.write_place(place, ty, jsast::num(f64::from(variant)));
            }
            return Ok(Vec::new());
        }
        let Some(tag) = value::variant_tag(table, self.interns, ty, variant) else {
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of a type that is not an enum",
            ));
        };
        match repr {
            EnumRepr::Wire(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }
                | mires_object::jir::types::WireEnumRepr::State,
            )
            | EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: false,
            }) => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::member(self.read_place(&place), TAG),
                tag,
            )]),
            EnumRepr::Wire(
                mires_object::jir::types::WireEnumRepr::Number { .. }
                | mires_object::jir::types::WireEnumRepr::Tag { fieldless: true },
            )
            | EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: true,
            }) => self.write_place(place, ty, tag),
            EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
                | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
                | mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                | mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
                | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_),
            ) => unreachable!(),
        }
    }

    /// The scrutinee value of `ValueId` `v` for `SwitchInt` case spelling.
    #[expect(dead_code, reason = "helper exposed for switch-case lowering tests")]
    pub fn switch_case_value(&self, ty: TypeId, raw: u128) -> Expr {
        value::int_literal(self.table, ty, raw).unwrap_or_else(|| jsast::num(raw as f64))
    }
}
