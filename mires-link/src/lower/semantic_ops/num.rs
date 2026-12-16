//! Host-delegated numeric parsing body replacements (`<f64 as FromStr>::from_str` and
//! `<f32 as FromStr>::from_str`).
//!
//! Recognizing `<f64 as core::str::FromStr>::from_str` and `<f32 as core::str::FromStr>::from_str`
//! by exact rustc identity (`StandardOperation::F64FromStr` / `StandardOperation::F32FromStr`)
//! lets `mires-link` replace their `#[inline(never)]` bodies with compact calls to
//! `__rt.parse_f64` / `__rt.parse_f32`, constructing the exact `Result<T, ParseFloatError>`
//! enum representation dynamically from the [`TypeTable`] so all of `core::num::imp::dec2flt`
//! becomes unreachable and is dropped by reachability.

use std::collections::BTreeSet;

use crate::jir::decline::Decline;
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::{AdtKind, FieldKey, FloatWidth, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::value;
use crate::lower::{LowerInput, LoweredItem};

/// Whether `operation` is a host-delegated float `FromStr` body replacement.
pub(crate) fn is_float_from_str(operation: StandardOperation) -> bool {
    matches!(
        operation,
        StandardOperation::F64FromStr | StandardOperation::F32FromStr
    )
}

/// Replaces `<f64 as FromStr>::from_str` or `<f32 as FromStr>::from_str` with a compact host
/// parser call returning the exact `Result<f64/f32, ParseFloatError>` layout described by
/// `input.table`. Returns `None` (fail closed to baseline lowering) if any ABI or type shape
/// differs from the canonical `core` signature.
pub(crate) fn lower_float_from_str(
    input: &LowerInput<'_>,
    is_f32: bool,
) -> Option<Result<LoweredItem, Decline>> {
    let sig = input.body.fn_signature()?;
    if sig.abi.spread.is_some()
        || sig.abi.caller_location
        || sig.abi.parameters != 1
        || sig.arguments.len() != 1
    {
        return None;
    }
    let table = input.table;
    let interns = input.interns;
    if !super::is_shared_str(table, sig.arguments[0]) {
        return None;
    }

    let result_ty = sig.result;
    let result_desc = table.get(table.peeled(result_ty))?;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                result_ok_variant: Some(ok_idx),
                ..
            },
        ..
    } = &result_desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }

    let ok_idx = *ok_idx;
    let err_idx = 1 - ok_idx;
    let ok_var = variants.get(ok_idx as usize)?;
    let err_var = variants.get(err_idx as usize)?;
    if ok_var.fields.len() != 1 || err_var.fields.len() != 1 {
        return None;
    }

    let expected_width = if is_f32 {
        FloatWidth::F32
    } else {
        FloatWidth::F64
    };
    if !matches!(
        table.get(table.peeled(ok_var.fields[0].ty)).map(|d| &d.kind),
        Some(TypeKind::Float(width)) if *width == expected_width
    ) {
        return None;
    }

    let ok_key = entry_key(interns, ok_var.fields[0].key)?;
    let err_key = entry_key(interns, err_var.fields[0].key)?;

    let param_name = "$s";
    let parsed_name = "$r";
    let param_expr = jsast::id(param_name);
    let parsed_expr = jsast::id(parsed_name);

    let err_payload = build_parse_float_error(
        table,
        interns,
        err_var.fields[0].ty,
        &param_expr,
        input.str_repr.is_fat(),
    )?;

    let ok_val = value::enum_value(
        table,
        interns,
        result_ty,
        ok_idx,
        vec![(ok_key, parsed_expr.clone())],
    )?;
    let err_val = value::enum_value(
        table,
        interns,
        result_ty,
        err_idx,
        vec![(err_key, err_payload)],
    )?;

    let helper = if is_f32 {
        ShimHelper::ParseF32
    } else {
        ShimHelper::ParseF64
    };
    let parse_arg = if input.str_repr.is_fat() {
        jsast::rt_call(
            ShimHelper::BstrOf.name(),
            vec![
                ptr::slot_buf(param_expr.clone()),
                ptr::slot_off(param_expr.clone()),
                ptr::slot_len(param_expr),
            ],
        )
    } else {
        param_expr
    };
    let stmts = vec![
        jsast::const_(parsed_name, jsast::rt_call(helper.name(), vec![parse_arg])),
        jsast::ret(jsast::cond(
            jsast::binary(BinOp::StrictEq, parsed_expr, jsast::undefined()),
            err_val,
            ok_val,
        )),
    ];

    let name = input.name.as_str();
    let decl = jsast::function(name, vec![param_name.to_owned()], stmts);
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(&decl, &mut |ident| {
        if ident != name {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });

    Some(Ok(LoweredItem {
        decl,
        refs,
        names: Vec::new(),
        loc: None,
        dts: None,
        zombies: Vec::new(),
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: std::collections::BTreeMap::new(),
    }))
}

fn entry_key(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => Some(interns.str(id)?.to_owned()),
        FieldKey::Index(index) => Some(format!("_{index}")),
        FieldKey::Transparent => None,
    }
}

/// Builds `ParseFloatError { kind: $s.length === 0 ? Empty : Invalid }` directly from the
/// `TypeTable` descriptors of `ParseFloatError` and `FloatErrorKind`.
fn build_parse_float_error(
    table: &TypeTable,
    interns: &Interns,
    err_ty: TypeId,
    src: &Expr,
    fat_str: bool,
) -> Option<Expr> {
    let err_desc = table.get(err_ty)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &err_desc.kind
    else {
        return None;
    };
    let [kind_field] = fields.as_slice() else {
        return None;
    };

    let kind_ty = kind_field.ty;
    let kind_desc = table.get(table.peeled(kind_ty))?;
    let TypeKind::Adt {
        kind: AdtKind::Enum {
            variants: kind_variants,
            ..
        },
        ..
    } = &kind_desc.kind
    else {
        return None;
    };
    let mut empty_idx = None;
    let mut invalid_idx = None;
    for (idx, variant) in kind_variants.iter().enumerate() {
        if !variant.fields.is_empty() {
            return None;
        }
        match interns.str(variant.name)? {
            "Empty" => empty_idx = Some(idx as u32),
            "Invalid" => invalid_idx = Some(idx as u32),
            _ => {}
        }
    }
    let empty_val = value::enum_value(table, interns, kind_ty, empty_idx?, Vec::new())?;
    let invalid_val = value::enum_value(table, interns, kind_ty, invalid_idx?, Vec::new())?;
    let len_expr = if fat_str {
        ptr::slot_len(src.clone())
    } else {
        jsast::member(src.clone(), "length")
    };
    let kind_expr = jsast::cond(
        jsast::binary(BinOp::StrictEq, len_expr, jsast::num(0)),
        empty_val,
        invalid_val,
    );

    match kind_field.key {
        FieldKey::Transparent => Some(kind_expr),
        FieldKey::Name(id) => Some(jsast::object(vec![(
            interns.str(id)?.to_owned(),
            kind_expr,
        )])),
        FieldKey::Index(index) => Some(jsast::object(vec![(format!("_{index}"), kind_expr)])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::ItemSummary;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, ItemId, Local,
        LocalRole, Signature, StaticBody, Terminator,
    };
    use mires_object::jir::types::{
        AdtMeta, EnumTagLayout, FieldDescriptor, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        VariantDescriptor, WireEnumRepr,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LoweringPhase, NestedClone, StrWireRepr, EMPTY_CALL_RETARGETS};
    use crate::opts::Opts;

    const STR_TY: TypeId = TypeId(1);
    const REF_STR: TypeId = TypeId(2);
    const REF_MUT_STR: TypeId = TypeId(3);
    const F64_TY: TypeId = TypeId(4);
    const F32_TY: TypeId = TypeId(5);
    const U32_TY: TypeId = TypeId(6);
    const FLOAT_ERR_KIND: TypeId = TypeId(7);
    const PARSE_FLOAT_ERR: TypeId = TypeId(8);
    const RESULT_TY: TypeId = TypeId(9);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn build_interns(
        ok_ty: TypeId,
        ok_idx: u32,
        ok_key_kind: u8,
        err_field_key_kind: u8,
        include_invalid: bool,
        kind_has_payload: bool,
    ) -> Interns {
        let mut interns = Interns::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let s_empty = interns.intern_str("Empty");
        let s_invalid = interns.intern_str("Invalid");
        let s_other = interns.intern_str("Other");
        let s_kind = interns.intern_str("kind");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_v0 = interns.intern_str("v0");
        let s_pfe = interns.intern_str("ParseFloatError");

        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: base_js(STR_TY),
        });
        for (id, mutable) in [(REF_STR, false), (REF_MUT_STR, true)] {
            let mut js = base_js(id);
            js.pointer_form = Some(PointerForm::Str);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: STR_TY,
                    mutable,
                },
                layout: LayoutFacts::sized(16, align8),
                js,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: F64_TY,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, align8),
            js: base_js(F64_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: F32_TY,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: LayoutFacts::sized(4, align4),
            js: base_js(F32_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: U32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(U32_TY),
        });

        let mut kind_variants = vec![
            VariantDescriptor {
                name: s_empty,
                fields: if kind_has_payload {
                    vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32_TY,
                        offset: 0,
                    }]
                } else {
                    Vec::new()
                },
                logical_discr: 0,
            },
            VariantDescriptor {
                name: s_other,
                fields: Vec::new(),
                logical_discr: 2,
            },
        ];
        if include_invalid {
            kind_variants.push(VariantDescriptor {
                name: s_invalid,
                fields: Vec::new(),
                logical_discr: 1,
            });
        }
        let mut kind_js = base_js(FLOAT_ERR_KIND);
        kind_js.enum_repr = Some(WireEnumRepr::Number {
            width: mires_object::jir::types::IntWidth::W8,
            signed: false,
        });
        interns.intern_type(TypeDescriptor {
            id: FLOAT_ERR_KIND,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: kind_variants,
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: kind_js,
        });

        let err_field_key = match err_field_key_kind {
            0 => FieldKey::Transparent,
            1 => FieldKey::Name(s_kind),
            _ => FieldKey::Index(0),
        };
        let err_fields = vec![FieldDescriptor {
            key: err_field_key,
            ty: FLOAT_ERR_KIND,
            offset: 0,
        }];
        let mut pfe_js = base_js(PARSE_FLOAT_ERR);
        pfe_js.fields = err_fields.clone();
        interns.intern_type(TypeDescriptor {
            id: PARSE_FLOAT_ERR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_pfe,
                    fields: err_fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: pfe_js,
        });

        let ok_field_key = match ok_key_kind {
            0 => FieldKey::Index(0),
            1 => FieldKey::Name(s_v0),
            _ => FieldKey::Transparent,
        };
        let ok_variant = VariantDescriptor {
            name: s_ok,
            fields: vec![FieldDescriptor {
                key: ok_field_key,
                ty: ok_ty,
                offset: 0,
            }],
            logical_discr: 0,
        };
        let err_variant = VariantDescriptor {
            name: s_err,
            fields: vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: PARSE_FLOAT_ERR,
                offset: 0,
            }],
            logical_discr: 1,
        };
        let variants = if ok_idx == 0 {
            vec![ok_variant, err_variant]
        } else {
            vec![err_variant, ok_variant]
        };
        let mut res_js = base_js(RESULT_TY);
        res_js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: RESULT_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: Some(ok_idx),
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(16, align8),
            js: res_js,
        });

        interns
    }

    fn run_lower(
        interns: &Interns,
        body: &Body,
        is_f32: bool,
        str_repr: StrWireRepr,
    ) -> Option<String> {
        let name = JsName::new("parse_float".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), None);
        let opts = Opts::default();
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: LoweringPhase::BuildOnly,
            call_retargets: EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::default(),
            heap: None,
            nested_clone: NestedClone::default(),
            str_repr,
            track_panic_unwind: false,
        };
        let res = lower_float_from_str(&input, is_f32)?;
        let lowered = res.expect("valid float from_str must not decline");
        assert!(lowered.refs.contains(&JsName::new("__rt".to_owned())));
        Some(jsast::stmt_to_string(&lowered.decl))
    }

    fn fn_body(arg_ty: TypeId, res_ty: TypeId, abi: AbiSignature) -> Body {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            semantic: BodySemantic::Standard(StandardOperation::F64FromStr),
            signature: Signature {
                arguments: vec![arg_ty],
                result: res_ty,
                abi,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: res_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: arg_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        })
    }

    #[test]
    fn is_float_from_str_matches_only_f64_and_f32() {
        assert!(is_float_from_str(StandardOperation::F64FromStr));
        assert!(is_float_from_str(StandardOperation::F32FromStr));
        assert!(!is_float_from_str(StandardOperation::VecLen));
        assert!(!is_float_from_str(StandardOperation::BstrEq));
    }

    #[test]
    fn lower_float_from_str_handles_f64_f32_bytes_fat_slice_and_field_key_variants() {
        let abi = AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        };
        let body = fn_body(REF_STR, RESULT_TY, abi);

        // 1. f64 + Bytes + Transparent ParseFloatError + FieldKey::Index on Ok (ok_idx = 0).
        let i_f64 = build_interns(F64_TY, 0, 0, 0, true, false);
        let js_f64 = run_lower(&i_f64, &body, false, StrWireRepr::Bytes).expect("f64 bytes");
        assert!(
            js_f64.contains("__rt.parse_f64($s)") && js_f64.contains("$s.length === 0"),
            "{js_f64}"
        );

        // 2. f32 + FatSlice + Named ParseFloatError field + Named Ok field (ok_idx = 1).
        let i_f32 = build_interns(F32_TY, 1, 1, 1, true, false);
        let js_f32 = run_lower(&i_f32, &body, true, StrWireRepr::FatSlice).expect("f32 fat");
        assert!(
            js_f32.contains("__rt.parse_f32(__rt.bstr_of($s.$b, $s.$o, $s.$l))")
                && js_f32.contains("$s.$l === 0")
                && js_f32.contains("kind:"),
            "{js_f32}"
        );

        // 3. Indexed ParseFloatError field (`_0: ...`).
        let i_idx = build_interns(F64_TY, 0, 0, 2, true, false);
        let js_idx = run_lower(&i_idx, &body, false, StrWireRepr::Bytes).expect("indexed err");
        assert!(js_idx.contains("_0:"), "{js_idx}");
    }

    #[test]
    fn lower_float_from_str_fails_closed_on_mismatched_abi_types_and_error_layouts() {
        let good_abi = AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        };
        let good_interns = build_interns(F64_TY, 0, 0, 0, true, false);

        // 1. Non-function body (`Body::Static`) -> None.
        let static_body = Body::Static(StaticBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            ty: U32_TY,
            mutable: false,
            init: mires_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 4 },
        });
        assert!(run_lower(&good_interns, &static_body, false, StrWireRepr::Bytes).is_none());

        // 2. Bad ABIs (spread, caller_location, wrong parameter count).
        for bad_abi in [
            AbiSignature {
                parameters: 1,
                spread: Some(mires_object::jir::semantic::SpreadArgument {
                    local: mires_object::jir::semantic::LocalId(1),
                    arity: 1,
                }),
                ..AbiSignature::default()
            },
            AbiSignature {
                parameters: 1,
                caller_location: true,
                ..AbiSignature::default()
            },
            AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        ] {
            let b = fn_body(REF_STR, RESULT_TY, bad_abi);
            assert!(run_lower(&good_interns, &b, false, StrWireRepr::Bytes).is_none());
        }

        // 3. Non-&str argument (`u32` or `&mut str`) -> None.
        for bad_arg in [U32_TY, REF_MUT_STR] {
            let b = fn_body(bad_arg, RESULT_TY, good_abi);
            assert!(run_lower(&good_interns, &b, false, StrWireRepr::Bytes).is_none());
        }

        // 4. Non-Result return type (`U32_TY`) or mismatched float width (`is_f32 = true` on `f64`).
        let b_u32_ret = fn_body(REF_STR, U32_TY, good_abi);
        assert!(run_lower(&good_interns, &b_u32_ret, false, StrWireRepr::Bytes).is_none());
        let b_good = fn_body(REF_STR, RESULT_TY, good_abi);
        assert!(run_lower(&good_interns, &b_good, true, StrWireRepr::Bytes).is_none());

        // 5. Transparent `Result` Ok field (`entry_key` returns None).
        let i_trans_ok = build_interns(F64_TY, 0, 2, 0, true, false);
        assert!(run_lower(&i_trans_ok, &b_good, false, StrWireRepr::Bytes).is_none());

        // 6. Missing `Invalid` variant in `FloatErrorKind` -> None.
        let i_missing_invalid = build_interns(F64_TY, 0, 0, 0, false, false);
        assert!(run_lower(&i_missing_invalid, &b_good, false, StrWireRepr::Bytes).is_none());

        // 7. Non-unit variant in `FloatErrorKind` -> None.
        let i_payload_kind = build_interns(F64_TY, 0, 0, 0, true, true);
        assert!(run_lower(&i_payload_kind, &b_good, false, StrWireRepr::Bytes).is_none());

        // 8. Non-float Ok field (`U32_TY`) -> None.
        let i_u32_ok = build_interns(U32_TY, 0, 0, 0, true, false);
        assert!(run_lower(&i_u32_ok, &b_good, false, StrWireRepr::Bytes).is_none());
    }
}
