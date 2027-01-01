//! Unit tests: hand-built `Func`s and `Plan`s through `js::function::lower`, printed and compared
//! to the shapes v1's goldens pin (`examples/emit/*.js.expected`).

#![allow(
    clippy::too_many_lines,
    reason = "unit tests construct multi-block JIR fixtures inline"
)]

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    BlockTarget, Func, FuncBuilder, OpKind, Proj, RAssertMessage, RBlockId, RCallee, RTerm, Root,
    SwitchCase, ValueId,
};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, Callee, CastKind, ConstTree,
    DefinitionId, DirectItemRef, DropGlue, FnBody, HostPayload, InlineHint, ItemId, Signature,
    StaticBody, StaticPath, StaticRef, UnaryOp, VtableBody, VtableMethod,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
    PointerForm, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
};
use mires_object::opts::Opts;
use structurizer::{CaseValues, Region, Scrut, SwitchArm, Test};

use super::super::plan::{
    self, BlockPayload, CopyOperand, EdgeCopy, EdgeKey, Plan, RScrut, NO_ORIGIN,
};
use super::super::LowerInput;
use super::function;

const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const I32: TypeId = TypeId(3);
const U8: TypeId = TypeId(4);
const USIZE: TypeId = TypeId(5);
const POINT: TypeId = TypeId(6);
const ARRAY: TypeId = TypeId(7);
const SLICE: TypeId = TypeId(8);
const REF_POINT: TypeId = TypeId(9);
const REF_I32: TypeId = TypeId(10);
const REF_SLICE: TypeId = TypeId(11);
const REF_ARRAY: TypeId = TypeId(12);
const OVERFLOW: TypeId = TypeId(13);
const SHAPE: TypeId = TypeId(14);
const SIGN: TypeId = TypeId(15);
const LETTER: TypeId = TypeId(16);
const U32: TypeId = TypeId(17);
const OPTION: TypeId = TypeId(18);
const I64: TypeId = TypeId(19);
const F32: TypeId = TypeId(20);
const STR_REF: TypeId = TypeId(21);
const STR: TypeId = TypeId(22);
const LOCATION: TypeId = TypeId(23);
const REF_LOCATION: TypeId = TypeId(24);
const RAW_I32: TypeId = TypeId(25);
const RAW_POINT: TypeId = TypeId(26);
const CHAR: TypeId = TypeId(27);
const ISIZE: TypeId = TypeId(28);
const OPTION_REF: TypeId = TypeId(29);
const DYNAMIC: TypeId = TypeId(30);
const REF_DYNAMIC: TypeId = TypeId(31);

fn descriptor(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
        js: JsFacts {
            is_indirect: size == 0,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn int(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
    let width = IntWidth::from_bits(bits).expect("valid integer bit width");
    let mut d = descriptor(id, TypeKind::Integer { signed, width }, u64::from(bits / 8));
    d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
    d.js.byte_element = bits == 8;
    d
}

fn field(key: FieldKey, ty: TypeId) -> FieldDescriptor {
    FieldDescriptor { key, ty, offset: 0 }
}

fn variant(
    name: StrId,
    fields: Vec<FieldDescriptor>,
    discr: i128,
    _tag: Option<u128>,
) -> VariantDescriptor {
    VariantDescriptor {
        name,
        fields: mires_object::index_vec::IndexVec::from(fields),
        logical_discr: discr,
    }
}

fn pointer(id: TypeId, pointee: TypeId, form: PointerForm, raw: bool) -> TypeDescriptor {
    let kind = if raw {
        TypeKind::RawPointer {
            pointee,
            mutable: true,
        }
    } else {
        TypeKind::Reference {
            pointee,
            mutable: true,
        }
    };
    let mut d = descriptor(id, kind, 4);
    d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
    d
}

fn def(n: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 1,
        local_hash: n,
    }
}

fn world() -> Interns {
    let mut interns = Interns::new();
    let s = |interns: &mut Interns, text: &str| interns.intern_str(text);
    let (x, y, f0, f1, w, h) = (
        s(&mut interns, "x"),
        s(&mut interns, "y"),
        s(&mut interns, "_0"),
        s(&mut interns, "_1"),
        s(&mut interns, "w"),
        s(&mut interns, "h"),
    );
    let point = s(&mut interns, "Point");
    let (nothing, num, pair, named) = (
        s(&mut interns, "Nothing"),
        s(&mut interns, "Num"),
        s(&mut interns, "Pair"),
        s(&mut interns, "Named"),
    );
    let (neg, zero, pos) = (
        s(&mut interns, "Neg"),
        s(&mut interns, "Zero"),
        s(&mut interns, "Pos"),
    );
    let (a, b) = (s(&mut interns, "A"), s(&mut interns, "B"));
    let (none, some) = (s(&mut interns, "None"), s(&mut interns, "Some"));
    let (location, file, line, column) = (
        s(&mut interns, "Location"),
        s(&mut interns, "file"),
        s(&mut interns, "line"),
        s(&mut interns, "column"),
    );

    interns.intern_type(descriptor(UNIT, TypeKind::Tuple(Vec::new()), 0));
    interns.intern_type(descriptor(BOOL, TypeKind::Bool, 1));
    interns.intern_type(descriptor(CHAR, TypeKind::Char, 4));
    interns.intern_type(int(I32, true, 32));
    interns.intern_type(int(U8, false, 8));
    interns.intern_type(int(USIZE, false, 32));
    interns.intern_type(int(ISIZE, true, 32));
    interns.intern_type(int(U32, false, 32));
    interns.intern_type(int(I64, true, 64));
    interns.intern_type(descriptor(
        F32,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F32),
        4,
    ));

    let mut point_ty = descriptor(
        POINT,
        TypeKind::Adt {
            def: def(11),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: point,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(x), I32),
                    field(FieldKey::Name(y), I32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    point_ty.js.is_indirect = true;
    point_ty.js.needs_clone = true;
    interns.intern_type(point_ty);

    let mut array = descriptor(
        ARRAY,
        TypeKind::Array {
            element: I32,
            length: 4,
        },
        16,
    );
    array.js.is_indirect = true;
    array.js.needs_clone = true;
    array.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![field(FieldKey::Index(0), I32)]),
    );
    interns.intern_type(array);

    let mut slice = descriptor(SLICE, TypeKind::Slice(I32), 0);
    slice.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice.js.is_indirect = true;
    interns.intern_type(slice);

    let mut str_ty = descriptor(STR, TypeKind::Str, 0);
    str_ty.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    str_ty.js.is_indirect = true;
    interns.intern_type(str_ty);

    interns.intern_type(pointer(REF_POINT, POINT, PointerForm::Thin, false));
    interns.intern_type(pointer(REF_I32, I32, PointerForm::Slot, false));
    interns.intern_type(pointer(REF_SLICE, SLICE, PointerForm::FatSlice, false));
    interns.intern_type(pointer(REF_ARRAY, ARRAY, PointerForm::Thin, false));
    let mut str_ref = descriptor(
        STR_REF,
        TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        4,
    );
    str_ref.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
    interns.intern_type(str_ref);
    interns.intern_type(pointer(RAW_I32, I32, PointerForm::Slot, true));
    interns.intern_type(pointer(RAW_POINT, POINT, PointerForm::Slot, true));

    let mut dynamic = descriptor(
        DYNAMIC,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def(
                18,
            ))),
            auto: Vec::new(),
        },
        0,
    );
    dynamic.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    dynamic.js.is_indirect = true;
    interns.intern_type(dynamic);
    interns.intern_type(pointer(REF_DYNAMIC, DYNAMIC, PointerForm::FatDyn, false));

    let mut overflow = descriptor(OVERFLOW, TypeKind::Tuple(vec![U32, BOOL]), 8);
    overflow.js.is_indirect = true;
    overflow.js.needs_clone = true;
    overflow.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![
            field(FieldKey::Index(0), U32),
            field(FieldKey::Index(1), BOOL),
        ]),
    );
    interns.intern_type(overflow);

    let mut shape = descriptor(
        SHAPE,
        TypeKind::Adt {
            def: def(12),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(nothing, Vec::new(), 0, Some(0)),
                    variant(num, vec![field(FieldKey::Name(f0), I32)], 1, Some(1)),
                    variant(
                        pair,
                        vec![
                            field(FieldKey::Name(f0), I32),
                            field(FieldKey::Name(f1), I32),
                        ],
                        2,
                        Some(2),
                    ),
                    variant(
                        named,
                        vec![field(FieldKey::Name(w), I32), field(FieldKey::Name(h), I32)],
                        3,
                        Some(3),
                    ),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        12,
    );
    shape.js.is_indirect = true;
    shape.js.needs_clone = true;
    shape.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(shape);

    let mut sign = descriptor(
        SIGN,
        TypeKind::Adt {
            def: def(13),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(neg, Vec::new(), 0, Some(0)),
                    variant(zero, Vec::new(), 1, Some(1)),
                    variant(pos, Vec::new(), 2, Some(2)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    sign.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: true,
        });
    interns.intern_type(sign);

    let mut letter = descriptor(
        LETTER,
        TypeKind::Adt {
            def: def(14),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(a, Vec::new(), 65, Some(65)),
                    variant(b, Vec::new(), 66, Some(66)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    letter.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
    interns.intern_type(letter);

    let mut option = descriptor(
        OPTION,
        TypeKind::Adt {
            def: def(15),
            args: vec![I32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, Some(0)),
                    variant(some, vec![field(FieldKey::Name(f0), I32)], 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        8,
    );
    option.js.is_indirect = true;
    option.js.needs_clone = true;
    option.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(option);

    let mut option_ref = descriptor(
        OPTION_REF,
        TypeKind::Adt {
            def: def(17),
            args: vec![REF_I32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, None),
                    variant(some, vec![field(FieldKey::Name(f0), REF_I32)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Niche(
                    mires_object::jir::types::Niche {
                        untagged_variant: mires_object::jir::types::VariantIdx(1),
                        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                        niche_start: 0,
                        valid_range: (0, u32::MAX as u128),
                    },
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        4,
    );
    option_ref.js.is_indirect = true;
    option_ref.js.needs_clone = true;
    option_ref.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(option_ref);

    let mut loc = descriptor(
        LOCATION,
        TypeKind::Adt {
            def: def(16),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: location,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(file), STR_REF),
                    field(FieldKey::Name(line), U32),
                    field(FieldKey::Name(column), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        12,
    );
    loc.js.is_indirect = true;
    loc.js.needs_clone = true;
    interns.intern_type(loc);
    interns.intern_type(pointer(REF_LOCATION, LOCATION, PointerForm::Thin, false));
    interns
}

fn item(n: u64) -> ItemId {
    ItemId {
        definition: def(n),
        instantiation: n as u128,
    }
}

fn signature(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: arguments.len() as u16,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments,
        result,
    }
}

fn summary(deps: &[&str]) -> ItemSummary {
    ItemSummary::synthetic_available(JsName::from("f"), None)
        .with_deps(deps.iter().map(|d| JsName::from(*d)).collect())
}

struct FnKind;

fn fn_body_kind() -> FnKind {
    FnKind
}

fn body_of(_: FnKind, sig: Signature) -> Body {
    Body::Function(FnBody {
        item: item(1),
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: sig,
    })
}

/// A builder-side helper: the whole of a block's ops as a payload.
fn payload(func: &Func, block: u32, edge: Option<(u32, u32)>) -> BlockPayload {
    let id = RBlockId(block);
    let trailing_edge = edge.map(|(from, _to)| {
        assert_eq!(from, block, "block payload edge must originate at `block`");
        EdgeKey::goto(id)
    });
    BlockPayload::Block {
        id,
        op_count: func.blocks[id].op_count() as u32,
        trailing_edge,
    }
}

/// A plan naming `named` and inlining every other value.
fn plan_of(func: &Func, named: &[(u32, &str)]) -> Plan {
    let mut plan = Plan::default();
    for (v, name) in named {
        plan.names.insert(ValueId(*v), (*name).to_owned());
    }
    for (index, _) in func.values.iter().enumerate() {
        let v = ValueId(index as u32);
        match plan.names.entry(v) {
            std::collections::btree_map::Entry::Occupied(_) => {
                if !func.params().contains(&v) {
                    plan.declared_order.push(v);
                }
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(format!("_{index}"));
                plan.inline.insert(v);
            }
        }
    }
    plan
}

struct RetargetedLowerOpts<'a> {
    deps: &'a [&'a str],
    call_retargets: &'a crate::lower::CallRetargets,
}

impl Default for RetargetedLowerOpts<'_> {
    fn default() -> Self {
        Self {
            deps: &[],
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        }
    }
}

fn lower(
    interns: &Interns,
    name: &str,
    deps: &[&str],
    body: &Body,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
) -> String {
    lower_retargeted(
        interns,
        name,
        body,
        func,
        plan,
        region,
        RetargetedLowerOpts {
            deps,
            ..RetargetedLowerOpts::default()
        },
    )
}

fn lower_retargeted(
    interns: &Interns,
    name: &str,
    body: &Body,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    overrides: RetargetedLowerOpts<'_>,
) -> String {
    let RetargetedLowerOpts {
        deps,
        call_retargets,
    } = overrides;
    let opts = Opts::default();
    let name = JsName::new(name.to_owned());
    let summary = summary(deps);
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        call_retargets,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    match function::lower_raw(
        &input,
        func,
        plan,
        region,
        crate::lower::LoweringPhase::SizeProbe,
    ) {
        Ok(item) => jsast::stmt_to_string(&item.decl),
        Err(decline) => panic!("declined: {decline}"),
    }
}

fn straight(func: &Func) -> Region<BlockPayload, RScrut> {
    Region::Seq(vec![Region::Block(payload(func, 0, None)), Region::Return])
}

#[test]
fn arith_mix_matches_the_01_arith_golden() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let bb = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: a,
            r: bb,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let three = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let mul = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: sum,
            r: three,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let two = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let shl = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: mul,
            r: two,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let xor = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: shl,
            r: a,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(xor)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "a"), (1, "b")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "mix", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function mix(a, b) {\n  return Math.imul(a + b, 3) << 2 ^ a;\n}\n"
    );
}

#[test]
fn u8_arith_masks_and_shift_amounts_match_the_golden() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![U8, U8], U8));
    let x = b.param(U8, NO_ORIGIN);
    let y = b.param(U8, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: U8,
        },
        U8,
        NO_ORIGIN,
    );
    let three = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let shl = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: sum,
            r: three,
            ty: U8,
        },
        U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(shl)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x"), (1, "y")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "bytes", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function bytes(x, y) {\n  return (x + y & 255) << (3 & 7) & 255;\n}\n"
    );
}

/// `(r, o) = a.op(b)` returned whole: `p = op(a, b)` is the pair itself.
fn escaping_overflow(op: BinaryOp, ty: TypeId, pair: TypeId) -> Func {
    let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], pair));
    let x = b.param(ty, NO_ORIGIN);
    let y = b.param(ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let p = b.op(e, OpKind::Binary { op, l: x, r: y, ty }, pair, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(p)));
    b.finish()
}

/// `let (r, o) = a.op(b); (r, o)`: the pair `p` is only ever projected, and a fresh tuple of its
/// two fields is what leaves. Values: `a b p r o out`.
fn projected_overflow(op: BinaryOp, ty: TypeId, pair: TypeId) -> Func {
    let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], pair));
    let x = b.param(ty, NO_ORIGIN);
    let y = b.param(ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let p = b.op(e, OpKind::Binary { op, l: x, r: y, ty }, pair, NO_ORIGIN);
    let field = |b: &mut FuncBuilder, field, ty| {
        b.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field,
            },
            ty,
            NO_ORIGIN,
        )
    };
    let wrapped = field(&mut b, 0, ty);
    let overflowed = field(&mut b, 1, BOOL);
    let out = b.op(
        e,
        OpKind::Aggregate {
            ty: pair,
            variant: 0,
            active_field: None,
            fields: vec![wrapped, overflowed],
        },
        pair,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    b.finish()
}

/// One integer width the overflow tests sweep, with the types its pairs need.
#[derive(Clone, Copy)]
struct Width {
    element: TypeId,
    /// `(T, bool)`.
    pair: TypeId,
    /// `((T, bool),)`, a product holding a pair in a field.
    nest: TypeId,
    /// `&(T, bool)` and `*mut (T, bool)`.
    reference: TypeId,
    raw: TypeId,
    signed: bool,
    bits: u32,
}

impl Width {
    fn label(self) -> String {
        format!("{}{}", if self.signed { 'i' } else { 'u' }, self.bits)
    }
}

/// The test world plus every integer width the overflow tests sweep: `u32`, `i8`, `u8`, `u16`,
/// `i32`, `i64`, `u64`, in that order.
fn overflow_world() -> (Interns, Vec<Width>) {
    const I8: TypeId = TypeId(60);
    const U16: TypeId = TypeId(61);
    const U64: TypeId = TypeId(62);
    let mut interns = world();
    interns.intern_type(int(I8, true, 8));
    interns.intern_type(int(U16, false, 16));
    interns.intern_type(int(U64, false, 64));
    let mut widths = Vec::new();
    for (index, (element, signed, bits)) in [
        (U32, false, 32),
        (I8, true, 8),
        (U8, false, 8),
        (U16, false, 16),
        (I32, true, 32),
        (I64, true, 64),
        (U64, false, 64),
    ]
    .into_iter()
    .enumerate()
    {
        let id = |slot: u128| TypeId(100 + 10 * index as u128 + slot);
        let pair = if element == U32 { OVERFLOW } else { id(0) };
        if element != U32 {
            let mut descriptor = descriptor(pair, TypeKind::Tuple(vec![element, BOOL]), 16);
            descriptor.js.is_indirect = true;
            descriptor.js.needs_clone = true;
            descriptor.js.shape = mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Index(0), element),
                    field(FieldKey::Index(1), BOOL),
                ]),
            );
            interns.intern_type(descriptor);
        }
        let mut nest = descriptor(id(1), TypeKind::Tuple(vec![pair]), 16);
        nest.js.is_indirect = true;
        nest.js.needs_clone = true;
        nest.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![field(FieldKey::Index(0), pair)]),
        );
        interns.intern_type(nest);
        interns.intern_type(pointer(id(2), pair, PointerForm::Thin, false));
        interns.intern_type(pointer(id(3), pair, PointerForm::Thin, true));
        widths.push(Width {
            element,
            pair,
            nest: id(1),
            reference: id(2),
            raw: id(3),
            signed,
            bits,
        });
    }
    (interns, widths)
}

/// A Node program that runs lowered `(a, b) -> (T, bool)` functions over every pair of a width's
/// boundary values and compares each answer with Rust's own `overflowing_*`.
struct OverflowHarness {
    source: String,
}

impl OverflowHarness {
    fn new() -> Self {
        let mut source = String::from(
            "'use strict';\nconst assert = require('node:assert/strict');\nconst cases = [];\n\
             function keep(p) {\n  assert.ok(Array.isArray(p) && p.length === 2, \
             `keep got ${p}`);\n  return p;\n}\n",
        );
        source.push_str(&super::i64_pair::helper_preamble_js());
        Self { source }
    }

    /// Adds the function `js` (declaring `name`) and its cases for `op` at `width`.
    fn add(&mut self, name: &str, js: &str, op: BinaryOp, width: Width) {
        let Width { signed, bits, .. } = width;
        let (min, max): (i128, i128) = if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let half = 1i128 << (bits / 2);
        let edges = [min, min + 1, max - 1, max, -half, half - 1, half];
        let mut values: Vec<i128> = edges.into_iter().chain(-2..=2).collect();
        values.retain(|value| (min..=max).contains(value));
        let wrap = |value: i128| {
            let modulus = 1i128 << bits;
            let low = value.rem_euclid(modulus);
            if signed && low > max {
                low - modulus
            } else {
                low
            }
        };
        let literal = |value: i128| {
            if bits > 32 {
                format!("{value}n")
            } else {
                value.to_string()
            }
        };
        self.source.push_str(js);
        for &a in &values {
            for &b in &values {
                // A 64 bit product can leave `i128` too; it has overflowed either way, and
                // wrapping modulo 2^128 keeps the low bits.
                let (wrapped, overflowed) = match op {
                    BinaryOp::AddWithOverflow => (wrap(a + b), wrap(a + b) != a + b),
                    BinaryOp::SubWithOverflow => (wrap(a - b), wrap(a - b) != a - b),
                    _ => match a.checked_mul(b) {
                        Some(exact) => (wrap(exact), wrap(exact) != exact),
                        None => (wrap(a.wrapping_mul(b)), true),
                    },
                };
                self.source.push_str(&format!(
                    "cases.push(['{name}', {name}, {}, {}, {}, {overflowed}]);\n",
                    literal(a),
                    literal(b),
                    literal(wrapped),
                ));
            }
        }
    }

    /// Lowers `func` as `name` with `names` for its values and adds it.
    fn lower(
        &mut self,
        interns: &Interns,
        name: &str,
        func: &Func,
        names: &[(u32, &str)],
        op: BinaryOp,
        width: Width,
    ) -> String {
        let mut plan = plan_of(func, names);
        for (index, _) in func.cells.iter().enumerate() {
            plan.cell_names.insert(
                mires_jir_ssa::repr::CellId(index as u32),
                format!("c{index}"),
            );
        }
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(interns, name, &["keep"], &body, func, &plan, straight(func));
        self.add(name, &js, op, width);
        js
    }

    fn run(mut self) {
        self.source.push_str(
            "for (const [name, f, a, b, wrapped, overflowed] of cases) {\n  const [r, o] = f(a, b);\n  \
             assert.ok(r === wrapped && o === overflowed, `${name}(${a}, ${b}) = [${r}, ${o}], \
             want [${wrapped}, ${overflowed}]`);\n}\nconsole.log(cases.length);\n",
        );
        // The program is too long for an argument; it goes in on stdin.
        let output = test_node::run(test_node::Node::Stdin(&self.source))
            .expect("Node is required by the compiler semantic tests");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

const OVERFLOW_OPS: [(BinaryOp, &str); 3] = [
    (BinaryOp::AddWithOverflow, "add"),
    (BinaryOp::SubWithOverflow, "sub"),
    (BinaryOp::MulWithOverflow, "mul"),
];

#[test]
fn an_escaping_overflow_pair_is_an_array_without_a_closure() {
    let interns = world();
    let func = escaping_overflow(BinaryOp::AddWithOverflow, U32, OVERFLOW);
    let plan = plan_of(&func, &[(0, "a"), (1, "b")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a, b) {\n  let $t0, $t1;\n  return [$t1 = ($t0 = a + b) >>> 0, $t1 !== $t0];\n}\n"
    );
}

#[test]
fn an_escaping_32_bit_product_wraps_through_imul() {
    let interns = world();
    let func = escaping_overflow(BinaryOp::MulWithOverflow, U32, OVERFLOW);
    let plan = plan_of(&func, &[(0, "a"), (1, "b")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a, b) {\n  let $t0;\n  return [$t0 = Math.imul(a, b) >>> 0, $t0 !== a * b];\n}\n"
    );
}

#[test]
fn a_projected_overflow_pair_is_its_exact_result() {
    let (interns, widths) = overflow_world();
    let func = projected_overflow(BinaryOp::AddWithOverflow, I32, widths[4].pair);
    let plan = plan_of(&func, &[(0, "a"), (1, "b"), (2, "p"), (3, "r"), (4, "o")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a, b) {\n  let p, r, o;\n  p = a + b;\n  r = p | 0;\n  o = (p | 0) !== p;\n  return [r, o];\n}\n"
    );
}

#[test]
fn an_inline_projected_overflow_pair_binds_one_temporary() {
    let (mut interns, widths) = overflow_world();
    let func = one_half_overflow(BinaryOp::SubWithOverflow, widths[5], 1);
    let plan = plan_of(&func, &[(0, "a"), (1, "b")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a, b) {\n  let a$lo, a$hi, b$lo, b$hi, $t0, $t1, $t2;\n  a$lo = Number(BigInt.asIntN(32, a)) | 0;\n  a$hi = Number(BigInt.asIntN(32, a >> 32n)) | 0;\n  b$lo = Number(BigInt.asIntN(32, b)) | 0;\n  b$hi = Number(BigInt.asIntN(32, b >> 32n)) | 0;\n  $t0 = a$lo - b$lo | 0;\n  $t1 = a$lo >>> 0 < b$lo >>> 0 | 0;\n  $t2 = a$hi - b$hi - $t1 | 0;\n  return ((a$hi ^ b$hi) & (a$hi ^ $t2)) < 0;\n}\n"
    );
    // 128-bit integers remain BigInt-based and preserve the single-temporary v1 pattern.
    const I128: TypeId = TypeId(63);
    const I128_PAIR: TypeId = TypeId(64);
    interns.intern_type(int(I128, true, 128));
    let mut pair128 = descriptor(I128_PAIR, TypeKind::Tuple(vec![I128, BOOL]), 32);
    pair128.js.is_indirect = true;
    pair128.js.needs_clone = true;
    pair128.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![
            field(FieldKey::Index(0), I128),
            field(FieldKey::Index(1), BOOL),
        ]),
    );
    interns.intern_type(pair128);
    let func128 = one_half_overflow(
        BinaryOp::SubWithOverflow,
        Width {
            element: I128,
            pair: I128_PAIR,
            nest: I128_PAIR,
            reference: I128_PAIR,
            raw: I128_PAIR,
            signed: true,
            bits: 128,
        },
        1,
    );
    let plan128 = plan_of(&func128, &[(0, "a"), (1, "b")]);
    let body128 = body_of(fn_body_kind(), func128.sig.clone());
    let js128 = lower(
        &interns,
        "f128",
        &[],
        &body128,
        &func128,
        &plan128,
        straight(&func128),
    );
    assert_eq!(
        js128,
        "function f128(a, b) {\n  let $t0;\n  return BigInt.asIntN(128, $t0 = a - b) !== $t0;\n}\n"
    );
}

#[test]
fn a_32_bit_product_pair_is_built_when_both_halves_are_read() {
    let interns = world();
    let func = projected_overflow(BinaryOp::MulWithOverflow, U32, OVERFLOW);
    let plan = plan_of(&func, &[(0, "a"), (1, "b"), (2, "p"), (3, "r"), (4, "o")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert!(
        js.contains("p = [$t0 = Math.imul(a, b) >>> 0, $t0 !== a * b];")
            && js.contains("r = p[0];")
            && js.contains("o = p[1];"),
        "{js}"
    );
}

/// `a.op(b).<field>` alone, returned as a `bool` (`.1`) or `T` (`.0`).
fn one_half_overflow(op: BinaryOp, width: Width, half: u32) -> Func {
    let ty = width.element;
    let result = if half == 0 { ty } else { BOOL };
    let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], result));
    let x = b.param(ty, NO_ORIGIN);
    let y = b.param(ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let p = b.op(
        e,
        OpKind::Binary { op, l: x, r: y, ty },
        width.pair,
        NO_ORIGIN,
    );
    let read = b.op(
        e,
        OpKind::Field {
            base: p,
            variant: None,
            field: half,
        },
        result,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(read)));
    b.finish()
}

#[test]
fn a_32_bit_product_read_through_one_half_is_that_half_alone() {
    let (interns, widths) = overflow_world();
    let spell = |half, named: &[(u32, &str)]| {
        let func = one_half_overflow(BinaryOp::MulWithOverflow, widths[4], half);
        let plan = plan_of(&func, named);
        let body = body_of(fn_body_kind(), func.sig.clone());
        lower(&interns, "f", &[], &body, &func, &plan, straight(&func))
    };
    assert_eq!(
        spell(0, &[(0, "a"), (1, "b")]),
        "function f(a, b) {\n  return Math.imul(a, b);\n}\n"
    );
    assert_eq!(
        spell(1, &[(0, "a"), (1, "b")]),
        "function f(a, b) {\n  return Math.imul(a, b) !== a * b;\n}\n"
    );
    assert_eq!(
        spell(1, &[(0, "a"), (1, "b"), (2, "p")]),
        "function f(a, b) {\n  let p;\n  p = Math.imul(a, b) !== a * b;\n  return p;\n}\n"
    );
}

/// `let p = a.op(b); let q = p (Move or Copy); (q.0, p.1)`: a pair renamed or copied and then
/// only projected. Values: `a b p o q r out`.
fn aliased_overflow(op: BinaryOp, width: Width, copy: bool) -> Func {
    let Width {
        element: ty, pair, ..
    } = width;
    let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], pair));
    let x = b.param(ty, NO_ORIGIN);
    let y = b.param(ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let p = b.op(e, OpKind::Binary { op, l: x, r: y, ty }, pair, NO_ORIGIN);
    let projection = |b: &mut FuncBuilder, base, field, ty| {
        b.op(
            e,
            OpKind::Field {
                base,
                variant: None,
                field,
            },
            ty,
            NO_ORIGIN,
        )
    };
    let overflowed = projection(&mut b, p, 1, BOOL);
    let alias = if copy {
        OpKind::Copy(p)
    } else {
        OpKind::Move(p)
    };
    let q = b.op(e, alias, pair, NO_ORIGIN);
    let wrapped = projection(&mut b, q, 0, ty);
    let out = b.op(
        e,
        OpKind::Aggregate {
            ty: pair,
            variant: 0,
            active_field: None,
            fields: vec![wrapped, overflowed],
        },
        pair,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    b.finish()
}

#[test]
fn a_moved_or_copied_projected_pair_is_still_its_exact_result() {
    let (interns, widths) = overflow_world();
    for copy in [false, true] {
        let func = aliased_overflow(BinaryOp::AddWithOverflow, widths[4], copy);
        let plan = plan_of(
            &func,
            &[(0, "a"), (1, "b"), (2, "p"), (3, "o"), (4, "q"), (5, "r")],
        );
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(
            js,
            "function f(a, b) {\n  let p, o, q, r;\n  p = a + b;\n  o = (p | 0) !== p;\n  q = p;\n  \
             r = q | 0;\n  return [r, o];\n}\n",
            "copy: {copy}"
        );
    }
}

/// Every carried and built pair shape of every overflow operator at every width, under Node at
/// the boundary values against Rust's own `overflowing_*`: projected (both halves, carried as the
/// exact result or, for a 32 bit product, built), one half only, moved or copied, and escaping
/// whole.
#[test]
fn overflow_pairs_agree_with_rust_at_every_width() {
    let (interns, widths) = overflow_world();
    let mut harness = OverflowHarness::new();
    let projected: &[(u32, &str)] = &[(0, "a"), (1, "b"), (2, "p"), (3, "r"), (4, "o")];
    let aliased: &[(u32, &str)] = &[(0, "a"), (1, "b"), (2, "p"), (3, "o"), (4, "q"), (5, "r")];
    for width in widths {
        for (op, spelled) in OVERFLOW_OPS {
            let label = format!("{spelled}_{}", width.label());
            for (shape, func, names) in [
                (
                    "projected",
                    projected_overflow(op, width.element, width.pair),
                    projected,
                ),
                (
                    "escaping",
                    escaping_overflow(op, width.element, width.pair),
                    projected,
                ),
                ("moved", aliased_overflow(op, width, false), aliased),
                ("copied", aliased_overflow(op, width, true), aliased),
            ] {
                harness.lower(
                    &interns,
                    &format!("{label}_{shape}"),
                    &func,
                    names,
                    op,
                    width,
                );
            }
            // One half alone, wrapped back into a pair beside the half the reference computes.
            for half in [0, 1] {
                let func = one_half_overflow(op, width, half);
                let name = format!("{label}_half{half}");
                let plan = plan_of(&func, &[(0, "a"), (1, "b")]);
                let body = body_of(fn_body_kind(), func.sig.clone());
                let js = lower(&interns, &name, &[], &body, &func, &plan, straight(&func));
                let reference = format!("{label}_projected");
                let wrapper = if half == 0 {
                    format!("function {name}$w(a, b) {{ return [{name}(a, b), {reference}(a, b)[1]]; }}\n")
                } else {
                    format!("function {name}$w(a, b) {{ return [{reference}(a, b)[0], {name}(a, b)]; }}\n")
                };
                harness.add(&format!("{name}$w"), &format!("{js}{wrapper}"), op, width);
            }
        }
    }
    harness.run();
}

/// A chain of aliases whose blocks are not in dominance order: the block that comes last in
/// control flow is stored first and holds `r = move q; s = copy r` and both projections, while
/// the block stored after it holds the overflow op and `q = move p`. One pass over the blocks sees
/// `r` and `s` before `q` joins the family, so the family must be found by a fixpoint; a carrier
/// committed for only part of the chain would be projected as if it were a pair.
#[test]
fn an_alias_chain_is_one_family_whatever_the_block_order() {
    let (interns, widths) = overflow_world();
    let mut harness = OverflowHarness::new();
    for width in widths {
        for (op, spelled) in OVERFLOW_OPS {
            let Width {
                element: ty, pair, ..
            } = width;
            let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], pair));
            let x = b.param(ty, NO_ORIGIN);
            let y = b.param(ty, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let last = b.block();
            let middle = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(middle)));
            let p = b.op(
                middle,
                OpKind::Binary { op, l: x, r: y, ty },
                pair,
                NO_ORIGIN,
            );
            let q = b.op(middle, OpKind::Move(p), pair, NO_ORIGIN);
            b.terminate(middle, RTerm::Goto(BlockTarget::bare(last)));
            let r = b.op(last, OpKind::Move(q), pair, NO_ORIGIN);
            let s = b.op(last, OpKind::Copy(r), pair, NO_ORIGIN);
            let wrapped = b.op(
                last,
                OpKind::Field {
                    base: s,
                    variant: None,
                    field: 0,
                },
                ty,
                NO_ORIGIN,
            );
            let overflowed = b.op(
                last,
                OpKind::Field {
                    base: r,
                    variant: None,
                    field: 1,
                },
                BOOL,
                NO_ORIGIN,
            );
            let out = b.op(
                last,
                OpKind::Aggregate {
                    ty: pair,
                    variant: 0,
                    active_field: None,
                    fields: vec![wrapped, overflowed],
                },
                pair,
                NO_ORIGIN,
            );
            b.terminate(last, RTerm::Return(Some(out)));
            let func = b.finish();
            let plan = plan_of(
                &func,
                &[
                    (0, "a"),
                    (1, "b"),
                    (2, "p"),
                    (3, "q"),
                    (4, "r"),
                    (5, "s"),
                    (6, "w"),
                    (7, "o"),
                ],
            );
            let region = Region::Seq(vec![
                Region::Block(payload(&func, 0, None)),
                Region::Block(payload(&func, middle.0, None)),
                Region::Block(payload(&func, last.0, None)),
                Region::Return,
            ]);
            let name = format!("{spelled}_{}_out_of_order", width.label());
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js = lower(&interns, &name, &[], &body, &func, &plan, region);
            harness.add(&name, &js, op, width);
        }
    }
    harness.run();
}

/// How a pair escapes in [`escaping_use`]: each is a use `carried_overflow_pairs` must refuse.
#[derive(Clone, Copy, Debug)]
enum Escape {
    /// `q = keep(p)`, a call argument.
    Call,
    /// `w = (p,)` and `q = w.0`, an aggregate field.
    Aggregate,
    /// `c = p; q = c`, a store to a cell.
    CellStore,
    /// `w = (seed,); w.0 = p; q = w.0`, a field store.
    SetField,
    /// `c = seed; *&mut c = p; q = c`, a store through a pointer.
    StoreThrough,
    /// `q = *&p`, a reference view.
    Borrow,
    /// `q = *(&raw const p)`, a raw view.
    Raw,
    /// `q = copy p; keep(q)`, a copy whose own use escapes.
    CopyThenCall,
}

impl Escape {
    const ALL: [Escape; 8] = [
        Escape::Call,
        Escape::Aggregate,
        Escape::CellStore,
        Escape::SetField,
        Escape::StoreThrough,
        Escape::Borrow,
        Escape::Raw,
        Escape::CopyThenCall,
    ];
}

/// `let p = a.op(b); let o = p.1; let q = <p through escape>; (q.0, o)`, with the plan's names.
/// The projection `o` makes `p` a pair that would be carried if the escape were not seen.
fn escaping_use(
    op: BinaryOp,
    width: Width,
    escape: Escape,
    keep: StrId,
) -> (Func, Vec<(u32, String)>) {
    let Width {
        element: ty,
        pair,
        nest,
        reference,
        raw,
        ..
    } = width;
    let mut b = FuncBuilder::new(item(1), signature(vec![ty, ty], pair));
    let x = b.param(ty, NO_ORIGIN);
    let y = b.param(ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let p = b.op(e, OpKind::Binary { op, l: x, r: y, ty }, pair, NO_ORIGIN);
    let field = |b: &mut FuncBuilder, base, field, ty| {
        b.op(
            e,
            OpKind::Field {
                base,
                variant: None,
                field,
            },
            ty,
            NO_ORIGIN,
        )
    };
    let call = |b: &mut FuncBuilder, arg| {
        b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(9),
                    link_name: keep,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            pair,
            NO_ORIGIN,
        )
    };
    let overflowed = field(&mut b, p, 1, BOOL);
    // A pair value distinct from `p`, for the stores to overwrite.
    let seed = |b: &mut FuncBuilder| {
        b.op(
            e,
            OpKind::Aggregate {
                ty: pair,
                variant: 0,
                active_field: None,
                fields: vec![x, overflowed],
            },
            pair,
            NO_ORIGIN,
        )
    };
    let nested = |b: &mut FuncBuilder, inner| {
        b.op(
            e,
            OpKind::Aggregate {
                ty: nest,
                variant: 0,
                active_field: None,
                fields: vec![inner],
            },
            nest,
            NO_ORIGIN,
        )
    };
    let q = match escape {
        Escape::Call => call(&mut b, p),
        Escape::Aggregate => {
            let w = nested(&mut b, p);
            field(&mut b, w, 0, pair)
        }
        Escape::CellStore => {
            let cell = b.cell(pair, false, NO_ORIGIN);
            b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(e, OpKind::CellStore { cell, v: p }, NO_ORIGIN);
            b.op(e, OpKind::CellLoad(cell), pair, NO_ORIGIN)
        }
        Escape::SetField => {
            let start = seed(&mut b);
            let w = nested(&mut b, start);
            b.effect(
                e,
                OpKind::SetField {
                    base: w,
                    variant: None,
                    field: 0,
                    v: p,
                },
                NO_ORIGIN,
            );
            field(&mut b, w, 0, pair)
        }
        Escape::StoreThrough => {
            let start = seed(&mut b);
            let cell = b.cell(pair, true, NO_ORIGIN);
            b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(e, OpKind::CellStore { cell, v: start }, NO_ORIGIN);
            let slot = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![],
                    mutable: true,
                },
                reference,
                NO_ORIGIN,
            );
            b.effect(e, OpKind::StoreThrough { ptr: slot, v: p }, NO_ORIGIN);
            b.op(e, OpKind::CellLoad(cell), pair, NO_ORIGIN)
        }
        Escape::Borrow | Escape::Raw => {
            let (kind, ty) = match escape {
                Escape::Borrow => (
                    OpKind::BorrowView {
                        root: Root::Value(p),
                        path: vec![],
                        mutable: false,
                    },
                    reference,
                ),
                _ => (
                    OpKind::RawView {
                        root: Root::Value(p),
                        path: vec![],
                        mutable: false,
                    },
                    raw,
                ),
            };
            let view = b.op(e, kind, ty, NO_ORIGIN);
            b.op(e, OpKind::Deref(view), pair, NO_ORIGIN)
        }
        Escape::CopyThenCall => {
            let copy = b.op(e, OpKind::Copy(p), pair, NO_ORIGIN);
            call(&mut b, copy)
        }
    };
    let wrapped = field(&mut b, q, 0, ty);
    let out = b.op(
        e,
        OpKind::Aggregate {
            ty: pair,
            variant: 0,
            active_field: None,
            fields: vec![wrapped, overflowed],
        },
        pair,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    // Every value but a view is named, so a value used twice is never spelled twice.
    let special = [(p, "p"), (overflowed, "o"), (q, "q"), (wrapped, "r")];
    let names = func.blocks[RBlockId(0)]
        .all_ops()
        .filter(|op| !matches!(op.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }))
        .filter_map(|op| op.result)
        .map(|v| {
            let name = special
                .iter()
                .find(|(value, _)| *value == v)
                .map_or_else(|| format!("v{}", v.0), |(_, name)| (*name).to_owned());
            (v.0, name)
        })
        .chain([(x.0, "a".to_owned()), (y.0, "b".to_owned())])
        .collect();
    (func, names)
}

/// A pair that escapes through a call argument, an aggregate field, a store (to a cell, a field,
/// through a pointer), a view (reference or raw) or a copy that escapes in turn is built as a
/// real array — even though it is also projected — and still agrees with Rust under Node.
#[test]
fn an_overflow_pair_that_escapes_through_any_use_is_built() {
    let (mut interns, widths) = overflow_world();
    let keep = interns.intern_str("keep");
    let mut harness = OverflowHarness::new();
    for width in widths {
        for (op, spelled) in OVERFLOW_OPS {
            for escape in Escape::ALL {
                let (func, names) = escaping_use(op, width, escape, keep);
                let names: Vec<(u32, &str)> =
                    names.iter().map(|(v, name)| (*v, name.as_str())).collect();
                let name = format!("{spelled}_{}_{escape:?}", width.label());
                let js = harness.lower(&interns, &name, &func, &names, op, width);
                let built = if width.bits == 64 {
                    js.contains("p = [BigInt(")
                } else {
                    js.contains("p = [$t")
                };
                assert!(built, "{name}: the escaping pair must be built\n{js}");
            }
        }
    }
    harness.run();
}

#[test]
fn bigint_and_float_and_casts_spell_as_v1() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I64, I32, F32], I64));
    let a = b.param(I64, NO_ORIGIN);
    let n = b.param(I32, NO_ORIGIN);
    let f = b.param(F32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    // `a << n` with a number amount on a BigInt.
    let shl = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: a,
            r: n,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    // `n as i64`.
    let widened = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: n,
            from: I32,
            to: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: shl,
            r: widened,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    // `f * f` at f32, `as i64`.
    let sq = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: f,
            r: f,
            ty: F32,
        },
        F32,
        NO_ORIGIN,
    );
    let fi = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::FloatToInt,
            v: sq,
            from: F32,
            to: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let total = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: sum,
            r: fi,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let neg = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::Neg,
            v: total,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(neg)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "a"), (1, "n"), (2, "f")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "g", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function g(a, n, f) {\n  let a$lo, a$hi, $t0, $t1, $t2, $t3, $t4, $t5, $t6;\n  a$lo = Number(BigInt.asIntN(32, a)) | 0;\n  a$hi = Number(BigInt.asIntN(32, a >> 32n)) | 0;\n  $t0 = n & 63;\n  $t1 = n | 0;\n  $t2 = ($t0 & 32) !== 0 ? 0 : a$lo << $t0;\n  $t3 = $t2 + $t1 | 0;\n  $t4 = $__mires_i64_f2i(Math.fround(f * f), true);\n  $t5 = $__mires_i64_hi;\n  $t6 = -($t3 - $t4 | 0) | 0;\n  return BigInt(~(((($t0 & 32) !== 0 ? a$lo << $t0 : a$hi << $t0 | a$lo >>> 1 >>> 31 - $t0) + ($t1 >> 31) + ($t3 >>> 0 < $t2 >>> 0 | 0) | 0) - $t5 - ($t3 >>> 0 < $t4 >>> 0 | 0) | 0) + ($t6 === 0 | 0) | 0) << 32n | BigInt($t6 >>> 0);\n}\n"
    );
    // 128-bit integers continue to lower to BigInt arithmetic like v1.
    let mut interns128 = world();
    const I128: TypeId = TypeId(63);
    interns128.intern_type(int(I128, true, 128));
    let mut b128 = FuncBuilder::new(item(1), signature(vec![I128, I32, F32], I128));
    let a128 = b128.param(I128, NO_ORIGIN);
    let n128 = b128.param(I32, NO_ORIGIN);
    let f128 = b128.param(F32, NO_ORIGIN);
    let e128 = FuncBuilder::ENTRY;
    let shl128 = b128.op(
        e128,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: a128,
            r: n128,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let widened128 = b128.op(
        e128,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: n128,
            from: I32,
            to: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let sum128 = b128.op(
        e128,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: shl128,
            r: widened128,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let sq128 = b128.op(
        e128,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: f128,
            r: f128,
            ty: F32,
        },
        F32,
        NO_ORIGIN,
    );
    let fi128 = b128.op(
        e128,
        OpKind::Cast {
            kind: CastKind::FloatToInt,
            v: sq128,
            from: F32,
            to: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let total128 = b128.op(
        e128,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: sum128,
            r: fi128,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let neg128 = b128.op(
        e128,
        OpKind::Unary {
            op: UnaryOp::Neg,
            v: total128,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    b128.terminate(e128, RTerm::Return(Some(neg128)));
    let func128 = b128.finish();
    let plan128 = plan_of(&func128, &[(0, "a"), (1, "n"), (2, "f")]);
    let body128 = body_of(fn_body_kind(), func128.sig.clone());
    let js128 = lower(
        &interns128,
        "g128",
        &[],
        &body128,
        &func128,
        &plan128,
        straight(&func128),
    );
    assert_eq!(
        js128,
        "function g128(a, n, f) {\n  return BigInt.asIntN(128, -BigInt.asIntN(128, BigInt.asIntN(128, BigInt.asIntN(128, a << (BigInt(n) & 127n)) + BigInt(n | 0)) - __rt.f2i_big(Math.fround(f * f), 128, true)));\n}\n"
    );
}

/// `a >> 33u32` at i128 (`IntRepr::BigInt`), lowered as phase C lowers it with BigInt constants
/// hoisted, and as every other lowering (the cost trials, `js-ecma-target=latest`) lowers it.
#[test]
fn a_hoisting_lowering_names_its_bigint_constants_and_widens_constant_shift_amounts() {
    let mut interns = world();
    const I128: TypeId = TypeId(63);
    interns.intern_type(int(I128, true, 128));
    let mut b = FuncBuilder::new(item(1), signature(vec![I128], I128));
    let a = b.param(I128, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let amount = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 33,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let shifted = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shr,
            l: a,
            r: amount,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(shifted)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "a")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let names =
        crate::lower::bigint::BigIntNames::allocate(&std::collections::BTreeMap::new(), &[])
            .expect("an empty program spells no prefix");
    let opts = Opts::default();
    let name = JsName::new("g".to_owned());
    let summary = summary(&[]);
    let lowered = |bigints| {
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: super::host::EMPTY_ITEMS,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &super::unsize::EMPTY_VTABLES,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let _phase_2 = crate::lower::LoweringPhase::Final { abi: None, bigints };
        let input = LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_2,
            ascii: None,
        };
        match function::lower_raw(&input, &func, &plan, straight(&func), _phase_2) {
            Ok(item) => item,
            Err(decline) => panic!("declined: {decline}"),
        }
    };

    let inline = lowered(None);
    assert_eq!(
        jsast::stmt_to_string(&inline.decl),
        "function g(a) {\n  return BigInt.asIntN(128, a >> (BigInt(33) & 127n));\n}\n"
    );
    assert!(inline.bigints.is_empty());

    let hoisted = lowered(Some(&names));
    assert_eq!(
        jsast::stmt_to_string(&hoisted.decl),
        "function g(a) {\n  return BigInt.asIntN(128, a >> (($BI_ok ? $BI_33 : $BI_no()) & $BI_127));\n}\n"
    );
    assert_eq!(
        hoisted.bigints,
        std::collections::BTreeSet::from(["127".to_owned(), "33".to_owned()])
    );
    // The bindings, the `BigInt` test and the throwing function are references like any other,
    // which is what the lane driver prepares.
    for name in ["$BI_33", "$BI_127", "$BI_ok", "$BI_no"] {
        assert!(
            hoisted.refs.contains(&JsName::new(name.to_owned())),
            "{name}"
        );
    }
}

#[test]
fn enum_switch_matches_the_18_enum_shapes_golden() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![SHAPE], I32));
    let s = b.param(SHAPE, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let d = b.op(e, OpKind::Discriminant(s), ISIZE, NO_ORIGIN);
    let (b1, b2, b3, b4, b5, b6) = (
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
    );
    let ret = b.block_param(b6, I32, NO_ORIGIN);
    b.terminate(
        e,
        RTerm::Switch {
            scrut: d,
            scrut_ty: ISIZE,
            cases: vec![
                SwitchCase::bare(0, b1),
                SwitchCase::bare(1, b2),
                SwitchCase::bare(2, b3),
                SwitchCase::bare(3, b4),
            ],
            default: BlockTarget::bare(b5),
        },
    );
    let zero = b.op(
        b1,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.terminate(b1, RTerm::Goto(BlockTarget::new(b6, vec![zero])));
    let n = b.op(
        b2,
        OpKind::Field {
            base: s,
            variant: Some(1),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(b2, RTerm::Goto(BlockTarget::new(b6, vec![n])));
    let p0 = b.op(
        b3,
        OpKind::Field {
            base: s,
            variant: Some(2),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    let p1 = b.op(
        b3,
        OpKind::Field {
            base: s,
            variant: Some(2),
            field: 1,
        },
        I32,
        NO_ORIGIN,
    );
    let sum = b.op(
        b3,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: p0,
            r: p1,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(b3, RTerm::Goto(BlockTarget::new(b6, vec![sum])));
    let w = b.op(
        b4,
        OpKind::Field {
            base: s,
            variant: Some(3),
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    let h = b.op(
        b4,
        OpKind::Field {
            base: s,
            variant: Some(3),
            field: 1,
        },
        I32,
        NO_ORIGIN,
    );
    let area = b.op(
        b4,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: w,
            r: h,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(b4, RTerm::Goto(BlockTarget::new(b6, vec![area])));
    b.terminate(b5, RTerm::Unreachable);
    b.terminate(b6, RTerm::Return(Some(ret)));
    let func = b.finish();
    let mut plan = plan_of(&func, &[(0, "s"), (ret.0, "_0")]);
    plan.tag_values.insert(d);
    for (from, src) in [(b1, zero), (b2, n), (b3, sum), (b4, area)] {
        plan.copies.insert(
            EdgeKey::goto(from),
            vec![EdgeCopy {
                dst: CopyOperand::Value(ret),
                src: CopyOperand::Value(src),
            }],
        );
    }
    let scrut = RScrut::Value {
        value: d,
        ty: ISIZE,
        tag_enum: Some(SHAPE),
    };
    let arm = |func: &Func, block: RBlockId, value: u128| SwitchArm {
        values: CaseValues::single(plan::encode(&interns.types, ISIZE, value)),
        body: Region::Seq(vec![
            Region::Block(payload(func, block.0, Some((block.0, b6.0)))),
            Region::Break(None),
        ]),
    };
    let region = Region::Seq(vec![
        Region::Block(payload(&func, 0, None)),
        Region::Switch {
            scrut: Scrut::Payload(scrut),
            arms: vec![
                arm(&func, b1, 0),
                arm(&func, b2, 1),
                arm(&func, b3, 2),
                arm(&func, b4, 3),
            ],
            default: Box::new(Region::Unreachable),
            label: None,
        },
        Region::Block(payload(&func, b6.0, None)),
        Region::Return,
    ]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "area", &[], &body, &func, &plan, region);
    assert_eq!(
        js,
        "function area(s) {\n  let _0;\n  switch (s.TAG) {\n    case \"Nothing\":\n      _0 = 0;\n      break;\n    case \"Num\":\n      _0 = s._0;\n      break;\n    case \"Pair\":\n      _0 = s._0 + s._1 | 0;\n      break;\n    case \"Named\":\n      _0 = Math.imul(s.w, s.h);\n      break;\n    default:\n      throw __rt.abort_error(new Error(\"mires: entered unreachable code\"));\n  }\n  return _0;\n}\n"
    );
}

#[test]
fn fieldless_tag_and_number_enums_switch_on_the_value() {
    let interns = world();
    // `is_not_zero(s: Sign) -> bool`: `switch (s) { case "Zero": .. case "Neg": case "Pos": .. }`.
    let mut b = FuncBuilder::new(item(1), signature(vec![SIGN], BOOL));
    let s = b.param(SIGN, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let d = b.op(e, OpKind::Discriminant(s), ISIZE, NO_ORIGIN);
    let (b1, b2, b3, b4) = (b.block(), b.block(), b.block(), b.block());
    let ret = b.block_param(b4, BOOL, NO_ORIGIN);
    b.terminate(
        e,
        RTerm::Switch {
            scrut: d,
            scrut_ty: ISIZE,
            cases: vec![
                SwitchCase::bare(1, b1),
                SwitchCase::bare(0, b2),
                SwitchCase::bare(2, b2),
            ],
            default: BlockTarget::bare(b3),
        },
    );
    let f = b.op(
        b1,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(b1, RTerm::Goto(BlockTarget::new(b4, vec![f])));
    let t = b.op(
        b2,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(b2, RTerm::Goto(BlockTarget::new(b4, vec![t])));
    b.terminate(b3, RTerm::Unreachable);
    b.terminate(b4, RTerm::Return(Some(ret)));
    let func = b.finish();
    let mut plan = plan_of(&func, &[(0, "s"), (ret.0, "_0")]);
    plan.tag_values.insert(d);
    for (from, src) in [(b1, f), (b2, t)] {
        plan.copies.insert(
            EdgeKey::goto(from),
            vec![EdgeCopy {
                dst: CopyOperand::Value(ret),
                src: CopyOperand::Value(src),
            }],
        );
    }
    let scrut = RScrut::Value {
        value: d,
        ty: ISIZE,
        tag_enum: Some(SIGN),
    };
    let enc = |v: u128| plan::encode(&interns.types, ISIZE, v);
    let region = Region::Seq(vec![
        Region::Block(payload(&func, 0, None)),
        Region::Switch {
            scrut: Scrut::Payload(scrut),
            arms: vec![
                SwitchArm {
                    values: CaseValues::single(enc(1)),
                    body: Region::Seq(vec![
                        Region::Block(payload(&func, b1.0, Some((b1.0, b4.0)))),
                        Region::Break(None),
                    ]),
                },
                SwitchArm {
                    values: CaseValues::new(enc(0), vec![enc(2)]),
                    body: Region::Seq(vec![
                        Region::Block(payload(&func, b2.0, Some((b2.0, b4.0)))),
                        Region::Break(None),
                    ]),
                },
            ],
            default: Box::new(Region::Unreachable),
            label: None,
        },
        Region::Block(payload(&func, b4.0, None)),
        Region::Return,
    ]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "is_not_zero", &[], &body, &func, &plan, region);
    assert_eq!(
        js,
        "function is_not_zero(s) {\n  let _0;\n  switch (s) {\n    case \"Zero\":\n      _0 = false;\n      break;\n    case \"Neg\":\n    case \"Pos\":\n      _0 = true;\n      break;\n    default:\n      throw __rt.abort_error(new Error(\"mires: entered unreachable code\"));\n  }\n  return _0;\n}\n"
    );

    // A `Number` enum's discriminant is the value; a `Discriminant` not listed as a tag is the
    // number, which for a `Number` enum is the value too.
    let mut b = FuncBuilder::new(item(1), signature(vec![LETTER], I32));
    let l = b.param(LETTER, NO_ORIGIN);
    let d = b.op(e, OpKind::Discriminant(l), U8, NO_ORIGIN);
    let widened = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: d,
            from: U8,
            to: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(widened)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "l")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "num", &[], &body, &func, &plan, straight(&func));
    assert_eq!(js, "function num(l) {\n  return l;\n}\n");
}

#[test]
fn if_and_while_regions_spell_tests_and_loops() {
    use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};

    let mut interns = world();
    let source = one_fact(&mut interns, "count.rs", 42, 4);
    let origins = OriginTable {
        origins: IndexVec::from(vec![Origin {
            kind: OriginKind::Statement,
            source: Some(source),
            local_name: None,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: IndexVec::new(),
        locals: IndexVec::new(),
        item_path: interns.intern_str("count"),
        root: None,
    };
    // `fn count(n: i32) -> i32 { let mut i = 0; while i < n { i = i + 1 } i }`
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let n = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let zero = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let (head, body_block, exit) = (b.block(), b.block(), b.block());
    let i = b.block_param(head, I32, NO_ORIGIN);
    b.terminate(e, RTerm::Goto(BlockTarget::new(head, vec![zero])));
    let lt = b.op(
        head,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: n,
            ty: I32,
        },
        BOOL,
        OriginId(0),
    );
    b.terminate(
        head,
        RTerm::Switch {
            scrut: lt,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body_block),
        },
    );
    let one = b.op(
        body_block,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let next = b.op(
        body_block,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(body_block, RTerm::Goto(BlockTarget::new(head, vec![next])));
    b.terminate(exit, RTerm::Return(Some(i)));
    let func = b.finish();
    let mut plan = plan_of(&func, &[(0, "n"), (i.0, "i")]);
    plan.copies.insert(
        EdgeKey::goto(e),
        vec![EdgeCopy {
            dst: CopyOperand::Value(i),
            src: CopyOperand::Value(zero),
        }],
    );
    plan.copies.insert(
        EdgeKey::goto(body_block),
        vec![EdgeCopy {
            dst: CopyOperand::Value(i),
            src: CopyOperand::Value(next),
        }],
    );
    let region = || {
        Region::Seq(vec![
            Region::Block(payload(&func, 0, Some((0, head.0)))),
            Region::Loop {
                label: None,
                body: Box::new(Region::Seq(vec![
                    Region::Block(payload(&func, head.0, None)),
                    Region::If {
                        scrut: Scrut::Payload(RScrut::Value {
                            value: lt,
                            ty: BOOL,
                            tag_enum: None,
                        }),
                        test: Test::IsTrue,
                        then_: Box::new(Region::Seq(vec![
                            Region::Block(payload(
                                &func,
                                body_block.0,
                                Some((body_block.0, head.0)),
                            )),
                            Region::Continue(None),
                        ])),
                        else_: Box::new(Region::Break(None)),
                    },
                ])),
            },
            Region::Block(payload(&func, exit.0, None)),
            Region::Return,
        ])
    };
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "count", &[], &body, &func, &plan, region());
    assert_eq!(
        js,
        "function count(n) {\n  let i;\n  i = 0;\n  while (i < n) {\n    i = i + 1 | 0;\n    continue;\n  }\n  return i;\n}\n"
    );
    let opts = crate::opts::Opts::default().with_source_map(true);
    let name = JsName::new("count".to_owned());
    let summary = summary(&[]);
    let _plans_3 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let _phase_3 = crate::lower::LoweringPhase::Final {
        abi: None,
        bigints: None,
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: Some(&origins),
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_3,
        ascii: None,
    };
    let lowered =
        function::lower_raw(&input, &func, &plan, region(), _phase_3).expect("lowers with maps");
    let (mapped, mappings) =
        jsast::program_to_string_mapped(&[lowered.decl], BTreeMap::new(), None);
    assert_eq!(
        mapped, js,
        "source markers must not change the emitted program"
    );
    let condition = mappings
        .iter()
        .find(|mapping| {
            mapping.loc.file.as_ref() == "count.rs"
                && mapping.loc.line == 42
                && mapping.loc.col == 4
        })
        .expect("the fused while condition retains its source");
    assert!(mapped
        .lines()
        .nth(condition.gen_line as usize)
        .unwrap()
        .contains("while (i < n)"));
}

#[test]
fn pointer_bump_and_nth_match_the_14_pointers_golden() {
    let interns = world();
    // `bump(target: &mut i32, by: i32) { *target = *target + by }`
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_I32, I32], UNIT));
    let target = b.param(REF_I32, NO_ORIGIN);
    let by = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let read = b.op(e, OpKind::Deref(target), I32, NO_ORIGIN);
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: read,
            r: by,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::StoreThrough {
            ptr: target,
            v: sum,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "target"), (1, "by")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "bump", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function bump(target, by) {\n  target.$b[target.$o] = target.$b[target.$o] + by | 0;\n}\n"
    );

    // `nth(base: *const i32, index: usize) -> i32 { *base.add(index) }`
    let mut b = FuncBuilder::new(item(1), signature(vec![RAW_I32, USIZE], I32));
    let base = b.param(RAW_I32, NO_ORIGIN);
    let index = b.param(USIZE, NO_ORIGIN);
    let moved = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: base,
            r: index,
            ty: RAW_I32,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    let read = b.op(e, OpKind::Deref(moved), I32, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(read)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "base"), (1, "index")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "nth", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function nth(base, index) {\n  return base.$b[base.$o + index];\n}\n"
    );
}

#[test]
fn a_private_version_retargets_only_the_direct_call_spelling() {
    let mut interns = world();
    let original = interns.intern_str("callee$h1");
    let target = item(2);
    let mut b = FuncBuilder::new(item(1), signature(Vec::new(), UNIT));
    let entry = FuncBuilder::ENTRY;
    b.effect(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: target,
                link_name: original,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Return(None));
    let func = b.finish();
    let plan = plan_of(&func, &[]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let retargets = BTreeMap::from([(target, JsName::new("callee$h1$n1".to_owned()))]);

    let js = lower_retargeted(
        &interns,
        "caller$h2",
        &body,
        &func,
        &plan,
        straight(&func),
        RetargetedLowerOpts {
            deps: &["callee$h1$n1"],
            call_retargets: &retargets,
        },
    );
    assert!(js.contains("callee$h1$n1()"), "{js}");
    assert!(!js.contains("callee$h1()"), "{js}");
}

#[test]
fn cells_slots_and_direct_calls_match_the_14_pointers_entry() {
    let interns = world();
    // `let mut value = 1; bump(&mut value, 41); print_i32(value); let base = &arr[i]; ..`
    let mut b = FuncBuilder::new(item(1), signature(vec![], UNIT));
    let e = FuncBuilder::ENTRY;
    let cell = b.cell(I32, true, NO_ORIGIN);
    b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::CellStore { cell, v: one }, NO_ORIGIN);
    let slot = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: vec![],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let forty_one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 41,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let bump = interns.str(StrId(0)).map(|_| ()).is_some();
    let _ = bump;
    let mut interns = interns;
    let bump_name = interns.intern_str("x14_pointers$bump$h2b40639afb54a27c");
    let print_name = interns.intern_str("x14_pointers$mini_core$print_i32$hf678a2c85ecff833");
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: bump_name,
            },
            args: vec![slot, forty_one],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let load = b.op(e, OpKind::CellLoad(cell), I32, NO_ORIGIN);
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: print_name,
            },
            args: vec![load],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    // `let base = &arr[_10]` with `arr = [10, 20, 30, 40]` and the bounds check.
    let arr = b.op(
        e,
        OpKind::Const(ConstTree::Aggregate(
            [10u128, 20, 30, 40]
                .iter()
                .map(|v| ConstTree::Scalar {
                    bits: *v,
                    width: mires_object::jir::types::IntWidth::W32,
                })
                .collect(),
        )),
        ARRAY,
        NO_ORIGIN,
    );
    let i = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let four = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let lt = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: four,
            ty: USIZE,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: lt,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: four,
                index: i,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let base = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: vec![Proj::Index(i)],
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let mut plan = plan_of(&func, &[(i.0, "_10"), (base.0, "base")]);
    plan.cell_names.insert(cell, "value".to_owned());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let deps = [
        "x14_pointers$bump$h2b40639afb54a27c",
        "x14_pointers$mini_core$panic_bounds_check$h25e30b2ab8a7433d",
        "x14_pointers$mini_core$print_i32$hf678a2c85ecff833",
    ];
    // Without an origin table there is no source fact for the panic location: the assert declines.
    let opts = Opts::default();
    let name = JsName::new("rust_entry".to_owned());
    let summary = summary(&deps);
    let _plans_4 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_4,
        ascii: None,
    };
    let err = function::lower_raw(
        &input,
        &func,
        &plan,
        straight(&func),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .err()
    .expect("declines");
    assert!(err.to_string().contains("no source fact"), "{err}");

    // With the panic function absent from the deps the assert is the shim abort, and the rest
    // is the golden's shape.
    let deps = [
        "x14_pointers$bump$h2b40639afb54a27c",
        "x14_pointers$mini_core$print_i32$hf678a2c85ecff833",
    ];
    let js = lower(
        &interns,
        "rust_entry",
        &deps,
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert_eq!(
        js,
        "function rust_entry() {\n  let _10, base, value = [];\n  value[0] = 1;\n  x14_pointers$bump$h2b40639afb54a27c({ $b: value, $o: 0 }, 41);\n  x14_pointers$mini_core$print_i32$hf678a2c85ecff833(value[0]);\n  _10 = 0;\n  if (!(_10 < 4)) {\n    __rt.js_abort(\"index out of bounds\");\n  }\n  base = { $b: [10, 20, 30, 40], $o: _10 };\n}\n"
    );
}

#[test]
fn struct_aggregates_fields_and_copies() {
    let interns = world();
    // `fn f(p: &Point) -> Point { let q = *p; Point { x: q.y, y: q.x } }`
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], POINT));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let deref = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let q = b.op(e, OpKind::Copy(deref), POINT, NO_ORIGIN);
    let qy = b.op(
        e,
        OpKind::Field {
            base: q,
            variant: None,
            field: 1,
        },
        I32,
        NO_ORIGIN,
    );
    let qx = b.op(
        e,
        OpKind::Field {
            base: q,
            variant: None,
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    let built = b.op(
        e,
        OpKind::Aggregate {
            ty: POINT,
            variant: 0,
            active_field: None,
            fields: vec![qy, qx],
        },
        POINT,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(built)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "p"), (q.0, "q")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(p) {\n  let q;\n  q = { x: p.x, y: p.y };\n  return { x: q.y, y: q.x };\n}\n"
    );
}

/// Lowers `func` with the real fusion plan, returning the plan and the printed function. `deps`
/// are the callees it may name.
fn planned(interns: &Interns, func: &Func, deps: &[&str]) -> (Plan, String) {
    let plan = super::super::fuse::plan_raw(func, None, &interns.types, interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(interns, "f", deps, &body, func, &plan, straight(func));
    (plan, js)
}

#[test]
fn a_copy_written_and_never_read_again_keeps_the_write() {
    let interns = world();
    // `fn f(p: &Point) -> i32 { let mut q = *p; q.x = 5; p.x }`: the copy's one use is the write.
    // Spelled inline, its clone `{ x: $v1.x, y: $v1.y }` folded under the field write to
    // `$v1.x = 5`, which is the caller's point.
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], I32));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let deref = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let q = b.op(e, OpKind::Copy(deref), POINT, NO_ORIGIN);
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::SetField {
            base: q,
            variant: None,
            field: 0,
            v: five,
        },
        NO_ORIGIN,
    );
    let again = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let x = b.op(
        e,
        OpKind::Field {
            base: again,
            variant: None,
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(x)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0) {\n  let $v1, $v2;\n  $v1 = $v0;\n  $v2 = { x: $v1.x, y: $v1.y };\n  $v2.x = 5;\n  return $v0.x;\n}\n"
    );
}

#[test]
fn an_aggregate_written_and_never_read_again_keeps_its_operands() {
    let interns = world();
    // `fn f(a: i32, c: i32) -> i32 { let mut q = Point { x: a, y: c }; q.x = 5; a }`: inline, the
    // literal's field folded under the write to its operand, and the write became `a = 5`.
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let c = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let q = b.op(
        e,
        OpKind::Aggregate {
            ty: POINT,
            variant: 0,
            active_field: None,
            fields: vec![a, c],
        },
        POINT,
        NO_ORIGIN,
    );
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::SetField {
            base: q,
            variant: None,
            field: 0,
            v: five,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(a)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0, $v1) {\n  let $v2;\n  $v2 = { x: $v0, y: $v1 };\n  $v2.x = 5;\n  return $v0;\n}\n"
    );
}

#[test]
fn a_view_into_a_copy_is_rooted_at_the_copy() {
    let interns = world();
    // `fn f(p: &Point) -> i32 { let mut q = *p; *(&mut q.x) = 5; p.x }`: the view designates the
    // copy's storage, so the copy is declared and the store lands in it.
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], I32));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let deref = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let q = b.op(e, OpKind::Copy(deref), POINT, NO_ORIGIN);
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(q),
            path: vec![Proj::Field { field: 0, ty: I32 }],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: view, v: five }, NO_ORIGIN);
    let again = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let x = b.op(
        e,
        OpKind::Field {
            base: again,
            variant: None,
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(x)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0) {\n  let $v1, $v2;\n  $v1 = $v0;\n  $v2 = { x: $v1.x, y: $v1.y };\n  $v2.x = 5;\n  return $v0.x;\n}\n"
    );
}

/// `f(a, c)`'s literal `Point { x: a, y: c }` and the constant `5`, the value and the store the
/// tests below write into it.
fn point_and_five(b: &mut FuncBuilder, a: ValueId, c: ValueId) -> (ValueId, ValueId) {
    let e = FuncBuilder::ENTRY;
    let q = b.op(
        e,
        OpKind::Aggregate {
            ty: POINT,
            variant: 0,
            active_field: None,
            fields: vec![a, c],
        },
        POINT,
        NO_ORIGIN,
    );
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    (q, five)
}

#[test]
fn a_shared_view_into_an_aggregate_is_rooted_at_the_aggregate() {
    let mut interns = world();
    let put = interns.intern_str("put");
    // `fn f(a: i32, c: i32) -> i32 { let q = C { x: Cell::new(a), y: c }; q.x.set(5); a }` with
    // the `Cell` peeled to its `i32`: `put` (`Cell::set`) writes through the SHARED reference it
    // is handed, so the reference designates storage like a mutable one. Spelled inline, it was a
    // slot into the literal with no container of its own, and the lowering declined the item.
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let c = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let (q, five) = point_and_five(&mut b, a, c);
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(q),
            path: vec![Proj::Field { field: 0, ty: I32 }],
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.effect(e, call_op(put, vec![view, five]), NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(a)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &["put"]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0, $v1) {\n  let $v2;\n  $v2 = { x: $v0, y: $v1 };\n  put({ $b: $v2, $o: \"x\" }, 5);\n  return $v0;\n}\n"
    );
}

#[test]
fn a_raw_view_into_an_aggregate_is_rooted_at_the_aggregate() {
    let interns = world();
    // `fn f(a: i32, c: i32) -> i32 { let q = U { x: UnsafeCell::new(a), y: c };
    // *UnsafeCell::raw_get(&raw const q.x) = 5; a }` once `raw_get` is inlined: a `*const` view
    // of the field, stored through. Spelled inline, the store's place folded through the literal
    // to the literal's operand and wrote the parameter, `$v0 = 5`.
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let c = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let (q, five) = point_and_five(&mut b, a, c);
    let raw = b.op(
        e,
        OpKind::RawView {
            root: Root::Value(q),
            path: vec![Proj::Field { field: 0, ty: I32 }],
            mutable: false,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: raw, v: five }, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(a)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0, $v1) {\n  let $v2;\n  $v2 = { x: $v0, y: $v1 };\n  $v2.x = 5;\n  return $v0;\n}\n"
    );
}

#[test]
fn a_variant_set_on_an_aggregate_is_set_on_the_aggregate() {
    let interns = world();
    // `fn f(a: i32, c: i32) -> i32 { let mut q = Shape::Pair(a, c); <q's variant := Num>; a }`:
    // the `SetDiscriminant` is the literal's one use. Spelled inline, the tag write folded
    // through the literal to its `TAG` entry and assigned to a string.
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let c = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let q = b.op(
        e,
        OpKind::Aggregate {
            ty: SHAPE,
            variant: 2,
            active_field: None,
            fields: vec![a, c],
        },
        SHAPE,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::SetDiscriminant {
            base: q,
            variant: 1,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(a)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(!plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0, $v1) {\n  let $v2;\n  $v2 = { TAG: \"Pair\", _0: $v0, _1: $v1 };\n  $v2.TAG = \"Num\";\n  return $v0;\n}\n"
    );
}

/// The positive controls: what is only read, or only reached through a pointer it holds, is still
/// spelled inline.
#[test]
fn a_copy_read_or_dereferenced_is_still_spelled_inline() {
    let interns = world();
    // `fn f(p: &Point) -> i32 { let q = *p; q.x }`: the copy is read, so its clone is spelled at
    // the read and the field read folds through it.
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], I32));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let deref = b.op(e, OpKind::Deref(p), POINT, NO_ORIGIN);
    let q = b.op(e, OpKind::Copy(deref), POINT, NO_ORIGIN);
    let x = b.op(
        e,
        OpKind::Field {
            base: q,
            variant: None,
            field: 0,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(x)));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(plan.inline.contains(&q));
    assert_eq!(
        js,
        "function f($v0) {\n  let $v1;\n  $v1 = $v0;\n  return $v1.x;\n}\n"
    );

    // `fn f(p: &mut Point) { let r = p; (*r).x = 5 }`: the view dereferences the copied
    // reference before it reaches storage, so it designates the pointee, not the copy.
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], UNIT));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let r = b.op(e, OpKind::Copy(p), REF_POINT, NO_ORIGIN);
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(r),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: I32 }],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: view, v: five }, NO_ORIGIN);
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let (plan, js) = planned(&interns, &func, &[]);
    assert!(plan.inline.contains(&r));
    assert_eq!(js, "function f($v0) {\n  $v0.x = 5;\n}\n");
}

#[test]
fn set_field_and_write_through_a_reference() {
    let interns = world();
    // `fn f(p: &mut Point, arr: &mut [i32; 4], s: &mut [i32]) { p.x = 5; (*p) = Point{..}; arr[1] =
    // 2; s[0] = 3 }`
    let mut b = FuncBuilder::new(
        item(1),
        signature(vec![REF_POINT, REF_ARRAY, REF_SLICE], UNIT),
    );
    let p = b.param(REF_POINT, NO_ORIGIN);
    let arr = b.param(REF_ARRAY, NO_ORIGIN);
    let s = b.param(REF_SLICE, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let five = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(p),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: I32 }],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: view, v: five }, NO_ORIGIN);
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let two = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let fresh = b.op(
        e,
        OpKind::Aggregate {
            ty: POINT,
            variant: 0,
            active_field: None,
            fields: vec![one, two],
        },
        POINT,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: p, v: fresh }, NO_ORIGIN);
    let idx = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let elem = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: vec![Proj::Deref, Proj::Index(idx)],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: elem, v: two }, NO_ORIGIN);
    let zero = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let three = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let selem = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(s),
            path: vec![Proj::Deref, Proj::Index(zero)],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::StoreThrough {
            ptr: selem,
            v: three,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "p"), (1, "arr"), (2, "s")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(p, arr, s) {\n  p.x = 5;\n  __rt.overwrite(p, { x: 1, y: 2 });\n  arr[1] = 2;\n  s.$b[s.$o] = 3;\n}\n"
    );
}

#[test]
fn slices_from_arrays_and_subslices() {
    let interns = world();
    // `fn f(a: &[i32; 4]) -> &[i32] { &a[1..] }` and the unsize `a as &[i32]`.
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_ARRAY], REF_SLICE));
    let a = b.param(REF_ARRAY, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let whole = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: a,
            from: REF_ARRAY,
            to: REF_SLICE,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    let tail = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(whole),
            path: vec![
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 0,
                    from_end: true,
                },
            ],
            mutable: false,
        },
        REF_SLICE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(tail)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "a"), (whole.0, "w")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a) {\n  let w;\n  w = { $b: a, $o: 0, $l: 4 };\n  return { $b: w.$b, $o: w.$o + 1, $l: w.$l - 1 };\n}\n"
    );
}

#[test]
fn constants_spell_enums_strings_slices_and_hoisted_names() {
    let interns = world();
    let mut interns = interns;
    let hello = interns.intern_str("hi");
    let long = interns.intern_str("a string constant longer than thirty-two bytes");
    let mut b = FuncBuilder::new(item(1), signature(vec![], OPTION));
    let e = FuncBuilder::ENTRY;
    let some7 = b.op(
        e,
        OpKind::Const(ConstTree::Variant {
            variant: mires_object::jir::types::VariantIdx(1),
            fields: vec![ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            }],
        }),
        OPTION,
        NO_ORIGIN,
    );
    let text = b.op(e, OpKind::Const(ConstTree::Str(hello)), STR_REF, NO_ORIGIN);
    let hoisted = b.op(e, OpKind::Const(ConstTree::Str(long)), STR_REF, NO_ORIGIN);
    let slice = b.op(
        e,
        OpKind::Const(ConstTree::Slice(vec![
            ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            },
            ConstTree::Scalar {
                bits: 2,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ])),
        REF_SLICE,
        NO_ORIGIN,
    );
    let point_ref = b.op(
        e,
        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            },
            ConstTree::Scalar {
                bits: 2,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ])))),
        REF_POINT,
        NO_ORIGIN,
    );
    let int_ref = b.op(
        e,
        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Scalar {
            bits: 9,
            width: mires_object::jir::types::IntWidth::W32,
        }))),
        REF_I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(some7)));
    let func = b.finish();
    let plan = plan_of(
        &func,
        &[
            (text.0, "t"),
            (hoisted.0, "h"),
            (slice.0, "s"),
            (point_ref.0, "p"),
            (int_ref.0, "i"),
        ],
    );
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f() {\n  let t, h, s, p, i;\n  t = \"hi\";\n  h = \"a string constant longer than thirty-two bytes\";\n  s = { $b: [1, 2], $o: 0, $l: 2 };\n  p = { x: 1, y: 2 };\n  i = { $b: [9], $o: 0 };\n  return { TAG: \"Some\", _0: 7 };\n}\n"
    );
    assert!(
        js.contains("h = \"a string constant longer than thirty-two bytes\";"),
        "{js}"
    );
}

#[test]
fn niche_scalar_constants_name_the_niche_variant() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![], OPTION_REF));
    let e = FuncBuilder::ENTRY;
    let none = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        OPTION_REF,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(none)));
    let func = b.finish();
    let plan = plan_of(&func, &[]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(js, "function f() {\n  return { TAG: \"None\" };\n}\n");
}

#[test]
fn niche_scalar_constants_peel_transparent_and_pattern_fields() {
    // Models `Option<NonZero<u32>>` where `NonZero<u32>` is a transparent wrapper over
    // `NonZeroU32Inner` over `Pattern(u32)`, plus `niche_width` walking `[0, 0, 0]`.
    let mut interns = world();
    let pat_u32 = TypeId(100);
    let nz_inner = TypeId(101);
    let nz_u32 = TypeId(102);
    let opt_nz = TypeId(103);
    let wrap_nz = TypeId(104);
    let tup_nz = TypeId(105);
    let arr_nz = TypeId(106);

    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let inner_name = interns.intern_str("NonZeroU32Inner");
    let nz_name = interns.intern_str("NonZero");
    let wrap_name = interns.intern_str("Wrap");

    let mut pat = descriptor(pat_u32, TypeKind::Pattern(U32), 4);
    pat.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    pat.js.peeled = U32;
    interns.intern_type(pat);

    let mut inner = descriptor(
        nz_inner,
        TypeKind::Adt {
            def: def(101),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: inner_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Transparent,
                    pat_u32,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    inner.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    inner.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: pat_u32,
    });
    inner.js.peeled = U32;
    interns.intern_type(inner);

    let mut nz = descriptor(
        nz_u32,
        TypeKind::Adt {
            def: def(102),
            args: vec![U32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: nz_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Transparent,
                    nz_inner,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    nz.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    nz.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: nz_inner,
    });
    nz.js.peeled = U32;
    interns.intern_type(nz);

    let opt_niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(1),
        niche_field: vec![
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
        ],
        niche_start: 0,
        valid_range: (0, u32::MAX as u128),
    };
    let mut opt = descriptor(
        opt_nz,
        TypeKind::Adt {
            def: def(103),
            args: vec![nz_u32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, None),
                    variant(some, vec![field(FieldKey::Name(f0), nz_u32)], 1, None),
                ]),
                tag_layout: EnumTagLayout::Niche(opt_niche.clone()),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        4,
    );
    opt.js.is_indirect = true;
    opt.js.needs_clone = true;
    opt.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(opt);

    let mut wrap = descriptor(
        wrap_nz,
        TypeKind::Adt {
            def: def(104),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: wrap_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Name(f0),
                    nz_u32,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    wrap.js.is_indirect = true;
    wrap.js.needs_clone = true;
    interns.intern_type(wrap);

    let mut tup = descriptor(tup_nz, TypeKind::Tuple(vec![nz_u32]), 4);
    tup.js.is_indirect = true;
    tup.js.needs_clone = true;
    interns.intern_type(tup);

    let mut arr = descriptor(
        arr_nz,
        TypeKind::Array {
            element: nz_u32,
            length: 1,
        },
        4,
    );
    arr.js.is_indirect = true;
    arr.js.needs_clone = true;
    interns.intern_type(arr);

    // `niche_width` walks through unpeeled transparent wrappers (`[0, 0, 0]`) to `u32`.
    assert_eq!(
        super::value::niche_width(&interns.types, interns.types.variants(opt_nz), &opt_niche),
        Some(32)
    );

    let check = |ty: TypeId, bits: u128, expected: &str| {
        let mut b = FuncBuilder::new(item(1), signature(vec![], ty));
        let e = FuncBuilder::ENTRY;
        let v = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }),
            ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(v)));
        let func = b.finish();
        let plan = plan_of(&func, &[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(js, format!("function f() {{\n  return {expected};\n}}\n"));
    };

    check(opt_nz, 5, "{ TAG: \"Some\", _0: 5 }");
    check(opt_nz, 0, "{ TAG: \"None\" }");
    check(wrap_nz, 7, "{ _0: 7 }");
    check(tup_nz, 9, "[9]");
    check(arr_nz, 11, "[11]");
}

#[test]
fn asserts_call_the_panic_lang_item_with_a_location() {
    let mut interns = world();
    let file = interns.intern_str("examples/emit/14_pointers.rs");
    let fact = interns.intern_source_fact(mires_object::jir::origin::SourceFact {
        file,
        line: 68,
        col: 16,
    });
    let origins = mires_object::jir::origin::OriginTable {
        origins: IndexVec::from(vec![mires_object::jir::origin::Origin {
            kind: mires_object::jir::origin::OriginKind::Terminator,
            source: Some(fact),
            local_name: None,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: IndexVec::new(),
        locals: IndexVec::new(),
        item_path: interns.intern_str("rust_entry"),
        root: None,
    };
    let origin = mires_object::jir::origin::OriginId(0);
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![USIZE], I32));
    let i = b.param(USIZE, NO_ORIGIN);
    let four = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let lt = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: four,
            ty: USIZE,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::Assert {
            cond: lt,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: four,
                index: i,
            },
            track_caller: CallerLocation::None,
        },
        origin,
    );
    let arr = b.op(
        e,
        OpKind::Const(ConstTree::Aggregate(
            [10u128, 20, 30, 40]
                .iter()
                .map(|v| ConstTree::Scalar {
                    bits: *v,
                    width: mires_object::jir::types::IntWidth::W32,
                })
                .collect(),
        )),
        ARRAY,
        NO_ORIGIN,
    );
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(arr),
            path: vec![Proj::Index(i)],
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let read = b.op(e, OpKind::Deref(view), I32, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(read)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "_10"), (arr.0, "arr")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let opts = Opts::default();
    let name = JsName::new("f".to_owned());
    let summary = summary(&["x14_pointers$mini_core$panic_bounds_check$h25e30b2ab8a7433d"]);
    let _plans_5 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: Some(&origins),
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_5,
        ascii: None,
    };
    let lowered = function::lower_raw(
        &input,
        &func,
        &plan,
        straight(&func),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("lowers");
    assert_eq!(
        jsast::stmt_to_string(&lowered.decl),
        "function f(_10) {\n  let arr;\n  if (!(_10 < 4)) {\n    x14_pointers$mini_core$panic_bounds_check$h25e30b2ab8a7433d(_10, 4, { file: \"examples/emit/14_pointers.rs\", line: 68, column: 17 });\n  }\n  arr = [10, 20, 30, 40];\n  return arr[_10];\n}\n"
    );
    let refs: BTreeSet<String> = lowered.refs.iter().map(|r| r.as_str().to_owned()).collect();
    assert!(refs.contains("x14_pointers$mini_core$panic_bounds_check$h25e30b2ab8a7433d"));
    assert!(!refs.contains("arr"));
}

#[test]
fn statics_and_vtables() {
    let mut interns = world();
    let opts = Opts::default();
    let name = JsName::new("S".to_owned());
    let summary = summary(&[]);
    let body = Body::Static(StaticBody {
        item: item(1),
        ty: I32,
        init: ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W32,
        },
        mutable: true,
    });
    let _plans_6 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_6,
        ascii: None,
    };
    let lowered = super::super::lower_item(&input, crate::lower::LoweringPhase::SizeProbe)
        .expect("static lowers");
    assert_eq!(jsast::stmt_to_string(&lowered.decl), "let S = [5];\n");

    let drop_name = interns.intern_str("drop$h0000000000000001");
    let method = interns.intern_str("method$h0000000000000002");
    let super_vtable = interns.intern_str("vtable$h0000000000000003");
    let body = Body::Vtable(VtableBody {
        item: item(1),
        concrete: POINT,
        trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def(
            40,
        ))),
        drop_in_place: Some(DirectItemRef {
            item: item(9),
            link_name: drop_name,
        }),
        size: 8,
        align: std::num::NonZeroU64::new(4).unwrap(),
        methods: vec![
            VtableMethod::Method(DirectItemRef {
                item: item(10),
                link_name: method,
            }),
            VtableMethod::Vacant,
            VtableMethod::TraitVPtr(super_vtable),
        ],
    });
    let name = JsName::new("V".to_owned());
    let _plans_7 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_7,
        ascii: None,
    };
    let lowered = super::super::lower_item(&input, crate::lower::LoweringPhase::SizeProbe)
        .expect("vtable lowers");
    assert_eq!(
        jsast::stmt_to_string(&lowered.decl),
        "const V = [drop$h0000000000000001, 8, 4, method$h0000000000000002, null, vtable$h0000000000000003];\n"
    );
    let refs: BTreeSet<String> = lowered.refs.iter().map(|r| r.as_str().to_owned()).collect();
    assert_eq!(refs.len(), 3);
}

#[test]
fn a_dyn_drop_calls_vtable_slot_zero_when_it_is_not_null() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], UNIT));
    let p = b.param(REF_POINT, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    b.effect(
        e,
        OpKind::Drop {
            root: Root::Value(p),
            path: vec![Proj::Deref],
            glue: mires_object::jir::semantic::DropGlue::Dynamic,
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "p")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let opts = Opts::default();
    let name = JsName::new("f".to_owned());
    let summary = summary(&[]);
    let _plans_8 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_8,
        ascii: None,
    };
    let lowered = function::lower_raw(
        &input,
        &func,
        &plan,
        straight(&func),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("lowers");
    assert_eq!(
        jsast::stmt_to_string(&lowered.decl),
        "function f(p) {\n  if (p.$m[0] !== null) {\n    p.$m[0](p.$p);\n  }\n}\n"
    );
}

#[test]
fn unsupported_ops_decline_with_a_class() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let _p = b.param(I32, NO_ORIGIN);
    let cell = b.cell(I32, false, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    // An effect op carrying a result declines cleanly under `OpClass::Statement`.
    let v = b.op(e, OpKind::CellAlloc(cell), I32, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(v)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "p"), (1, "v")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let opts = Opts::default();
    let name = JsName::new("f".to_owned());
    let summary = summary(&[]);
    let _plans_9 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_9,
        ascii: None,
    };
    let err = function::lower_raw(
        &input,
        &func,
        &plan,
        straight(&func),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .err()
    .expect("declines");
    assert_eq!(err.category(), "lower");
    assert!(err.to_string().contains("effect op"), "{err}");
}

/// Keeps the unused imports honest.
fn _unused(_: BTreeMap<u32, u32>) {}

// -------------------------------------------------------------------------------------------
// W8: calls, drops, intrinsics, transmute
// -------------------------------------------------------------------------------------------

/// One source fact, and the origin table that names it on the entry block's one terminator.
fn one_fact(
    interns: &mut Interns,
    path: &str,
    line: u32,
    col: u32,
) -> mires_object::jir::origin::SourceFactId {
    let file = interns.intern_str(path);
    interns.intern_source_fact(mires_object::jir::origin::SourceFact { file, line, col })
}

struct LowerWithOpts<'a> {
    items: &'a super::host::ItemIndex,
    vtables: &'a super::unsize::VtableIndex,
}

impl Default for LowerWithOpts<'_> {
    fn default() -> Self {
        Self {
            items: super::host::EMPTY_ITEMS,
            vtables: &super::unsize::EMPTY_VTABLES,
        }
    }
}

/// Lowers a function with an item index and a vtable index behind it.
fn lower_with(
    interns: &Interns,
    name: &str,
    body: &Body,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    overrides: LowerWithOpts<'_>,
) -> String {
    let LowerWithOpts { items, vtables } = overrides;
    let opts = Opts::default();
    let js_name = JsName::new(name.to_owned());
    let summary = summary(&[]);
    let _plans_10 = crate::lower::WholeProgramPlans {
        items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_10,
        ascii: None,
    };
    match function::lower_raw(
        &input,
        func,
        plan,
        region,
        crate::lower::LoweringPhase::SizeProbe,
    ) {
        Ok(item) => jsast::stmt_to_string(&item.decl),
        Err(decline) => panic!("declined: {decline}"),
    }
}

#[test]
fn a_call_returning_a_slot_is_materialized_before_dereference() {
    let mut interns = world();
    let link = interns.intern_str("next_value_pointer");
    let entry = FuncBuilder::ENTRY;
    let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), I32));
    let pointer = builder.op(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: link,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    let value = builder.op(entry, OpKind::Deref(pointer), I32, NO_ORIGIN);
    builder.terminate(entry, RTerm::Return(Some(value)));
    let func = builder.finish();
    let opts = Opts::default();
    let plan = super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);

    assert!(!plan.inline.contains(&pointer));
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "f",
        &["next_value_pointer"],
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert_eq!(
        js,
        "function f() {\n  let $v0;\n  $v0 = next_value_pointer();\n  return $v0.$b[$v0.$o];\n}\n"
    );
}

#[test]
fn a_track_caller_call_passes_the_location_of_its_call_site() {
    let mut interns = world();
    let fact = one_fact(&mut interns, "examples/tests/05_recursion.rs", 12, 8);
    let link = interns.intern_str("g$h0000000000000002");
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let x = b.param(I32, NO_ORIGIN);
    let call = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: link,
            },
            args: vec![x],
            track_caller: CallerLocation::Site(fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(call)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(x) {\n  return g$h0000000000000002(x, { file: \"examples/tests/05_recursion.rs\", \
         line: 12, column: 9 });\n}\n"
    );
}

#[test]
fn a_call_inside_a_track_caller_body_forwards_its_own_location() {
    let mut interns = world();
    let link = interns.intern_str("g$h0000000000000002");
    let e = FuncBuilder::ENTRY;
    let mut sig = signature(vec![I32], I32);
    sig.abi.caller_location = true;
    sig.abi.parameters = 2;
    let mut b = FuncBuilder::new(item(1), sig);
    let x = b.param(I32, NO_ORIGIN);
    let call = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: link,
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(call)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    // The callee's own ABI is what says it takes the location: one argument plus `$loc`.
    let mut items = super::host::ItemIndex::new();
    items.insert(
        item(2),
        super::host::ItemEntry {
            name: "g$h0000000000000002".to_owned(),
            params: Some(2),
            result: Some(I32),
            arguments: Vec::new(),
            caller_location: true,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let js = lower_with(
        &interns,
        "f",
        &body,
        &func,
        &plan,
        straight(&func),
        LowerWithOpts {
            items: &items,
            ..LowerWithOpts::default()
        },
    );
    assert_eq!(
        js,
        "function f(x) {\n  return g$h0000000000000002(x, $loc);\n}\n"
    );
    let mut zero = func;
    for mut operation in zero.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        if let Some(crate::jir::repr::ThrowingOpMut::Call { args, .. }) =
            operation.as_throwing_mut()
        {
            args.clear();
        }
    }
    let entry = items.get_mut(&item(2)).unwrap();
    entry.params = Some(0);
    entry.caller_location = false;
    let plan = plan_of(&zero, &[(0, "x")]);
    let js = lower_with(
        &interns,
        "f",
        &body,
        &zero,
        &plan,
        straight(&zero),
        LowerWithOpts {
            items: &items,
            ..LowerWithOpts::default()
        },
    );
    assert_eq!(js, "function f(x) {\n  return g$h0000000000000002();\n}\n");
}

#[test]
fn a_virtual_call_dispatches_through_the_receivers_vtable_slot() {
    let interns = world();
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![SHAPE], I32));
    let receiver = b.param(SHAPE, NO_ORIGIN);
    let call = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Virtual {
                slot: 3,
                receiver: SHAPE,
            },
            args: vec![receiver],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(call)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "s")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(js, "function f(s) {\n  return s.$m[3](s.$p);\n}\n");
}

#[test]
fn erased_pointer_casts_restore_the_target_units() {
    let mut interns = world();
    let erased = TypeId(500);
    interns.types.insert(descriptor(
        erased,
        TypeKind::RawPointer {
            pointee: UNIT,
            mutable: false,
        },
        4,
    ));
    for (target, size) in [(RAW_I32, 4), (RAW_POINT, 8)] {
        let mut b = FuncBuilder::new(item(1), signature(vec![erased], target));
        let pointer = b.param(erased, NO_ORIGIN);
        let restored = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: pointer,
                from: erased,
                to: target,
            },
            target,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(restored)));
        let func = b.finish();
        let plan = plan_of(&func, &[(0, "pointer")]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(
            js,
            format!("function f(pointer) {{\n  return __rt.thin(pointer, {size});\n}}\n")
        );
    }
}

#[test]
fn an_unsized_virtual_receiver_keeps_its_fat_pointer_identity() {
    let interns = world();
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_DYNAMIC], I32));
    let receiver = b.param(REF_DYNAMIC, NO_ORIGIN);
    let pointee = b.op(e, OpKind::Deref(receiver), DYNAMIC, NO_ORIGIN);
    let call = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Virtual {
                slot: 3,
                receiver: DYNAMIC,
            },
            args: vec![pointee],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(call)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "receiver")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(receiver) {\n  return receiver.$m[3](__rt.unref(receiver.$p));\n}\n"
    );
}

#[test]
fn a_direct_drop_calls_the_selected_glue_with_a_reference_to_the_place() {
    let mut interns = world();
    let link = interns.intern_str("drop_point$h0000000000000003");
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![POINT], UNIT));
    let p = b.param(POINT, NO_ORIGIN);
    b.effect(
        e,
        OpKind::Drop {
            root: Root::Value(p),
            path: Vec::new(),
            glue: mires_object::jir::semantic::DropGlue::Direct(DirectItemRef {
                item: item(3),
                link_name: link,
            }),
        },
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "p")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(p) {\n  drop_point$h0000000000000003(p);\n}\n"
    );
    let retargets = BTreeMap::from([(
        item(3),
        JsName::new("drop_point$h0000000000000003$n1".to_owned()),
    )]);
    let js = lower_retargeted(
        &interns,
        "f",
        &body,
        &func,
        &plan,
        straight(&func),
        RetargetedLowerOpts {
            call_retargets: &retargets,
            ..RetargetedLowerOpts::default()
        },
    );
    assert_eq!(
        js,
        "function f(p) {\n  drop_point$h0000000000000003$n1(p);\n}\n"
    );
}

#[test]
fn branching_intrinsics_capture_effectful_arguments_before_emission() {
    for intrinsic in [
        "minimum_number_nsz_f32",
        "maximum_number_nsz_f32",
        "copysignf32",
    ] {
        let mut interns = world();
        let name = interns.intern_str(intrinsic);
        let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), F32));
        let entry = FuncBuilder::ENTRY;
        let arguments = ["left_read", "right_read"].map(|name| {
            let link_name = interns.intern_str(name);
            builder.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2),
                        link_name,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                F32,
                NO_ORIGIN,
            )
        });
        let result = builder.op(
            entry,
            OpKind::Intrinsic {
                name,
                types: Vec::new(),
                fallback: None,
                args: arguments.to_vec(),
                track_caller: CallerLocation::None,
            },
            F32,
            NO_ORIGIN,
        );
        builder.terminate(entry, RTerm::Return(Some(result)));
        let func = builder.finish();
        let opts = Opts::default();
        let fused = super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        assert!(arguments.iter().all(|arg| !fused.inline.contains(arg)));
        // Also exercise emission independently of fusion's guard. Both consumers use the
        // same evaluation contract, so a hand-built plan cannot duplicate a host expression.
        for plan in [fused, plan_of(&func, &[])] {
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js = lower(
                &interns,
                "f",
                &["left_read", "right_read"],
                &body,
                &func,
                &plan,
                straight(&func),
            );
            assert_eq!(js.matches("left_read()").count(), 1, "{intrinsic}: {js}");
            assert_eq!(js.matches("right_read()").count(), 1, "{intrinsic}: {js}");
            assert!(
                js.find("left_read()").unwrap() < js.find("right_read()").unwrap(),
                "{js}"
            );
            assert!(
                js.find("right_read()").unwrap() < js.find("return ").unwrap(),
                "{js}"
            );
        }
    }
}

#[test]
fn a_synthetic_zero_sized_place_preserves_ordered_operand_effects() {
    for raw in [false, true] {
        let mut interns = world();
        interns.types.replace(descriptor(
            ARRAY,
            TypeKind::Array {
                element: UNIT,
                length: 4,
            },
            0,
        ));
        let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), UNIT));
        let entry = FuncBuilder::ENTRY;
        let [base, index, value] =
            [("base", REF_ARRAY), ("index", USIZE), ("value", UNIT)].map(|(name, ty)| {
                let link_name = interns.intern_str(name);
                builder.op(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(2),
                            link_name,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    ty,
                    NO_ORIGIN,
                )
            });
        let root = Root::Value(base);
        let path = vec![Proj::Deref, Proj::Index(index)];
        let view = builder.op(
            entry,
            if raw {
                OpKind::RawView {
                    root,
                    path,
                    mutable: true,
                }
            } else {
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: true,
                }
            },
            // SSA uses the pointee type when no actual reference descriptor exists.
            UNIT,
            NO_ORIGIN,
        );
        builder.effect(
            entry,
            OpKind::StoreThrough {
                ptr: view,
                v: value,
            },
            NO_ORIGIN,
        );
        builder.terminate(entry, RTerm::Return(None));
        let func = builder.finish();
        func.verify(&interns.types).unwrap();
        let plan =
            super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        assert!(
            plan.inline.contains(&view),
            "a synthetic place must reach its store"
        );
        assert!(
            !plan.inline.contains(&value),
            "a zero-sized call must execute"
        );
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(
            &interns,
            "f",
            &["base", "index", "value"],
            &body,
            &func,
            &plan,
            straight(&func),
        );
        for call in ["base()", "index()", "value()"] {
            assert_eq!(js.matches(call).count(), 1, "{js}");
        }
        assert!(
            js.find("base()").unwrap() < js.find("index()").unwrap(),
            "{js}"
        );
        assert!(
            js.find("index()").unwrap() < js.find("value()").unwrap(),
            "{js}"
        );
    }
}

#[test]
fn scalar_closure_constants_keep_capture_slots_and_signed_values() {
    let mut interns = world();
    let closure = TypeId(32);
    interns.intern_type(descriptor(
        closure,
        TypeKind::Closure {
            def: def(32),
            upvars: vec![UNIT, I32, UNIT],
            fn_pointer_shim: None,
        },
        4,
    ));
    let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), closure));
    let entry = FuncBuilder::ENTRY;
    let value = builder.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: (-7i32 as u32).into(),
            width: mires_object::jir::types::IntWidth::W32,
        }),
        closure,
        NO_ORIGIN,
    );
    builder.terminate(entry, RTerm::Return(Some(value)));
    let func = builder.finish();
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "f",
        &[],
        &body,
        &func,
        &plan_of(&func, &[]),
        straight(&func),
    );
    assert_eq!(
        js,
        "function f() {\n  return [undefined, -7, undefined];\n}\n"
    );
}

#[test]
fn fixed_host_arrays_require_private_unchanged_storage() {
    for (empty, observed) in [
        (false, None),
        (false, Some(0)),
        (false, Some(1)),
        (false, Some(2)),
        (true, None),
        (true, Some(1)),
        (true, Some(2)),
    ] {
        let mut interns = world();
        if empty {
            interns.types.replace(descriptor(
                ARRAY,
                TypeKind::Array {
                    element: I32,
                    length: 0,
                },
                0,
            ));
        }
        for reference in [REF_ARRAY, REF_SLICE] {
            let mut ty = interns.types.get(reference).unwrap().clone();
            if let TypeKind::Reference { mutable, .. } = &mut ty.kind {
                *mutable = false;
            }
            interns.types.replace(ty);
        }
        let host_name = interns.intern_str("JsValue");
        let element = descriptor(
            I32,
            TypeKind::Adt {
                def: def(999),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: host_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        interns.types.replace(element);
        let section = interns.intern_str("mires.host.invoke");
        let link_name = interns.intern_str("invoke");
        let mut builder = FuncBuilder::new(item(1), signature(vec![I32], I32));
        let entry = FuncBuilder::ENTRY;
        let value = builder.param(I32, NO_ORIGIN);
        let array = builder.op(
            entry,
            OpKind::Aggregate {
                ty: ARRAY,
                variant: 0,
                active_field: None,
                fields: if empty { Vec::new() } else { vec![value; 4] },
            },
            ARRAY,
            NO_ORIGIN,
        );
        let borrow = builder.op(
            entry,
            if empty {
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(
                    Vec::new(),
                ))))
            } else {
                OpKind::BorrowView {
                    root: Root::Value(array),
                    path: Vec::new(),
                    mutable: false,
                }
            },
            REF_ARRAY,
            NO_ORIGIN,
        );
        let slice = builder.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: borrow,
                from: REF_ARRAY,
                to: REF_SLICE,
            },
            REF_SLICE,
            NO_ORIGIN,
        );
        if let Some(index) = observed {
            let (v, ty) = [(array, ARRAY), (borrow, REF_ARRAY), (slice, REF_SLICE)][index];
            builder.op(entry, OpKind::Copy(v), ty, NO_ORIGIN);
        }
        let call = builder.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name,
                },
                args: vec![value, value, slice],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(2),
                    helpers: Vec::new(),
                }),
            },
            I32,
            NO_ORIGIN,
        );
        builder.terminate(entry, RTerm::Return(Some(call)));
        let original = builder.finish();
        original.verify(&interns.types).unwrap();
        let mut func = original.clone();
        let stats = crate::opt::host_args::run(&mut func, &interns.types, &interns);
        if observed.is_some() {
            assert_eq!(stats.would_lower, 0);
            assert_eq!(stats.declines["host.argument-pack-escapes"], 1);
            assert_eq!(func, original);
        } else {
            assert_eq!(stats.would_lower, 1, "{stats:?}");
            func.verify(&interns.types).unwrap();
            assert!(matches!(
                func.blocks[RBlockId(0)].all_ops().next_back().unwrap().kind,
                OpKind::Host { .. }
            ));
            let fused = super::super::fuse::plan_raw(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
            );
            assert!(!fused.inline.contains(&if empty { slice } else { array }));
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js = lower(&interns, "f", &[], &body, &func, &fused, straight(&func));
            assert!(js.contains("Reflect.apply"), "{js}");
            assert!(!js.contains(".slice("), "{js}");
            if empty {
                assert!(js.contains("[]"), "{js}");
                assert_eq!(
                    crate::analysis::alloc_sites::AllocSites::of(&func, &interns).materialize,
                    1,
                );
            }
        }
    }
}

#[test]
fn aggregate_repeat_captures_its_producer_outside_the_callback() {
    for count in [0, 2] {
        let mut interns = world();
        let array_ty = TypeId(32);
        interns.types.insert(descriptor(
            array_ty,
            TypeKind::Array {
                element: POINT,
                length: count,
            },
            8 * count,
        ));
        let link_name = interns.intern_str("produce_point");
        let entry = FuncBuilder::ENTRY;
        let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), array_ty));
        let argument = builder.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            POINT,
            NO_ORIGIN,
        );
        let result = builder.op(
            entry,
            OpKind::Repeat { v: argument, count },
            array_ty,
            NO_ORIGIN,
        );
        builder.terminate(entry, RTerm::Return(Some(result)));
        let func = builder.finish();
        let opts = Opts::default();
        let fused = super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        assert!(!fused.inline.contains(&argument));
        let plans = if count == 0 {
            vec![fused]
        } else {
            vec![fused, plan_of(&func, &[])]
        };
        for plan in plans {
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js = lower(
                &interns,
                "f",
                &["produce_point"],
                &body,
                &func,
                &plan,
                straight(&func),
            );
            assert_eq!(js.matches("produce_point()").count(), 1, "{js}");
            if count != 0 {
                assert!(
                    js.find("produce_point()").unwrap() < js.find("=>").unwrap(),
                    "{js}"
                );
            }
        }
    }
}

#[test]
fn discriminant_evaluates_its_producer_once_for_constant_and_branching_results() {
    for enum_ty in [POINT, SHAPE] {
        let mut interns = world();
        let link_name = interns.intern_str("produce");
        let entry = FuncBuilder::ENTRY;
        let mut builder = FuncBuilder::new(item(1), signature(Vec::new(), I32));
        let argument = builder.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            enum_ty,
            NO_ORIGIN,
        );
        let result = builder.op(entry, OpKind::Discriminant(argument), I32, NO_ORIGIN);
        builder.terminate(entry, RTerm::Return(Some(result)));
        let func = builder.finish();
        let opts = Opts::default();
        let fused = super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        assert!(!fused.inline.contains(&argument));
        for plan in [fused, plan_of(&func, &[])] {
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js = lower(
                &interns,
                "f",
                &["produce"],
                &body,
                &func,
                &plan,
                straight(&func),
            );
            assert_eq!(js.matches("produce()").count(), 1, "{js}");
        }
    }
}

#[test]
fn an_intrinsic_with_a_prelude_emits_its_statements_before_the_binding() {
    let mut interns = world();
    let name = interns.intern_str("saturating_add");
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![U8, U8], U8));
    let x = b.param(U8, NO_ORIGIN);
    let y = b.param(U8, NO_ORIGIN);
    let sum = b.op(
        e,
        OpKind::Intrinsic {
            name,
            types: vec![U8],
            fallback: None,
            args: vec![x, y],
            track_caller: CallerLocation::None,
        },
        U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(sum)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x"), (1, "y"), (sum.0, "s")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        concat!(
            "function f(x, y) {\n  let s, $t0;\n  $t0 = x + y;\n",
            "  s = $t0 > 255 ? 255 : $t0 < 0 ? 0 : $t0;\n  return s;\n}\n"
        )
    );
}

#[test]
fn the_mul_with_overflow_intrinsic_wraps_a_32_bit_product_through_imul() {
    let mut interns = world();
    let name = interns.intern_str("mul_with_overflow");
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![U32, U32], OVERFLOW));
    let x = b.param(U32, NO_ORIGIN);
    let y = b.param(U32, NO_ORIGIN);
    let pair = b.op(
        e,
        OpKind::Intrinsic {
            name,
            types: vec![U32],
            fallback: None,
            args: vec![x, y],
            track_caller: CallerLocation::None,
        },
        OVERFLOW,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(pair)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x"), (1, "y"), (pair.0, "p")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        concat!(
            "function f(x, y) {\n  let p, $t0, $t1;\n  $t0 = x * y;\n",
            "  $t1 = Math.imul(x, y) >>> 0;\n  p = [$t1, $t1 !== $t0];\n  return p;\n}\n"
        )
    );
}

#[test]
fn an_unknown_intrinsic_falls_back_to_the_body_the_collector_emitted() {
    let mut interns = world();
    let name = interns.intern_str("not_an_intrinsic_this_backend_knows");
    let link = interns.intern_str("fallback$h0000000000000004");
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let x = b.param(I32, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Intrinsic {
            name,
            types: vec![I32],
            fallback: Some(mires_object::jir::semantic::DirectItemRef {
                item: item(4),
                link_name: link,
            }),
            args: vec![x],
            track_caller: CallerLocation::None,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(x) {\n  return fallback$h0000000000000004(x);\n}\n"
    );
}

#[test]
fn a_transmute_between_two_integers_of_one_width_remasks_the_value() {
    let interns = world();
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![U32], I32));
    let x = b.param(U32, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: x,
            from: U32,
            to: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(js, "function f(x) {\n  return x | 0;\n}\n");
}

/// `fn f(s: &mut [()]) { sink(&raw mut (*s)[index()]); sink(s as *mut ()); drop((*s)[0]) }`, and
/// the same over a zero-sized `[(); 4]` behind a reference: a zero-sized element has no storage,
/// so instead of a read of `s.buf[s.off + i]` (a `TypeError` for a slice unsized from an
/// `undefined` array) its raw pointer, the cast of the container to an element pointer
/// (`as_ptr`), and the reference its glue receives are all one address: the slice's data pointer
/// `s.buf`, or the array's own pointer `s`. The index is not spelled in the place, so the plan
/// keeps it at its definition, where its call still runs once; an `i32` element spells the same
/// index inline.
#[test]
fn a_zero_sized_element_is_a_place_with_no_storage() {
    const UNIT_SLICE: TypeId = TypeId(40);
    const REF_UNIT_SLICE: TypeId = TypeId(41);
    const RAW_UNIT: TypeId = TypeId(42);
    const UNIT_ARRAY: TypeId = TypeId(43);
    const REF_UNIT_ARRAY: TypeId = TypeId(44);
    let mut interns = world();
    let mut unit_slice = descriptor(UNIT_SLICE, TypeKind::Slice(UNIT), 0);
    unit_slice.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    unit_slice.js.is_indirect = true;
    interns.intern_type(unit_slice);
    interns.intern_type(pointer(
        REF_UNIT_SLICE,
        UNIT_SLICE,
        PointerForm::FatSlice,
        false,
    ));
    interns.intern_type(pointer(RAW_UNIT, UNIT, PointerForm::Thin, true));
    interns.intern_type(descriptor(
        UNIT_ARRAY,
        TypeKind::Array {
            element: UNIT,
            length: 4,
        },
        0,
    ));
    interns.intern_type(pointer(
        REF_UNIT_ARRAY,
        UNIT_ARRAY,
        PointerForm::Thin,
        false,
    ));
    let sink = interns.intern_str("sink");
    let index_name = interns.intern_str("index");
    let glue = interns.intern_str("drop_unit");

    for (base_ty, element_ptr) in [
        (REF_UNIT_SLICE, RAW_UNIT),
        (REF_UNIT_ARRAY, RAW_UNIT),
        (REF_SLICE, RAW_I32),
    ] {
        let zero_sized = element_ptr == RAW_UNIT;
        let mut b = FuncBuilder::new(item(1), signature(vec![base_ty], UNIT));
        let s = b.param(base_ty, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let call = |callee, args| OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: callee,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        };
        let index = b.op(e, call(index_name, Vec::new()), USIZE, NO_ORIGIN);
        let element = b.op(
            e,
            OpKind::RawView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(index)],
                mutable: true,
            },
            element_ptr,
            NO_ORIGIN,
        );
        b.effect(e, call(sink, vec![element]), NO_ORIGIN);
        if zero_sized {
            let as_ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s,
                    from: base_ty,
                    to: RAW_UNIT,
                },
                RAW_UNIT,
                NO_ORIGIN,
            );
            b.effect(e, call(sink, vec![as_ptr]), NO_ORIGIN);
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(s),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: item(3),
                        link_name: glue,
                    }),
                },
                NO_ORIGIN,
            );
        }
        b.terminate(e, RTerm::Return(None));
        let func = b.finish();
        func.verify(&interns.types).unwrap();
        let plan =
            super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        assert_eq!(
            plan.inline.contains(&index),
            !zero_sized,
            "an index the place does not spell must not be inline"
        );
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(
            &interns,
            "f",
            &["sink", "index", "drop_unit"],
            &body,
            &func,
            &plan,
            straight(&func),
        );
        assert_eq!(js.matches("index()").count(), 1, "{js}");
        if zero_sized {
            // ZST slices preserve their full slot/slice carrier (`$v0`, keeping `$o` and `$s`
            // for pointer identity on ZST fields inside structs) rather than stripping to `$v0.$b`.
            assert_eq!(js.matches("sink($v0);").count(), 2, "{js}");
            assert!(js.contains("drop_unit($v0);"), "{js}");
            assert!(!js.contains("["), "{js}");
        } else {
            assert!(js.contains(".$o + index()"), "{js}");
        }
    }
}

/// `Holder { n: i32, r: &Point }` and `[Point; 2]`, for the tests of a reference read out of a
/// place: the table [`world`] holds, plus a field and an element whose type is or holds a `Point`.
fn reference_holders(interns: &mut Interns) -> (TypeId, TypeId) {
    const HOLDER: TypeId = TypeId(50);
    const POINTS: TypeId = TypeId(51);
    let name = interns.intern_str("Holder");
    let n = interns.intern_str("n");
    let r = interns.intern_str("r");
    let fields = vec![
        field(FieldKey::Name(n), I32),
        field(FieldKey::Name(r), REF_POINT),
    ];
    let mut holder = descriptor(
        HOLDER,
        TypeKind::Adt {
            def: def(40),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name,
                fields: mires_object::index_vec::IndexVec::from(fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    holder.js.is_indirect = true;
    holder.js.needs_clone = true;
    interns.intern_type(holder);
    let mut points = descriptor(
        POINTS,
        TypeKind::Array {
            element: POINT,
            length: 2,
        },
        16,
    );
    points.js.is_indirect = true;
    points.js.needs_clone = true;
    points.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![field(FieldKey::Index(0), POINT)]),
    );
    interns.intern_type(points);
    (HOLDER, POINTS)
}

/// A direct call of `callee` with `args`, for its effect.
fn call_op(callee: StrId, args: Vec<ValueId>) -> OpKind {
    OpKind::Call {
        callee: RCallee::Direct {
            item: item(2),
            link_name: callee,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    }
}

/// A reference to an aggregate is the object, and the raw pointer made from it is the object's
/// box, however the reference was read: from a field (`a.r`), as an inline borrow of an element
/// (`xs[1]`), or from a boxed cell (`c[0]`). The slot of that expression would be the address of
/// the storage holding the reference, which `ptr::eq` tells apart from the box of the same object
/// (`examples/known-gaps/201_reference_field_pointers`, `audit_named_reference`). The address of
/// the field itself, and the pointee of a raw pointer, are still the slots they name.
#[test]
fn a_reference_read_out_of_a_place_is_a_raw_pointer_to_its_pointee() {
    let mut interns = world();
    let (holder, points) = reference_holders(&mut interns);
    let same = interns.intern_str("same");
    let ref_to_ref_point = TypeId(52);
    interns.intern_type(pointer(
        ref_to_ref_point,
        REF_POINT,
        PointerForm::Slot,
        true,
    ));

    let mut b = FuncBuilder::new(
        item(1),
        signature(vec![holder, POINT, points, RAW_POINT], UNIT),
    );
    let e = FuncBuilder::ENTRY;
    let a = b.param(holder, NO_ORIGIN);
    let h = b.param(POINT, NO_ORIGIN);
    let xs = b.param(points, NO_ORIGIN);
    let p = b.param(RAW_POINT, NO_ORIGIN);
    let raw_of = |b: &mut FuncBuilder, root: Root| {
        b.op(
            e,
            OpKind::RawView {
                root,
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_POINT,
            NO_ORIGIN,
        )
    };
    let borrow = |b: &mut FuncBuilder, root: ValueId, path: Vec<Proj>| {
        b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                mutable: false,
            },
            REF_POINT,
            NO_ORIGIN,
        )
    };

    // `same(a.r, &h)`: the pointer stored in the field, beside a fresh borrow.
    let loaded = b.op(
        e,
        OpKind::Field {
            base: a,
            variant: None,
            field: 1,
        },
        REF_POINT,
        NO_ORIGIN,
    );
    let from_field = raw_of(&mut b, Root::Value(loaded));
    let h_ref = borrow(&mut b, h, Vec::new());
    let from_local = raw_of(&mut b, Root::Value(h_ref));
    b.effect(e, call_op(same, vec![from_field, from_local]), NO_ORIGIN);

    // `same(&xs[1], &a.r as *const &Point)`: an element borrow, and the field's own address.
    let one = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let element = borrow(&mut b, xs, vec![Proj::Index(one)]);
    let from_element = raw_of(&mut b, Root::Value(element));
    let field_address = b.op(
        e,
        OpKind::RawView {
            root: Root::Value(a),
            path: vec![Proj::Field {
                field: 1,
                ty: REF_POINT,
            }],
            mutable: false,
        },
        ref_to_ref_point,
        NO_ORIGIN,
    );
    b.effect(
        e,
        call_op(same, vec![from_element, field_address]),
        NO_ORIGIN,
    );

    // `let c = &h; same(c, p)`, with `c` a boxed cell: a cell read, and a raw pointer's pointee.
    let cell = b.cell(REF_POINT, true, NO_ORIGIN);
    b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
    let h_ref = borrow(&mut b, h, Vec::new());
    b.effect(e, OpKind::CellStore { cell, v: h_ref }, NO_ORIGIN);
    let from_cell = raw_of(&mut b, Root::Cell(cell));
    let through_raw = raw_of(&mut b, Root::Value(p));
    b.effect(e, call_op(same, vec![from_cell, through_raw]), NO_ORIGIN);
    b.terminate(e, RTerm::Return(None));

    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    // The fix is in the conversion, not a loss of fusion: the loaded reference stays inline.
    assert!(plan.inline.contains(&loaded));
    assert!(plan.inline.contains(&element));
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "f",
        &["same"],
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert_eq!(
        js,
        "function f($v0, $v1, $v2, $v3) {\n  let $cell = [];\n  same(__rt.box($v0.r), __rt.box($v1));\n  same(__rt.box(__rt._track_elem($v2, 1, 8)), { $b: $v0, $o: \"r\" });\n  $cell[0] = $v1;\n  same(__rt.box($cell[0]), $v3);\n}\n"
    );
}

/// A reference-to-raw cast builds its pointer from the operand's spelling (`ptr.rs::ref_to_raw`),
/// so the planner keeps a reference loaded from a field out of it: inline, the cast would answer
/// the field's own slot.
#[test]
fn a_reference_to_raw_cast_reads_a_loaded_reference_through_a_name() {
    let mut interns = world();
    let (holder, _) = reference_holders(&mut interns);
    let same = interns.intern_str("same");
    let mut b = FuncBuilder::new(item(1), signature(vec![holder], UNIT));
    let e = FuncBuilder::ENTRY;
    let a = b.param(holder, NO_ORIGIN);
    let loaded = b.op(
        e,
        OpKind::Field {
            base: a,
            variant: None,
            field: 1,
        },
        REF_POINT,
        NO_ORIGIN,
    );
    let raw = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: loaded,
            from: REF_POINT,
            to: RAW_POINT,
        },
        RAW_POINT,
        NO_ORIGIN,
    );
    b.effect(e, call_op(same, vec![raw]), NO_ORIGIN);
    b.terminate(e, RTerm::Return(None));
    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    assert!(!plan.inline.contains(&loaded));
    assert!(plan.inline.contains(&raw));
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "f",
        &["same"],
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert_eq!(
        js,
        "function f($v0) {\n  let $v1;\n  $v1 = $v0.r;\n  same(__rt.box($v1));\n}\n"
    );
}

/// The walk keeps a place "held as a value" ([`super::place::Walk::object`], so its raw pointer
/// is the object's box) only while the place is still the object the reference names: through a
/// downcast and through every level of `#[repr(transparent)]` wrapping, and for an aggregate value
/// with no projection at all. A step into storage ends it, and the raw pointer is then the slot of
/// that storage: a real field (even one of an aggregate type), an element, and a scalar payload of
/// an enum variant. Every root is a reference read from a field and spelled inline (`$v0.w`), the
/// spelling the slot shortcut would otherwise have read as the place.
#[test]
fn a_raw_view_boxes_a_held_object_until_a_step_reaches_storage() {
    const W: TypeId = TypeId(53);
    const W2: TypeId = TypeId(54);
    const REF_W2: TypeId = TypeId(55);
    const REF_SHAPE: TypeId = TypeId(56);
    const RAW_SHAPE: TypeId = TypeId(57);
    const HOLDS: TypeId = TypeId(58);
    const REF_HOLDS: TypeId = TypeId(59);
    const REF_POINTS: TypeId = TypeId(60);
    const REFS: TypeId = TypeId(61);
    let mut interns = world();
    let (_, points) = reference_holders(&mut interns);
    let same = interns.intern_str("same");
    let mut name = |text: &str| interns.intern_str(text);
    let (wrapper, holds_name, refs_name) = (name("W"), name("Holds"), name("Refs"));
    let (p, n, w, s, h, xs, pt) = (
        name("p"),
        name("n"),
        name("w"),
        name("s"),
        name("h"),
        name("xs"),
        name("pt"),
    );
    // `#[repr(transparent)] struct W(Point); #[repr(transparent)] struct W2(W);`
    for (id, inner, def_n) in [(W, POINT, 41), (W2, W, 42)] {
        let fields = vec![field(FieldKey::Index(0), inner)];
        let mut ty = descriptor(
            id,
            TypeKind::Adt {
                def: def(def_n),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: wrapper,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        ty.js.is_indirect = true;
        ty.js.needs_clone = true;
        ty.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: inner,
        });
        ty.js.peeled = POINT;
        interns.intern_type(ty);
    }
    let mut record = |id: TypeId, def_n: u64, name: StrId, fields: Vec<FieldDescriptor>| {
        let mut ty = descriptor(
            id,
            TypeKind::Adt {
                def: def(def_n),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
        );
        ty.js.is_indirect = true;
        ty.js.needs_clone = true;
        interns.intern_type(ty);
    };
    // `struct Holds { p: Point, n: i32 }`: a field of an aggregate type is still storage.
    record(
        HOLDS,
        43,
        holds_name,
        vec![
            field(FieldKey::Name(p), POINT),
            field(FieldKey::Name(n), I32),
        ],
    );
    // `struct Refs<'a> { w: &W2, s: &Shape, h: &Holds, xs: &[Point; 2], pt: Point }`.
    record(
        REFS,
        44,
        refs_name,
        vec![
            field(FieldKey::Name(w), REF_W2),
            field(FieldKey::Name(s), REF_SHAPE),
            field(FieldKey::Name(h), REF_HOLDS),
            field(FieldKey::Name(xs), REF_POINTS),
            field(FieldKey::Name(pt), POINT),
        ],
    );
    interns.intern_type(pointer(REF_W2, W2, PointerForm::Thin, false));
    interns.intern_type(pointer(REF_SHAPE, SHAPE, PointerForm::Thin, false));
    interns.intern_type(pointer(RAW_SHAPE, SHAPE, PointerForm::Slot, true));
    interns.intern_type(pointer(REF_HOLDS, HOLDS, PointerForm::Thin, false));
    interns.intern_type(pointer(REF_POINTS, points, PointerForm::Thin, false));

    let mut b = FuncBuilder::new(item(1), signature(vec![REFS, USIZE], UNIT));
    let e = FuncBuilder::ENTRY;
    let refs = b.param(REFS, NO_ORIGIN);
    let index = b.param(USIZE, NO_ORIGIN);
    // `&raw const <path>` of `refs.<field>`, the field read right before it so it is inline.
    let raw = |b: &mut FuncBuilder, field: u32, field_ty: TypeId, path: Vec<Proj>, ty: TypeId| {
        let loaded = b.op(
            e,
            OpKind::Field {
                base: refs,
                variant: None,
                field,
            },
            field_ty,
            NO_ORIGIN,
        );
        b.op(
            e,
            OpKind::RawView {
                root: Root::Value(loaded),
                path,
                mutable: false,
            },
            ty,
            NO_ORIGIN,
        )
    };
    let wrapped = vec![
        Proj::Deref,
        Proj::Field { field: 0, ty: W },
        Proj::Field {
            field: 0,
            ty: POINT,
        },
    ];
    let pairs = [
        // `&raw const (*refs.w).0.0` and `&raw const *(refs.s as Named)`: still the object.
        [
            (0, REF_W2, wrapped, RAW_POINT),
            (
                1,
                REF_SHAPE,
                vec![Proj::Deref, Proj::Downcast { variant: 3 }],
                RAW_SHAPE,
            ),
        ],
        // `&raw const (*refs.h).p` and `&raw const (*refs.xs)[index]`: storage.
        [
            (
                2,
                REF_HOLDS,
                vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: POINT,
                    },
                ],
                RAW_POINT,
            ),
            (
                3,
                REF_POINTS,
                vec![Proj::Deref, Proj::Index(index)],
                RAW_POINT,
            ),
        ],
        // `&raw const (*refs.s as Num).0` is storage; `&raw const refs.pt` read as a value is not.
        [
            (
                1,
                REF_SHAPE,
                vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: I32 },
                ],
                RAW_I32,
            ),
            (4, POINT, Vec::new(), RAW_POINT),
        ],
    ];
    for pair in pairs {
        let args = pair
            .into_iter()
            .map(|(field, field_ty, path, ty)| raw(&mut b, field, field_ty, path, ty))
            .collect();
        b.effect(e, call_op(same, args), NO_ORIGIN);
    }
    b.terminate(e, RTerm::Return(None));

    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "f",
        &["same"],
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert_eq!(
        js,
        "function f($v0, $v1) {\n  let $v12;\n  same(__rt.box($v0.w), __rt.box($v0.s));\n  same({ $b: $v0.h, $o: \"p\", $f: 1 }, { $b: $v0.xs, $o: $v1 });\n  $v12 = $v0.pt;\n  same({ $b: $v0.s, $o: \"_0\", $bo: 0 }, __rt.box($v12));\n}\n"
    );
}

#[test]
fn i64_pair_needed_helpers_co_locate_writers_with_shared_statics() {
    let referenced: BTreeSet<JsName> = [
        super::i64_pair::HELPER_MUL,
        super::i64_pair::HELPER_MUL_OVF,
        super::i64_pair::HELPER_DIV,
    ]
    .into_iter()
    .map(|name| JsName::new(name.to_owned()))
    .collect();
    let items = super::i64_pair::needed_helper_items(&referenced, &BTreeSet::new());
    let hi = items
        .iter()
        .find(|item| item.name.as_str() == super::i64_pair::HELPER_HI)
        .expect("HELPER_HI present");
    let hi_refs: BTreeSet<&str> = hi.refs.iter().map(|r| r.as_str()).collect();
    assert!(hi_refs.contains(super::i64_pair::HELPER_MUL));
    assert!(hi_refs.contains(super::i64_pair::HELPER_MUL_OVF));
    assert!(hi_refs.contains(super::i64_pair::HELPER_DIV));
    assert!(!hi_refs.contains(super::i64_pair::HELPER_F2I));

    let ovf = items
        .iter()
        .find(|item| item.name.as_str() == super::i64_pair::HELPER_OVF)
        .expect("HELPER_OVF present");
    let ovf_refs: BTreeSet<&str> = ovf.refs.iter().map(|r| r.as_str()).collect();
    assert!(ovf_refs.contains(super::i64_pair::HELPER_MUL_OVF));
}

#[test]
fn i64_pair_pack_8_bytes_masks_dynamic_inputs_with_255() {
    let (lo, hi) = super::i64_pair::pack_8_bytes([
        jsast::id("b0"),
        jsast::num(-1.0),
        jsast::id("b2"),
        jsast::id("b3"),
        jsast::id("b4"),
        jsast::id("b5"),
        jsast::id("b6"),
        jsast::id("b7"),
    ])
    .into_pair();
    assert_eq!(
        jsast::expr_to_string(&lo),
        "b0 & 255 | 255 << 8 | ((b2 & 255) << 16 | b3 << 24)"
    );
    assert_eq!(
        jsast::expr_to_string(&hi),
        "b4 & 255 | (b5 & 255) << 8 | ((b6 & 255) << 16 | b7 << 24)"
    );
}

#[test]
fn flat_abi_i64_pair_param_with_param_cell_declares_box_instead_of_rebinding_missing_name() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I64, I64], I64));
    let x = b.param(I64, NO_ORIGIN);
    let y = b.param(I64, NO_ORIGIN);
    let cell = b.cell(I64, true, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    b.effect(e, OpKind::CellAlloc(cell), NO_ORIGIN);
    b.effect(e, OpKind::CellStore { cell, v: x }, NO_ORIGIN);
    let ptr = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr, v: y }, NO_ORIGIN);
    let loaded = b.op(e, OpKind::CellLoad(cell), I64, NO_ORIGIN);
    b.terminate(e, RTerm::Return(Some(loaded)));
    let func = b.finish();

    let mut plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    plan.names.insert(x, "x".to_owned());
    plan.names.insert(y, "y".to_owned());
    plan.cell_names.insert(cell, "x".to_owned());
    plan.param_cells.insert(cell, x);

    let flat_i64 = crate::plan::abi_flat::FlatParam::i64_pair(I64);
    let target_abi = crate::plan::abi_flat::FlatSig {
        params: vec![Some(flat_i64.clone()), Some(flat_i64)],
        result: None,
        spill: 0,
        returns_out_field: false,
    };

    let body = body_of(fn_body_kind(), func.sig.clone());
    let opts = Opts::default();
    let name = JsName::new("callee_addr_taken".to_owned());
    let summary = summary(&[]);
    let abi = crate::plan::abi_flat::AbiPlan::for_target_test(item(1), name.clone(), target_abi);
    let _plans_11 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let _phase_11 = crate::lower::LoweringPhase::Final {
        abi: Some(crate::lower::ActiveAbi::new(&abi)),
        bigints: None,
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_11,
        ascii: None,
    };
    let lowered =
        function::lower_raw(&input, &func, &plan, straight(&func), _phase_11).expect("lowers");
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains("function callee_addr_taken(x$lo, x$hi, y$lo, y$hi)"),
        "expected expanded signature, got:\n{js}"
    );
    assert!(
        js.contains("let x = [];") || js.contains("let x = [],"),
        "expected boxed param cell declaration for expanded param, got:\n{js}"
    );
    assert!(
        js.contains("x[0] = "),
        "expected CellStore through boxed cell `x[0] = ...`, got:\n{js}"
    );
    assert!(
        !js.contains("\n  x = ["),
        "must not reassign undeclared `x = [...]`, got:\n{js}"
    );
}

#[test]
fn i64_pair_to_f32_uses_sticky_helpers_without_double_rounding() {
    let pair = super::i64_pair::I64PairExpr::from_names("lo", "hi");
    let u32_expr = super::i64_pair::i64_pair_to_float(false, 32, pair.clone());
    let i32_expr = super::i64_pair::i64_pair_to_float(true, 32, pair.clone());
    let u64_expr = super::i64_pair::i64_pair_to_float(false, 64, pair);
    assert_eq!(jsast::expr_to_string(&u32_expr), "$__mires_u64_f32(lo, hi)");
    assert_eq!(jsast::expr_to_string(&i32_expr), "$__mires_i64_f32(lo, hi)");
    assert_eq!(
        jsast::expr_to_string(&u64_expr),
        "(hi >>> 0) * 4294967296 + (lo >>> 0)"
    );
    let preamble = super::i64_pair::helper_preamble_js();
    assert!(preamble.contains("function $__mires_u64_f32(a,b)"));
    assert!(preamble.contains("function $__mires_i64_f32(a,b)"));
}

#[test]
fn i64_pair_fast_ops_mul_rotate_and_div_u32_fast_path() {
    let preamble = super::i64_pair::helper_preamble_js();
    assert!(
        preamble.contains("if(!e&&(b|d)===0&&c!==0)"),
        "expected u32 fast path in HELPER_DIV:\n{preamble}"
    );

    let mut interns = world();
    let u64_ty = TypeId(90);
    interns.types.insert(int(u64_ty, false, 64));
    let rot_left = interns.intern_str("rotate_left");
    let rot_right = interns.intern_str("rotate_right");

    let mut b = FuncBuilder::new(item(1), signature(vec![u64_ty], u64_ty));
    let x = b.param(u64_ty, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let c5 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: mires_object::jir::types::IntWidth::W64,
        }),
        u64_ty,
        NO_ORIGIN,
    );
    let c8 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: mires_object::jir::types::IntWidth::W64,
        }),
        u64_ty,
        NO_ORIGIN,
    );
    let c31 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 31,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let c33 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 33,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let m5 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: x,
            r: c5,
            ty: u64_ty,
        },
        u64_ty,
        NO_ORIGIN,
    );
    let m8 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: m5,
            r: c8,
            ty: u64_ty,
        },
        u64_ty,
        NO_ORIGIN,
    );
    let rl = b.op(
        e,
        OpKind::Intrinsic {
            name: rot_left,
            types: vec![u64_ty],
            fallback: None,
            args: vec![m8, c31],
            track_caller: CallerLocation::None,
        },
        u64_ty,
        NO_ORIGIN,
    );
    let rr = b.op(
        e,
        OpKind::Intrinsic {
            name: rot_right,
            types: vec![u64_ty],
            fallback: None,
            args: vec![rl, c33],
            track_caller: CallerLocation::None,
        },
        u64_ty,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(rr)));
    let func = b.finish();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower_with(
        &interns,
        "fast_u64",
        &body,
        &func,
        &plan,
        straight(&func),
        LowerWithOpts::default(),
    );
    assert!(
        !js.contains(super::i64_pair::HELPER_MUL),
        "small const mul must inline instead of calling HELPER_MUL:\n{js}"
    );
    assert!(
        js.contains("Math.imul("),
        "mul by 5 should inline Math.imul 16-bit split:\n{js}"
    );
    assert!(
        js.contains("<< 3"),
        "mul by 8 should lower via shift:\n{js}"
    );
    assert!(
        !js.contains("& 63"),
        "constant rotate should emit branchless Int32 shifts without & 63:\n{js}"
    );
}

#[test]
fn ptr_str_len_folding_bytes_str_fusion_and_single_eval_byte_ptr() {
    let mut interns = world();
    let raw_u8 = TypeId(91);
    interns.types.insert(descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    ));
    let link = interns.intern_str("next_str");
    let ptr_link = interns.intern_str("next_ptr");

    // Direct `str_len` and `str_to_bytes` simplifications.
    let hello = interns.intern_str("hello");
    let mut b0 = FuncBuilder::new(item(1), signature(Vec::new(), USIZE));
    let s_lit = b0.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Str(hello)),
        STR_REF,
        NO_ORIGIN,
    );
    let len0 = b0.op(
        FuncBuilder::ENTRY,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s_lit,
            ty: STR_REF,
        },
        USIZE,
        NO_ORIGIN,
    );
    b0.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len0)));
    let f0 = b0.finish();
    let p0 = super::super::fuse::plan_raw(&f0, None, &interns.types, &interns, &Opts::default());
    let body0 = body_of(fn_body_kind(), f0.sig.clone());
    let js0 = lower_with(
        &interns,
        "lit_len",
        &body0,
        &f0,
        &p0,
        straight(&f0),
        LowerWithOpts::default(),
    );
    assert!(
        js0.contains("return 5;") && !js0.contains("str_len"),
        "constant string literal length must fold to 5:\n{js0}"
    );

    // Non-trivial `&str -> *const u8` evaluates `str_bytes` once and preserves `off`.
    let mut b1 = FuncBuilder::new(item(2), signature(vec![USIZE], raw_u8));
    let n1 = b1.param(USIZE, NO_ORIGIN);
    let e1 = FuncBuilder::ENTRY;
    let call_s = b1.op(
        e1,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: link,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        STR_REF,
        NO_ORIGIN,
    );
    let ptr_u8 = b1.op(
        e1,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: call_s,
            from: STR_REF,
            to: raw_u8,
        },
        raw_u8,
        NO_ORIGIN,
    );
    let call_p = b1.op(
        e1,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(4),
                link_name: ptr_link,
            },
            args: vec![ptr_u8],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    let added_p = b1.op(
        e1,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: call_p,
            r: n1,
            ty: RAW_I32,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    let back_u8 = b1.op(
        e1,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: added_p,
            from: RAW_I32,
            to: raw_u8,
        },
        raw_u8,
        NO_ORIGIN,
    );
    b1.terminate(e1, RTerm::Return(Some(back_u8)));
    let f1 = b1.finish();
    let p1 = super::super::fuse::plan_raw(&f1, None, &interns.types, &interns, &Opts::default());
    let body1 = body_of(fn_body_kind(), f1.sig.clone());
    let js1 = lower_with(
        &interns,
        "str_ptr_and_offset",
        &body1,
        &f1,
        &p1,
        straight(&f1),
        LowerWithOpts::default(),
    );
    assert_eq!(
        js1.matches("__rt.bstr_bytes(").count(),
        1,
        "bstr_bytes must be evaluated once:\n{js1}"
    );
    assert!(
        js1.contains(".$o") && !js1.contains("$o: 0"),
        "str_to_byte_ptr must preserve sb.$o:\n{js1}"
    );
    assert_eq!(
        js1.matches("next_ptr(").count(),
        1,
        "pointer offset must evaluate non-trivial pointer operand once:\n{js1}"
    );
}

#[test]
fn fuse_local_bytes_str_eliminates_roundtrip_local() {
    let mut interns = world();
    let slice_u8 = TypeId(92);
    interns
        .types
        .insert(descriptor(slice_u8, TypeKind::Slice(U8), 8));
    let ref_slice_u8 = TypeId(93);
    let mut ref_slice_desc = pointer(ref_slice_u8, slice_u8, PointerForm::FatSlice, false);
    ref_slice_desc.kind = TypeKind::Reference {
        pointee: slice_u8,
        mutable: false,
    };
    interns.types.insert(ref_slice_desc);

    let mut b = FuncBuilder::new(item(1), signature(vec![ref_slice_u8], USIZE));
    let raw_bytes = b.param(ref_slice_u8, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let str_val = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: raw_bytes,
            from: ref_slice_u8,
            to: STR_REF,
        },
        STR_REF,
        NO_ORIGIN,
    );
    let len = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: str_val,
            ty: STR_REF,
        },
        USIZE,
        NO_ORIGIN,
    );
    let back_bytes = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: str_val,
            from: STR_REF,
            to: ref_slice_u8,
        },
        ref_slice_u8,
        NO_ORIGIN,
    );
    let len2 = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: back_bytes,
            ty: ref_slice_u8,
        },
        USIZE,
        NO_ORIGIN,
    );
    let sum = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: len,
            r: len2,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(sum)));
    let mut func = b.finish();
    assert!(
        crate::opt::dce::run(&mut func, &interns.types),
        "expected SSA DCE to fold immutable &[u8] -> &str round-trip"
    );

    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let name = JsName::new("sb_len".to_owned());
    let summary = summary(&[]);
    let _plans_12 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_12,
        ascii: None,
    };
    let lowered = function::lower_raw(
        &input,
        &func,
        &plan,
        straight(&func),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("lowers");
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        !js.contains("__rt.bstr_of") && !js.contains("__rt.bstr_bytes"),
        "expected fuse_local_bytes_str to eliminate bstr_of/length/bstr_bytes roundtrip:\n{js}"
    );
    assert!(
        js.contains(".$l"),
        "expected direct .$l read after fusion:\n{js}"
    );
}

#[test]
fn simplify_addr_zero_eq_lowers_to_ptr_is_null() {
    let mut interns = world();
    let raw_u8 = TypeId(91);
    interns.types.insert(descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    ));

    let mut b = FuncBuilder::new(item(1), signature(vec![raw_u8, RAW_I32], BOOL));
    let p_u8 = b.param(raw_u8, NO_ORIGIN);
    let p_i32 = b.param(RAW_I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let zero1 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let zero2 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let a1 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_u8,
            from: raw_u8,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let a4 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_i32,
            from: RAW_I32,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let eq_null = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: a1,
            r: zero1,
            ty: BOOL,
        },
        BOOL,
        NO_ORIGIN,
    );
    let ne_null = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: a4,
            r: zero2,
            ty: BOOL,
        },
        BOOL,
        NO_ORIGIN,
    );
    let both = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: eq_null,
            r: ne_null,
            ty: BOOL,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(both)));
    let func = b.finish();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower_with(
        &interns,
        "check_nulls",
        &body,
        &func,
        &plan,
        straight(&func),
        LowerWithOpts::default(),
    );
    assert!(!js.contains("__rt.addr("), "{js}");
    assert!(js.contains("__rt.ptr_is_null("), "{js}");
    assert!(js.contains(", 4)"), "align=4 must be preserved: {js}");
}

#[test]
fn simplify_addr_align_mask_lowers_bitand_and_rem() {
    let mut interns = world();
    let raw_u8 = TypeId(91);
    interns.types.insert(descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    ));

    let mut b = FuncBuilder::new(item(1), signature(vec![raw_u8, RAW_I32], USIZE));
    let p_u8 = b.param(raw_u8, NO_ORIGIN);
    let p_i32 = b.param(RAW_I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;

    // 1. `(p_u8 as usize) & 3` -> `__rt.ptr_align_mask(p_u8, 1, 3)`
    let a1 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_u8,
            from: raw_u8,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let m3 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let r1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: a1,
            r: m3,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );

    // 2. `15 & (p_i32 as usize)` (commuted) -> `__rt.ptr_align_mask(p_i32, 4, 15)`
    let a2 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_i32,
            from: RAW_I32,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let m15 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 15,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let r2 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: m15,
            r: a2,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );

    // 3. `(p_u8 as usize) % 8` -> `__rt.ptr_align_mask(p_u8, 1, 7)`
    let a3 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_u8,
            from: raw_u8,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let d8 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 8,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let r3 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Rem,
            l: a3,
            r: d8,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );

    let s1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: r1,
            r: r2,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let s2 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s1,
            r: r3,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(s2)));
    let func = b.finish();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower_with(
        &interns,
        "check_aligns",
        &body,
        &func,
        &plan,
        straight(&func),
        LowerWithOpts::default(),
    );
    assert!(!js.contains("__rt.addr("), "expected zero addr mints: {js}");
    assert!(js.contains("__rt.ptr_align_mask("), "{js}");
    assert!(js.contains(", 1, 3)"), "expected mask 3: {js}");
    assert!(js.contains(", 4, 15)"), "expected align=4 mask 15: {js}");
    assert!(js.contains(", 1, 7)"), "expected % 8 -> mask 7: {js}");

    // Negative check: align > 16 (`& 31` or `% 32`) MUST keep `__rt.addr`.
    let mut b_big = FuncBuilder::new(item(2), signature(vec![raw_u8], USIZE));
    let p_big = b_big.param(raw_u8, NO_ORIGIN);
    let eb = FuncBuilder::ENTRY;
    let ab = b_big.op(
        eb,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_big,
            from: raw_u8,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let m31 = b_big.op(
        eb,
        OpKind::Const(ConstTree::Scalar {
            bits: 31,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let rb = b_big.op(
        eb,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: ab,
            r: m31,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b_big.terminate(eb, RTerm::Return(Some(rb)));
    let func_big = b_big.finish();
    let plan_big =
        super::super::fuse::plan_raw(&func_big, None, &interns.types, &interns, &Opts::default());
    let body_big = body_of(fn_body_kind(), func_big.sig.clone());
    let js_big = lower_with(
        &interns,
        "check_big_align",
        &body_big,
        &func_big,
        &plan_big,
        straight(&func_big),
        LowerWithOpts::default(),
    );
    assert!(
        js_big.contains("__rt.addr(") && !js_big.contains("__rt.ptr_align_mask("),
        "mask > 15 must NOT use ptr_align_mask: {js_big}"
    );

    // Dynamic mask check: `(p_u8 as usize) & mask` guards `__rt.addr` with `<= 15 ? __rt.ptr_align_mask`.
    let mut b_dyn = FuncBuilder::new(item(3), signature(vec![raw_u8, USIZE], USIZE));
    let p_dyn = b_dyn.param(raw_u8, NO_ORIGIN);
    let m_dyn = b_dyn.param(USIZE, NO_ORIGIN);
    let ed = FuncBuilder::ENTRY;
    let ad = b_dyn.op(
        ed,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: p_dyn,
            from: raw_u8,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let rd = b_dyn.op(
        ed,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: ad,
            r: m_dyn,
            ty: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b_dyn.terminate(ed, RTerm::Return(Some(rd)));
    let func_dyn = b_dyn.finish();
    let plan_dyn =
        super::super::fuse::plan_raw(&func_dyn, None, &interns.types, &interns, &Opts::default());
    let body_dyn = body_of(fn_body_kind(), func_dyn.sig.clone());
    let js_dyn = lower_with(
        &interns,
        "check_dyn_align",
        &body_dyn,
        &func_dyn,
        &plan_dyn,
        straight(&func_dyn),
        LowerWithOpts::default(),
    );
    assert!(
        js_dyn.contains("<= 15")
            && js_dyn.contains("__rt.ptr_align_mask(")
            && js_dyn.contains("__rt.addr("),
        "dynamic align mask must guard __rt.addr with <= 15 ptr_align_mask fast path: {js_dyn}"
    );
}

#[test]
fn caller_location_value_disambiguates_core_location_from_user_location_struct() {
    use mires_object::jir::{Origin, OriginId, OriginKind, OriginTable, SourceFact};

    let mut interns = world();
    let loc_name = interns.intern_str("Location");
    let name_key = interns.intern_str("name");
    let x_key = interns.intern_str("x");
    let y_key = interns.intern_str("y");

    let user_loc_ty = TypeId(9901);
    let user_loc_ref_ty = TypeId(9902);
    let mut user_loc = descriptor(
        user_loc_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: loc_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(name_key), STR_REF),
                    field(FieldKey::Name(x_key), U32),
                    field(FieldKey::Name(y_key), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        12,
    );
    user_loc.js.is_indirect = true;
    user_loc.js.needs_clone = true;
    interns.intern_type(user_loc);
    interns.intern_type(pointer(
        user_loc_ref_ty,
        user_loc_ty,
        PointerForm::Thin,
        false,
    ));

    // Re-register `LOCATION` under a distinct crate id (`99`) so both `Intrinsic("caller_location")`
    // and non-intrinsic `track_caller` calls resolve `core`'s `(file, line, column)`.
    let file_key = interns.intern_str("file");
    let line_key = interns.intern_str("line");
    let col_key = interns.intern_str("column");
    let mut core_loc = descriptor(
        LOCATION,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 16,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: loc_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(file_key), STR_REF),
                    field(FieldKey::Name(line_key), U32),
                    field(FieldKey::Name(col_key), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        12,
    );
    core_loc.js.is_indirect = true;
    core_loc.js.needs_clone = true;
    interns.types.replace(core_loc);

    let file_id = interns.intern_str("probe.rs");
    let intr_name = interns.intern_str("caller_location");
    let link = interns.intern_str("tc_callee$h2");
    let item_path = interns.intern_str("test::fn");
    let fact = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 12,
        col: 3,
    });
    let origins = OriginTable {
        origins: IndexVec::from(vec![Origin {
            kind: OriginKind::Statement,
            source: Some(fact),
            local_name: None,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: IndexVec::new(),
        locals: IndexVec::new(),
        item_path,
        root: None,
    };

    // 1) Direct `caller_location` intrinsic alongside `&user::Location` parameter.
    let e = FuncBuilder::ENTRY;
    let mut b1 = FuncBuilder::new(item(1), signature(vec![user_loc_ref_ty], REF_LOCATION));
    let _u = b1.param(user_loc_ref_ty, NO_ORIGIN);
    let call_intr = b1.op(
        e,
        OpKind::Intrinsic {
            name: intr_name,
            types: Vec::new(),
            fallback: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        },
        REF_LOCATION,
        OriginId(0),
    );
    b1.terminate(e, RTerm::Return(Some(call_intr)));
    let f1 = b1.finish();
    let p1 = plan_of(&f1, &[(0, "u")]);
    let body1 = body_of(fn_body_kind(), f1.sig.clone());
    let _plans_13 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut input1 = LowerInput {
        name: &JsName::new("direct_intr".to_owned()),
        summary: &summary(&[]),
        body: crate::item::BodyRef::Decoded(&body1),
        origins: Some(&origins),
        interns: &interns,
        table: &interns.types,
        opts: &Opts::default(),
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_13,
        ascii: None,
    };
    let js1 = jsast::stmt_to_string(
        &function::lower_raw(
            &input1,
            &f1,
            &p1,
            straight(&f1),
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("direct caller_location lowers")
        .decl,
    );
    assert!(
        js1.contains("file:")
            && js1.contains("line:")
            && js1.contains("column:")
            && !js1.contains("name:"),
        "{js1}"
    );

    // 2) Call to another `#[track_caller]` fn without `caller_location` intrinsic in caller body.
    let mut b2 = FuncBuilder::new(item(1), signature(vec![user_loc_ref_ty], I32));
    let _u2 = b2.param(user_loc_ref_ty, NO_ORIGIN);
    let call_tc = b2.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: link,
            },
            args: Vec::new(),
            track_caller: CallerLocation::Site(fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        OriginId(0),
    );
    b2.terminate(e, RTerm::Return(Some(call_tc)));
    let f2 = b2.finish();
    let p2 = plan_of(&f2, &[(0, "u")]);
    let mut items = super::host::ItemIndex::new();
    items.insert(
        item(2),
        super::host::ItemEntry {
            name: "tc_callee$h2".to_owned(),
            params: Some(1),
            result: Some(I32),
            arguments: Vec::new(),
            caller_location: true,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let plans2 = crate::lower::WholeProgramPlans {
        items: &items,
        ..crate::lower::WholeProgramPlans::default()
    };
    input1.plans = &plans2;
    let body2 = body_of(fn_body_kind(), f2.sig.clone());
    input1.body = crate::item::BodyRef::Decoded(&body2);
    let js2 = jsast::stmt_to_string(
        &function::lower_raw(
            &input1,
            &f2,
            &p2,
            straight(&f2),
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("forwarding track_caller call lowers")
        .decl,
    );
    assert!(
        js2.contains("file:")
            && js2.contains("line:")
            && js2.contains("column:")
            && !js2.contains("name:"),
        "{js2}"
    );

    // 3) Third-crate (`alloc`) caller whose crate-scope TypeTable mentions `user::Location`,
    //    while `core` panic item in `ItemIndex` carries `is_core: true`.
    let alloc_item = ItemId {
        definition: DefinitionId {
            crate_id: 77,
            local_hash: 500,
        },
        instantiation: 0,
    };
    let core_panic_item = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 501,
        },
        instantiation: 0,
    };
    let mut b3 = FuncBuilder::new(alloc_item, signature(vec![], I32));
    let call_panic = b3.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: core_panic_item,
                link_name: link,
            },
            args: Vec::new(),
            track_caller: CallerLocation::Site(fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        OriginId(0),
    );
    b3.terminate(e, RTerm::Return(Some(call_panic)));
    let f3 = b3.finish();
    let p3 = plan_of(&f3, &[]);
    let mut items3 = super::host::ItemIndex::new();
    items3.insert(
        core_panic_item,
        super::host::ItemEntry {
            name: "tc_callee$h2".to_owned(),
            params: Some(1),
            result: Some(I32),
            arguments: Vec::new(),
            caller_location: true,
            caller_location_def: None,
            is_core: true,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let body3 = body_of(fn_body_kind(), f3.sig.clone());
    let _plans_14 = crate::lower::WholeProgramPlans {
        items: &items3,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input3 = LowerInput {
        name: &JsName::new("alloc_caller".to_owned()),
        summary: &summary(&[]),
        body: crate::item::BodyRef::Decoded(&body3),
        origins: Some(&origins),
        interns: &interns,
        table: &interns.types,
        opts: &Opts::default(),
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_14,
        ascii: None,
    };
    let js3 = jsast::stmt_to_string(
        &function::lower_raw(
            &input3,
            &f3,
            &p3,
            straight(&f3),
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("cross-crate alloc caller resolves core Location via is_core")
        .decl,
    );
    assert!(
        js3.contains("file:")
            && js3.contains("line:")
            && js3.contains("column:")
            && !js3.contains("name:"),
        "{js3}"
    );
}

#[test]
fn signed_niche_from_scalar_compares_signed_literal() {
    let mut interns = world();
    let i8_ty = TypeId(901);
    let ordering = TypeId(902);
    let opt_ordering = TypeId(903);
    interns.intern_type(int(i8_ty, true, 8));

    let less = interns.intern_str("Less");
    let equal = interns.intern_str("Equal");
    let greater = interns.intern_str("Greater");
    let mut ord_desc = descriptor(
        ordering,
        TypeKind::Adt {
            def: def(902),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(less, Vec::new(), -1, Some(255)),
                    variant(equal, Vec::new(), 0, Some(0)),
                    variant(greater, Vec::new(), 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    ord_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: true,
        });
    interns.intern_type(ord_desc);

    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let mut opt_ord = descriptor(
        opt_ordering,
        TypeKind::Adt {
            def: def(903),
            args: vec![ordering],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, None),
                    variant(some, vec![field(FieldKey::Name(f0), ordering)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Niche(
                    mires_object::jir::types::Niche {
                        untagged_variant: mires_object::jir::types::VariantIdx(1),
                        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                        niche_start: 254,
                        valid_range: (255, 1),
                    },
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    opt_ord.js.is_indirect = true;
    opt_ord.js.needs_clone = true;
    opt_ord.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(opt_ord);

    // i8 -> Option<Ordering> compares against -2 (NOT 254!)
    let mut b = FuncBuilder::new(item(901), signature(vec![i8_ty], opt_ordering));
    let e = FuncBuilder::ENTRY;
    let p = b.param(i8_ty, NO_ORIGIN);
    let cast = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p,
            from: i8_ty,
            to: opt_ordering,
        },
        opt_ordering,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(cast)));
    let func = b.finish();
    let plan = plan_of(&func, &[(p.0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "dec_i8",
        &[],
        &body,
        &func,
        &plan,
        straight(&func),
    );
    assert!(js.contains("$n === -2"), "{js}");
    assert!(!js.contains("$n === 254"), "{js}");

    // u8 -> Option<Ordering> compares against 254 and sign-extends payload to i8
    let mut b2 = FuncBuilder::new(item(902), signature(vec![U8], opt_ordering));
    let p2 = b2.param(U8, NO_ORIGIN);
    let cast2 = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p2,
            from: U8,
            to: opt_ordering,
        },
        opt_ordering,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(cast2)));
    let func2 = b2.finish();
    let plan2 = plan_of(&func2, &[(p2.0, "x")]);
    let body2 = body_of(fn_body_kind(), func2.sig.clone());
    let js2 = lower(
        &interns,
        "dec_u8",
        &[],
        &body2,
        &func2,
        &plan2,
        straight(&func2),
    );
    assert!(js2.contains("$n === 254"), "{js2}");
    assert!(js2.contains("<< 24"), "{js2}");
}

#[test]
fn wide_u128_high_bit_niche_roundtrips_without_sign_flip() {
    let mut interns = world();
    let u128_ty = TypeId(910);
    let i128_ty = TypeId(911);
    let hi_enum = TypeId(912);
    let opt_hi = TypeId(913);
    interns.intern_type(int(u128_ty, false, 128));
    interns.intern_type(int(i128_ty, true, 128));

    let a_name = interns.intern_str("A");
    let b_name = interns.intern_str("B");
    let mut hi_desc = descriptor(
        hi_enum,
        TypeKind::Adt {
            def: def(912),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(a_name, Vec::new(), 0, Some(0)),
                    variant(b_name, Vec::new(), 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W128),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        16,
    );
    hi_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W128,
            signed: false,
        });
    interns.intern_type(hi_desc);

    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let mut opt_desc = descriptor(
        opt_hi,
        TypeKind::Adt {
            def: def(913),
            args: vec![hi_enum],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, None),
                    variant(some, vec![field(FieldKey::Name(f0), hi_enum)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Niche(
                    mires_object::jir::types::Niche {
                        untagged_variant: mires_object::jir::types::VariantIdx(1),
                        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                        niche_start: u128::MAX,
                        valid_range: (0, 1),
                    },
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        16,
    );
    opt_desc.js.is_indirect = true;
    opt_desc.js.needs_clone = true;
    opt_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(opt_desc);

    let e = FuncBuilder::ENTRY;
    // u128 -> opt_hi must compare against 340282366920938463463374607431768211455n
    let mut bd = FuncBuilder::new(item(910), signature(vec![u128_ty], opt_hi));
    let pd = bd.param(u128_ty, NO_ORIGIN);
    let cd = bd.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: pd,
            from: u128_ty,
            to: opt_hi,
        },
        opt_hi,
        NO_ORIGIN,
    );
    bd.terminate(e, RTerm::Return(Some(cd)));
    let fd = bd.finish();
    let js_dec = lower(
        &interns,
        "dec_u128",
        &[],
        &body_of(fn_body_kind(), fd.sig.clone()),
        &fd,
        &plan_of(&fd, &[(pd.0, "x")]),
        straight(&fd),
    );
    assert!(
        js_dec.contains("340282366920938463463374607431768211455n"),
        "{js_dec}"
    );
    assert!(!js_dec.contains("-1n"), "{js_dec}");

    // opt_hi -> u128 must encode None as 340282366920938463463374607431768211455n (NOT -1n!)
    let mut be = FuncBuilder::new(item(911), signature(vec![opt_hi], u128_ty));
    let pe = be.param(opt_hi, NO_ORIGIN);
    let ce = be.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: pe,
            from: opt_hi,
            to: u128_ty,
        },
        u128_ty,
        NO_ORIGIN,
    );
    be.terminate(e, RTerm::Return(Some(ce)));
    let fe = be.finish();
    let js_enc = lower(
        &interns,
        "enc_u128",
        &[],
        &body_of(fn_body_kind(), fe.sig.clone()),
        &fe,
        &plan_of(&fe, &[(pe.0, "x")]),
        straight(&fe),
    );
    assert!(
        js_enc.contains("340282366920938463463374607431768211455n"),
        "{js_enc}"
    );
    assert!(!js_enc.contains("-1n"), "{js_enc}");
}

#[test]
fn multi_wrapping_niche_and_transparent_width_decode_accurately() {
    let mut interns = world();
    let i8_ty = TypeId(920);
    let wrap_ty = TypeId(921);
    let wrap_enum = TypeId(922);
    interns.intern_type(int(i8_ty, true, 8));

    let f0 = interns.intern_str("_0");
    let wrap_name = interns.intern_str("Wrap");
    let pat_u8 = TypeId(923);
    let mut pat_desc = descriptor(pat_u8, TypeKind::Pattern(U8), 1);
    pat_desc.js.peeled = U8;
    interns.intern_type(pat_desc);
    let mut wrap_desc = descriptor(
        wrap_ty,
        TypeKind::Adt {
            def: def(921),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: wrap_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Transparent,
                    pat_u8,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        1,
    );
    wrap_desc.js.peeled = U8;
    interns.intern_type(wrap_desc);

    let p_name = interns.intern_str("P");
    let n0_name = interns.intern_str("N0");
    let n1_name = interns.intern_str("N1");
    let n2_name = interns.intern_str("N2");
    let niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(0),
        niche_field: vec![
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
        ],
        niche_start: 254,
        valid_range: (1, 253),
    };
    let variants = vec![
        variant(p_name, vec![field(FieldKey::Name(f0), wrap_ty)], 0, None),
        variant(n0_name, Vec::new(), 1, None),
        variant(n1_name, Vec::new(), 2, None),
        variant(n2_name, Vec::new(), 3, None),
    ];
    let mut enum_desc = descriptor(
        wrap_enum,
        TypeKind::Adt {
            def: def(922),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(variants.clone()),
                tag_layout: mires_object::jir::types::EnumTagLayout::Niche(niche.clone()),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    enum_desc.js.is_indirect = true;
    enum_desc.js.needs_clone = true;
    enum_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(enum_desc);

    // niche_width must walk unpeeled transparent wrapper [0, 0] and return Some(8)
    assert_eq!(
        super::value::niche_width(&interns.types, &variants, &niche),
        Some(8)
    );
    // bits = 0 wraps: (0 - 254) & 0xFF == 2 -> variant 3 (N2)
    assert_eq!(
        super::value::niche_variant(&interns.types, &variants, &niche, 0),
        3
    );

    // i8 -> wrap_enum checks -2, -1, 0
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(920), signature(vec![i8_ty], wrap_enum));
    let p = b.param(i8_ty, NO_ORIGIN);
    let c = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p,
            from: i8_ty,
            to: wrap_enum,
        },
        wrap_enum,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(c)));
    let f = b.finish();
    let js = lower(
        &interns,
        "dec_wrap_i8",
        &[],
        &body_of(fn_body_kind(), f.sig.clone()),
        &f,
        &plan_of(&f, &[(p.0, "x")]),
        straight(&f),
    );
    assert!(js.contains("$n === -2"), "{js}");
    assert!(js.contains("$n === -1"), "{js}");
    assert!(js.contains("$n === 0"), "{js}");
}

#[test]
fn niche_width_selects_unique_inhabited_enum_variant_and_never_returns_zero() {
    let mut interns = world();
    let infallible_ty = TypeId(930);
    let ordering_ty = TypeId(931);
    let single_live_ord = TypeId(932);
    let single_live_char = TypeId(933);
    let opt_ord_ty = TypeId(934);
    let single_live_opt = TypeId(935);

    interns.intern_type(descriptor(
        infallible_ty,
        TypeKind::Adt {
            def: def(930),
            args: Vec::new(),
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
        0,
    ));

    let less = interns.intern_str("Less");
    let equal = interns.intern_str("Equal");
    let greater = interns.intern_str("Greater");
    let mut ord_desc = descriptor(
        ordering_ty,
        TypeKind::Adt {
            def: def(931),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(less, Vec::new(), -1, Some(255)),
                    variant(equal, Vec::new(), 0, Some(0)),
                    variant(greater, Vec::new(), 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    ord_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: true,
        });
    interns.intern_type(ord_desc);

    let dead = interns.intern_str("Dead");
    let live = interns.intern_str("Live");
    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let f1 = interns.intern_str("_1");

    // enum SingleLive { Dead(Infallible), Live(Ordering) }
    interns.intern_type(descriptor(
        single_live_ord,
        TypeKind::Adt {
            def: def(932),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(
                        dead,
                        vec![field(FieldKey::Name(f0), infallible_ty)],
                        0,
                        None,
                    ),
                    variant(live, vec![field(FieldKey::Name(f0), ordering_ty)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    ));

    // enum SingleLiveChar { Dead(u8, Infallible), Live(char) }
    interns.intern_type(descriptor(
        single_live_char,
        TypeKind::Adt {
            def: def(933),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(
                        dead,
                        vec![
                            field(FieldKey::Name(f0), U8),
                            field(FieldKey::Name(f1), infallible_ty),
                        ],
                        0,
                        None,
                    ),
                    variant(live, vec![field(FieldKey::Name(f0), CHAR)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        4,
    ));

    // Option<Ordering>
    interns.intern_type(descriptor(
        opt_ord_ty,
        TypeKind::Adt {
            def: def(934),
            args: vec![ordering_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(none, Vec::new(), 0, None),
                    variant(some, vec![field(FieldKey::Name(f0), ordering_ty)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Niche(
                    mires_object::jir::types::Niche {
                        untagged_variant: mires_object::jir::types::VariantIdx(1),
                        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                        niche_start: 254,
                        valid_range: (255, 1),
                    },
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    ));

    // enum SingleLiveOpt { Dead(Infallible), Live(Option<Ordering>) }
    interns.intern_type(descriptor(
        single_live_opt,
        TypeKind::Adt {
            def: def(935),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(
                        dead,
                        vec![field(FieldKey::Name(f0), infallible_ty)],
                        0,
                        None,
                    ),
                    variant(live, vec![field(FieldKey::Name(f0), opt_ord_ty)], 1, None),
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    ));

    // Option<SingleLive>: niche_field = [0, 0], niche_start = 254 -> width = 8, bits = 255 -> Some (1)
    let opt_sl_variants = vec![
        variant(none, Vec::new(), 0, None),
        variant(
            some,
            vec![field(FieldKey::Name(f0), single_live_ord)],
            1,
            None,
        ),
    ];
    let opt_sl_niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(1),
        niche_field: vec![
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
        ],
        niche_start: 254,
        valid_range: (255, 1),
    };
    assert_eq!(
        super::value::niche_width(&interns.types, &opt_sl_variants, &opt_sl_niche),
        Some(8)
    );
    assert_eq!(
        super::value::niche_variant(&interns.types, &opt_sl_variants, &opt_sl_niche, 254),
        0
    );
    assert_eq!(
        super::value::niche_variant(&interns.types, &opt_sl_variants, &opt_sl_niche, 255),
        1
    );

    // Option<SingleLiveChar>: niche_field = [0, 0] must step to char (32), NOT Dead's u8 (8)!
    let opt_slc_variants = vec![
        variant(none, Vec::new(), 0, None),
        variant(
            some,
            vec![field(FieldKey::Name(f0), single_live_char)],
            1,
            None,
        ),
    ];
    let opt_slc_niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(1),
        niche_field: vec![
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
        ],
        niche_start: u32::MAX as u128,
        valid_range: (0, 0x10_FFFF),
    };
    assert_eq!(
        super::value::niche_width(&interns.types, &opt_slc_variants, &opt_slc_niche),
        Some(32)
    );
    assert_eq!(
        super::value::niche_variant(&interns.types, &opt_slc_variants, &opt_slc_niche, 0xFF),
        1
    );

    // Option<SingleLiveOpt>: niche_field = [0, 0] recurses through inner Option<Ordering> -> Some(8)
    let opt_slo_variants = vec![
        variant(none, Vec::new(), 0, None),
        variant(
            some,
            vec![field(FieldKey::Name(f0), single_live_opt)],
            1,
            None,
        ),
    ];
    let opt_slo_niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(1),
        niche_field: vec![
            mires_object::jir::types::FieldIdx(0),
            mires_object::jir::types::FieldIdx(0),
        ],
        niche_start: 253,
        valid_range: (254, 1),
    };
    assert_eq!(
        super::value::niche_width(&interns.types, &opt_slo_variants, &opt_slo_niche),
        Some(8)
    );
    assert_eq!(
        super::value::niche_variant(&interns.types, &opt_slo_variants, &opt_slo_niche, 254),
        1
    );

    // A 0-byte leaf must return None rather than Some(0)
    let zero_variants = vec![
        variant(none, Vec::new(), 0, None),
        variant(
            some,
            vec![field(FieldKey::Name(f0), infallible_ty)],
            1,
            None,
        ),
    ];
    let zero_niche = mires_object::jir::types::Niche {
        untagged_variant: mires_object::jir::types::VariantIdx(1),
        niche_field: vec![mires_object::jir::types::FieldIdx(0)],
        niche_start: 0,
        valid_range: (1, 1),
    };
    assert_eq!(
        super::value::niche_width(&interns.types, &zero_variants, &zero_niche),
        None
    );
}

#[test]
fn transmute_ref_aggregate_to_usize_boxes_before_addr() {
    let interns = world();
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![REF_POINT], USIZE));
    let r = b.param(REF_POINT, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: r,
            from: REF_POINT,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "r")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(r) {\n  return __rt.addr(__rt.box(r), 8, 0) >>> 0;\n}\n"
    );
}

#[test]
fn transmute_between_ref_and_raw_aggregate_converts_slot_form() {
    let interns = world();
    let e = FuncBuilder::ENTRY;

    let mut b1 = FuncBuilder::new(item(1), signature(vec![REF_POINT], RAW_POINT));
    let r = b1.param(REF_POINT, NO_ORIGIN);
    let raw = b1.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: r,
            from: REF_POINT,
            to: RAW_POINT,
        },
        RAW_POINT,
        NO_ORIGIN,
    );
    b1.terminate(e, RTerm::Return(Some(raw)));
    let f1 = b1.finish();
    let p1 = plan_of(&f1, &[(0, "r")]);
    let body1 = body_of(fn_body_kind(), f1.sig.clone());
    let js1 = lower(&interns, "to_raw", &[], &body1, &f1, &p1, straight(&f1));
    assert_eq!(js1, "function to_raw(r) {\n  return __rt.box(r);\n}\n");

    let mut b2 = FuncBuilder::new(item(2), signature(vec![RAW_POINT], REF_POINT));
    let p = b2.param(RAW_POINT, NO_ORIGIN);
    let rf = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p,
            from: RAW_POINT,
            to: REF_POINT,
        },
        REF_POINT,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(rf)));
    let f2 = b2.finish();
    let p2 = plan_of(&f2, &[(0, "p")]);
    let body2 = body_of(fn_body_kind(), f2.sig.clone());
    let js2 = lower(&interns, "to_ref", &[], &body2, &f2, &p2, straight(&f2));
    assert_eq!(js2, "function to_ref(p) {\n  return p.$b[p.$o];\n}\n");
}

#[test]
fn transmute_and_expose_fn_ptr_to_usize_calls_addr() {
    const FN_PTR: TypeId = TypeId(410);
    let mut interns = world();
    let fn_desc = descriptor(
        FN_PTR,
        TypeKind::FnPtr {
            sig: mires_object::jir::interns::SigId(0),
        },
        4,
    );
    interns.intern_type(fn_desc);

    let e = FuncBuilder::ENTRY;
    for (idx, kind) in [CastKind::Transmute, CastKind::PointerExposeProvenance]
        .into_iter()
        .enumerate()
    {
        let mut b = FuncBuilder::new(item(idx as u64 + 1), signature(vec![FN_PTR], USIZE));
        let f = b.param(FN_PTR, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind,
                v: f,
                from: FN_PTR,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();
        let plan = plan_of(&func, &[(0, "f")]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "addr", &[], &body, &func, &plan, straight(&func));
        let expected = match kind {
            CastKind::Transmute => "function addr(f) {\n  return __rt.addr(f, 1, 0) >>> 0;\n}\n",
            _ => "function addr(f) {\n  return __rt.addr(f, 1) >>> 0;\n}\n",
        };
        assert_eq!(js, expected);
    }
}

#[test]
fn transmute_signed_isize_to_thin_pointer_masks_unsigned() {
    let interns = world();
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![ISIZE], RAW_I32));
    let x = b.param(ISIZE, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: x,
            from: ISIZE,
            to: RAW_I32,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "x")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(x) {\n  return __rt.resolve_addr(x >>> 0, 4);\n}\n"
    );
}

#[test]
fn transmute_single_element_array_of_pattern_pointer_to_usize() {
    const PAT_RAW: TypeId = TypeId(411);
    const ARR_ONE: TypeId = TypeId(412);
    let mut interns = world();
    let mut pat = descriptor(PAT_RAW, TypeKind::Pattern(RAW_I32), 4);
    pat.js.peeled = RAW_I32;
    pat.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(pat);
    let mut arr = descriptor(
        ARR_ONE,
        TypeKind::Array {
            element: PAT_RAW,
            length: 1,
        },
        4,
    );
    arr.js.is_indirect = true;
    interns.intern_type(arr);

    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(vec![ARR_ONE], USIZE));
    let a = b.param(ARR_ONE, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: a,
            from: ARR_ONE,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let func = b.finish();
    let plan = plan_of(&func, &[(0, "a")]);
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
    assert_eq!(
        js,
        "function f(a) {\n  return __rt.addr(a[0], 4, 0) >>> 0;\n}\n"
    );
}

#[test]
fn transmute_to_array_ref_uses_array_ref_and_hoists_non_duplicable_raw_to_ref() {
    const RAW_ARR: TypeId = TypeId(413);
    const RAW_UNIT: TypeId = TypeId(414);
    let mut interns = world();
    interns.intern_type(pointer(RAW_ARR, ARRAY, PointerForm::Slot, true));
    interns.intern_type(pointer(RAW_UNIT, UNIT, PointerForm::Thin, true));

    let e = FuncBuilder::ENTRY;
    // BUG-1: raw array pointer -> &array must use `__rt.array_ref(p, len)` so window slots work.
    let mut b1 = FuncBuilder::new(item(1), signature(vec![RAW_ARR], REF_ARRAY));
    let p = b1.param(RAW_ARR, NO_ORIGIN);
    let arr_ref = b1.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p,
            from: RAW_ARR,
            to: REF_ARRAY,
        },
        REF_ARRAY,
        NO_ORIGIN,
    );
    b1.terminate(e, RTerm::Return(Some(arr_ref)));
    let f1 = b1.finish();
    let p1 = plan_of(&f1, &[(0, "p")]);
    let body1 = body_of(fn_body_kind(), f1.sig.clone());
    let js1 = lower(&interns, "arr_ref", &[], &body1, &f1, &p1, straight(&f1));
    assert_eq!(
        js1,
        "function arr_ref(p) {\n  return __rt.array_ref(p, 4, 4);\n}\n"
    );

    // BUG-2: `raw_to_ref` over a non-duplicable `cast_pointer` call (`__rt.thin`) must hoist
    // into a temporary so `__rt.thin` is evaluated once instead of twice.
    let mut b2 = FuncBuilder::new(item(2), signature(vec![RAW_UNIT], REF_POINT));
    let u = b2.param(RAW_UNIT, NO_ORIGIN);
    let pt_ref = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: u,
            from: RAW_UNIT,
            to: REF_POINT,
        },
        REF_POINT,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(pt_ref)));
    let f2 = b2.finish();
    let p2 = plan_of(&f2, &[(0, "p")]);
    let body2 = body_of(fn_body_kind(), f2.sig.clone());
    let js2 = lower(
        &interns,
        "unbox_erased",
        &[],
        &body2,
        &f2,
        &p2,
        straight(&f2),
    );
    assert_eq!(
        js2.matches("__rt.thin(").count(),
        1,
        "expected single evaluation of __rt.thin: {js2}"
    );
    assert!(js2.contains("$t0 = __rt.thin(p, 8)"), "{js2}");
    assert!(js2.contains("$t0.$b[$t0.$o]"), "{js2}");
}

#[test]
fn slice_view_unwindows_raw_array_pointer_for_slice_and_str() {
    let mut interns = world();
    let arr_i32 = TypeId(91);
    let raw_arr_i32 = TypeId(92);
    let slice_i32 = TypeId(93);
    let raw_slice_i32 = TypeId(94);
    let arr_u8 = TypeId(95);
    let raw_arr_u8 = TypeId(96);
    let str_ty = TypeId(97);
    let raw_str = TypeId(98);

    let mut arr_i32_desc = descriptor(
        arr_i32,
        TypeKind::Array {
            element: I32,
            length: 4,
        },
        16,
    );
    arr_i32_desc.js.is_indirect = true;
    interns.types.insert(arr_i32_desc);
    let mut raw_arr_i32_desc = descriptor(
        raw_arr_i32,
        TypeKind::RawPointer {
            pointee: arr_i32,
            mutable: true,
        },
        4,
    );
    raw_arr_i32_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_arr_i32_desc);
    interns
        .types
        .insert(descriptor(slice_i32, TypeKind::Slice(I32), 0));
    let mut raw_slice_i32_desc = descriptor(
        raw_slice_i32,
        TypeKind::RawPointer {
            pointee: slice_i32,
            mutable: true,
        },
        8,
    );
    raw_slice_i32_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(raw_slice_i32_desc);

    let mut arr_u8_desc = descriptor(
        arr_u8,
        TypeKind::Array {
            element: U8,
            length: 4,
        },
        4,
    );
    arr_u8_desc.js.is_indirect = true;
    interns.types.insert(arr_u8_desc);
    let mut raw_arr_u8_desc = descriptor(
        raw_arr_u8,
        TypeKind::RawPointer {
            pointee: arr_u8,
            mutable: false,
        },
        4,
    );
    raw_arr_u8_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_arr_u8_desc);
    interns.types.insert(descriptor(str_ty, TypeKind::Str, 0));
    let mut raw_str_desc = descriptor(
        raw_str,
        TypeKind::RawPointer {
            pointee: str_ty,
            mutable: false,
        },
        8,
    );
    raw_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(raw_str_desc);

    // 1. `*mut [i32; 4]` -> `*mut [i32]` via `SliceView` must unwindow before `slice_from_parts`.
    let mut b = FuncBuilder::new(item(1), signature(vec![raw_arr_i32], raw_slice_i32));
    let p = b.param(raw_arr_i32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let len = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let s = b.op(
        e,
        OpKind::SliceView { ptr: p, len },
        raw_slice_i32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(s)));
    let func = b.finish();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower_with(
        &interns,
        "f_slice",
        &body,
        &func,
        &plan,
        straight(&func),
        LowerWithOpts::default(),
    );
    assert!(
        js.contains("__rt.slice_from_parts(__rt.unwindow("),
        "expected raw array pointer to unwindow before slice_from_parts:\n{js}"
    );

    // 2. `*const [u8; 4]` -> `*const str` via `SliceView` must unwindow once and build a live
    // `FatSlice` (MIRES-011: raw `str` pointers stay `FatSlice`).
    let mut b2 = FuncBuilder::new(item(2), signature(vec![raw_arr_u8], raw_str));
    let p2 = b2.param(raw_arr_u8, NO_ORIGIN);
    let e2 = FuncBuilder::ENTRY;
    let len2 = b2.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let s2 = b2.op(
        e2,
        OpKind::SliceView { ptr: p2, len: len2 },
        raw_str,
        NO_ORIGIN,
    );
    b2.terminate(e2, RTerm::Return(Some(s2)));
    let func2 = b2.finish();
    let plan2 =
        super::super::fuse::plan_raw(&func2, None, &interns.types, &interns, &Opts::default());
    let body2 = body_of(fn_body_kind(), func2.sig.clone());
    let js2 = lower_with(
        &interns,
        "f_str",
        &body2,
        &func2,
        &plan2,
        straight(&func2),
        LowerWithOpts::default(),
    );
    assert_eq!(
        js2.matches("__rt.unwindow(").count(),
        1,
        "expected exactly one __rt.unwindow call for *const str SliceView:\n{js2}"
    );
    assert!(
        js2.contains("__rt.slice_from_parts(__rt.unwindow("),
        "expected FatSlice slice_from_parts reconstruction for *const str:\n{js2}"
    );

    // 3. `*mut u8` -> `*mut [i32]` via `SliceView` (e.g. `Rc::allocate_for_slice`) must use
    // `__rt.thin` rather than `__rt.unscale_scalar` so fresh heap blocks are not prematurely
    // retyped before `__rt.retype_rc`.
    let raw_u8 = TypeId(99);
    let mut raw_u8_desc = descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: true,
        },
        4,
    );
    raw_u8_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_u8_desc);
    let mut b3 = FuncBuilder::new(item(3), signature(vec![raw_u8], raw_slice_i32));
    let p3 = b3.param(raw_u8, NO_ORIGIN);
    let e3 = FuncBuilder::ENTRY;
    let len3 = b3.op(
        e3,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    let s3 = b3.op(
        e3,
        OpKind::SliceView { ptr: p3, len: len3 },
        raw_slice_i32,
        NO_ORIGIN,
    );
    b3.terminate(e3, RTerm::Return(Some(s3)));
    let func3 = b3.finish();
    let plan3 =
        super::super::fuse::plan_raw(&func3, None, &interns.types, &interns, &Opts::default());
    let body3 = body_of(fn_body_kind(), func3.sig.clone());
    let js3 = lower_with(
        &interns,
        "f_rc_slice",
        &body3,
        &func3,
        &plan3,
        straight(&func3),
        LowerWithOpts::default(),
    );
    assert!(
        js3.contains("__rt.slice_from_parts(__rt.thin(") && !js3.contains("unscale"),
        "expected *mut u8 -> *mut [i32] SliceView to use __rt.thin without premature unscale:\n{js3}"
    );
}

#[test]
fn dyn_const_lowers_promoted_fndef_direct_static_and_address() {
    use crate::jir::semantic::GlobalReference;

    let mut interns = world();
    let dyn_ty = TypeId(110);
    let ref_dyn = TypeId(111);
    let fn_def_ty = TypeId(112);
    let pair_ty = TypeId(113);

    interns.intern_type(descriptor(
        dyn_ty,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def(
                200,
            ))),
            auto: Vec::new(),
        },
        0,
    ));
    let mut ref_dyn_desc = descriptor(
        ref_dyn,
        TypeKind::Reference {
            pointee: dyn_ty,
            mutable: false,
        },
        8,
    );
    ref_dyn_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
    interns.intern_type(ref_dyn_desc);

    let fn_sig = interns.intern_sig(mires_object::jir::types::SigDescriptor {
        inputs: vec![U32],
        output: U32,
        abi: mires_object::jir::types::SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let mut fn_desc = descriptor(
        fn_def_ty,
        TypeKind::FnDef {
            def: def(201),
            sig: fn_sig,
            instance: None,
        },
        0,
    );
    fn_desc.js.is_indirect = true;
    interns.intern_type(fn_desc);

    let f0 = interns.intern_str("x");
    let struct_name = interns.intern_str("S");
    let mut pair_desc = descriptor(
        pair_ty,
        TypeKind::Adt {
            def: def(202),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: struct_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Name(f0),
                    U32,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    pair_desc.js.is_indirect = true;
    interns.intern_type(pair_desc);

    let vt_fn = interns.intern_str("vt_fn");
    let vt_u32 = interns.intern_str("vt_u32");
    let vt_pair = interns.intern_str("vt_pair");
    let stat_u32 = interns.intern_str("S_U32");
    let stat_pair = interns.intern_str("S_PAIR");

    let check = |tree: ConstTree, expected: &str| {
        let mut b = FuncBuilder::new(item(1), signature(vec![], ref_dyn));
        let e = FuncBuilder::ENTRY;
        let v = b.op(e, OpKind::Const(tree), ref_dyn, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(v)));
        let func = b.finish();
        let plan = plan_of(&func, &[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(js, format!("function f() {{\n  return {expected};\n}}\n"));
    };

    check(
        ConstTree::Dyn {
            data: Box::new(ConstTree::Reference(Box::new(ConstTree::Unit))),
            concrete: fn_def_ty,
            vtable: vt_fn,
        },
        "{ $p: undefined, $m: vt_fn }",
    );
    check(
        ConstTree::Dyn {
            data: Box::new(ConstTree::Reference(Box::new(ConstTree::Scalar {
                bits: 4,
                width: mires_object::jir::types::IntWidth::W32,
            }))),
            concrete: U32,
            vtable: vt_u32,
        },
        "{ $p: { $b: [4], $o: 0 }, $m: vt_u32 }",
    );
    check(
        ConstTree::Dyn {
            data: Box::new(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: def(203),
                    link_name: stat_u32,
                }),
                offset: 0,
            }),
            concrete: U32,
            vtable: vt_u32,
        },
        "{ $p: { $b: S_U32, $o: 0 }, $m: vt_u32 }",
    );
    check(
        ConstTree::Dyn {
            data: Box::new(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: def(204),
                    link_name: stat_pair,
                }),
                offset: 0,
            }),
            concrete: pair_ty,
            vtable: vt_pair,
        },
        "{ $p: S_PAIR, $m: vt_pair }",
    );
    check(
        ConstTree::Dyn {
            data: Box::new(ConstTree::Address(1)),
            concrete: fn_def_ty,
            vtable: vt_fn,
        },
        "{ $p: 1, $m: vt_fn }",
    );
}

#[test]
fn const_slice_address_lowers_zst_dangling_and_bare_slices() {
    const SLICE_Z: TypeId = TypeId(430);
    const RAW_SLICE_Z: TypeId = TypeId(431);
    const SLICE_U32: TypeId = TypeId(432);
    const RAW_SLICE_U32: TypeId = TypeId(433);
    const WRAP_U32_SLICE: TypeId = TypeId(434);
    const RAW_WRAP_U32_SLICE: TypeId = TypeId(435);

    let mut interns = world();
    interns.intern_type(descriptor(SLICE_Z, TypeKind::Slice(UNIT), 0));
    interns.intern_type(pointer(RAW_SLICE_Z, SLICE_Z, PointerForm::FatSlice, true));
    interns.intern_type(descriptor(SLICE_U32, TypeKind::Slice(U32), 0));
    interns.intern_type(pointer(
        RAW_SLICE_U32,
        SLICE_U32,
        PointerForm::FatSlice,
        true,
    ));
    let wrap_name = interns.intern_str("U32Slice");
    let mut wrap = descriptor(
        WRAP_U32_SLICE,
        TypeKind::Adt {
            def: def(210),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: wrap_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Index(0),
                    SLICE_U32,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        0,
    );
    wrap.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    wrap.js.peeled = SLICE_U32;
    wrap.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: SLICE_U32,
    });
    interns.intern_type(wrap);
    interns.intern_type(pointer(
        RAW_WRAP_U32_SLICE,
        WRAP_U32_SLICE,
        PointerForm::FatSlice,
        true,
    ));

    let check = |ty: TypeId, address: u64, length: u64, expected: &str| {
        let mut b = FuncBuilder::new(item(1), signature(Vec::new(), ty));
        let e = FuncBuilder::ENTRY;
        let v = b.op(
            e,
            OpKind::Const(ConstTree::SliceAddress { address, length }),
            ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(v)));
        let func = b.finish();
        let plan = plan_of(&func, &[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(js, format!("function f() {{\n  return {expected};\n}}\n"));
    };

    check(RAW_SLICE_Z, 1, 3, "{ $b: 1, $o: 0, $l: 3 }");
    check(RAW_SLICE_Z, 0x1000, 100, "{ $b: 4096, $o: 0, $l: 100 }");
    check(RAW_SLICE_U32, 4, 0, "__rt.slice_from_parts(4, 0)");
    check(RAW_SLICE_U32, 0x1000, 5, "{ $b: 4096, $o: 0, $l: 5 }");
    check(RAW_SLICE_U32, 0, 0, "{ $b: 0, $o: 0, $l: 0 }");
    check(RAW_WRAP_U32_SLICE, 4, 0, "__rt.slice_from_parts(4, 0)");
}

#[test]
fn const_static_field_lowers_direct_indirect_raw_nested_and_dyn_projections() {
    use mires_object::jir::semantic::StaticStep;

    const PAIR_TY: TypeId = TypeId(440);
    const REF_U32: TypeId = TypeId(441);
    const RAW_U32: TypeId = TypeId(442);
    const REF_PAIR: TypeId = TypeId(443);
    const RAW_PAIR: TypeId = TypeId(444);
    const DYN_TY: TypeId = TypeId(445);
    const REF_DYN: TypeId = TypeId(446);

    let mut interns = world();
    let mut pair = descriptor(
        PAIR_TY,
        TypeKind::Adt {
            def: def(220),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair.js.is_indirect = true;
    interns.intern_type(pair);
    interns.intern_type(pointer(REF_U32, U32, PointerForm::Slot, false));
    interns.intern_type(pointer(RAW_U32, U32, PointerForm::Slot, true));
    interns.intern_type(pointer(REF_PAIR, PAIR_TY, PointerForm::Thin, false));
    interns.intern_type(pointer(RAW_PAIR, PAIR_TY, PointerForm::Slot, true));
    let mut dyn_desc = descriptor(
        DYN_TY,
        TypeKind::Dynamic {
            principal: None,
            auto: Vec::new(),
        },
        0,
    );
    dyn_desc.layout = LayoutFacts::unknown(false);
    dyn_desc.js.is_indirect = true;
    interns.intern_type(dyn_desc);
    interns.intern_type(pointer(REF_DYN, DYN_TY, PointerForm::FatDyn, false));

    let stat_p = interns.intern_str("P");
    let stat_outer = interns.intern_str("OUTER");
    let f_first = interns.intern_str("first_word");
    let f_inner = interns.intern_str("inner");
    let f_arr = interns.intern_str("arr");
    let f_non_ident = interns.intern_str("a-b");
    let vt_u32 = interns.intern_str("vt_u32");
    let vt_pair = interns.intern_str("vt_pair");

    let target_p = StaticRef {
        definition: def(221),
        link_name: stat_p,
    };
    let target_outer = StaticRef {
        definition: def(222),
        link_name: stat_outer,
    };

    let check = |ty: TypeId, tree: ConstTree, expected: &str| {
        let mut b = FuncBuilder::new(item(1), signature(Vec::new(), ty));
        let e = FuncBuilder::ENTRY;
        let v = b.op(e, OpKind::Const(tree), ty, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(v)));
        let func = b.finish();
        let plan = plan_of(&func, &[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js = lower(&interns, "f", &[], &body, &func, &plan, straight(&func));
        assert_eq!(js, format!("function f() {{\n  return {expected};\n}}\n"));
    };

    // Direct primitive field: `&P.first_word` and `*const u32` -> `{ $b: P, $o: "first_word" }`
    check(
        REF_U32,
        ConstTree::StaticField {
            target: target_p,
            path: StaticPath::single(StaticStep::Field(f_first)),
        },
        "{ $b: P, $o: \"first_word\" }",
    );
    check(
        RAW_U32,
        ConstTree::StaticField {
            target: target_p,
            path: StaticPath::single(StaticStep::Field(f_first)),
        },
        "{ $b: P, $o: \"first_word\" }",
    );

    // Nested direct field: `&OUTER.arr[1].first_word`
    check(
        REF_U32,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::new(
                StaticStep::Field(f_arr),
                vec![StaticStep::Index(1), StaticStep::Field(f_first)],
            ),
        },
        "{ $b: OUTER.arr[1], $o: \"first_word\" }",
    );

    // Indirect aggregate field: `&OUTER.inner` -> `OUTER.inner`, `*const Pair` -> `{ $b: OUTER, $o: "inner", $f: 1 }`
    check(
        REF_PAIR,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::single(StaticStep::Field(f_inner)),
        },
        "OUTER.inner",
    );
    check(
        RAW_PAIR,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::single(StaticStep::Field(f_inner)),
        },
        "{ $b: OUTER, $o: \"inner\", $f: 1 }",
    );

    // Nested indirect array element: `&OUTER.arr[1]` vs `*const Pair`
    check(
        REF_PAIR,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::new(StaticStep::Field(f_arr), vec![StaticStep::Index(1)]),
        },
        "OUTER.arr[1]",
    );
    check(
        RAW_PAIR,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::new(StaticStep::Field(f_arr), vec![StaticStep::Index(1)]),
        },
        "{ $b: OUTER.arr, $o: 1 }",
    );

    // Non-identifier field name uses safe bracket indexing via jsast::member
    check(
        REF_PAIR,
        ConstTree::StaticField {
            target: target_outer,
            path: StaticPath::single(StaticStep::Field(f_non_ident)),
        },
        "OUTER[\"a-b\"]",
    );

    // `&dyn Trait` pointing at both direct and indirect static sub-fields
    check(
        REF_DYN,
        ConstTree::Dyn {
            data: Box::new(ConstTree::StaticField {
                target: target_p,
                path: StaticPath::single(StaticStep::Field(f_first)),
            }),
            concrete: U32,
            vtable: vt_u32,
        },
        "{ $p: { $b: P, $o: \"first_word\" }, $m: vt_u32 }",
    );
    check(
        REF_DYN,
        ConstTree::Dyn {
            data: Box::new(ConstTree::StaticField {
                target: target_outer,
                path: StaticPath::single(StaticStep::Field(f_inner)),
            }),
            concrete: PAIR_TY,
            vtable: vt_pair,
        },
        "{ $p: OUTER.inner, $m: vt_pair }",
    );

    // Wide slice pointers into root static array and nested static array field
    check(
        REF_PAIR,
        ConstTree::StaticSlice {
            target: target_p,
            path: Vec::new(),
            start: 1,
            length: 2,
        },
        "{ $b: P, $o: 1, $l: 2 }",
    );
    check(
        REF_PAIR,
        ConstTree::StaticSlice {
            target: target_outer,
            path: vec![StaticStep::Field(f_arr)],
            start: 0,
            length: 4,
        },
        "{ $b: OUTER.arr, $o: 0, $l: 4 }",
    );

    // Empty StaticField paths are statically unrepresentable via `StaticPath = NonEmpty<StaticStep>`.
    assert!(StaticPath::from_vec(Vec::new()).is_none());
}

#[test]
fn slot_array_deref_projections_unwindow_once_and_keep_array_ref_direct() {
    const RAW_ARR: TypeId = TypeId(415);
    const ARRAY_2: TypeId = TypeId(416);
    const REF_ARRAY_2: TypeId = TypeId(417);
    let mut interns = world();
    interns.intern_type(pointer(RAW_ARR, ARRAY, PointerForm::Slot, true));
    let mut arr2 = descriptor(
        ARRAY_2,
        TypeKind::Array {
            element: I32,
            length: 2,
        },
        8,
    );
    arr2.js.is_indirect = true;
    arr2.js.needs_clone = true;
    interns.intern_type(arr2);
    interns.intern_type(pointer(REF_ARRAY_2, ARRAY_2, PointerForm::Thin, false));

    let e = FuncBuilder::ENTRY;

    // 1. Dynamic Index write `(*p)[i] = v` through a raw array slot pointer.
    let mut b1 = FuncBuilder::new(item(1), signature(vec![RAW_ARR, USIZE, I32], UNIT));
    let p = b1.param(RAW_ARR, NO_ORIGIN);
    let i = b1.param(USIZE, NO_ORIGIN);
    let v = b1.param(I32, NO_ORIGIN);
    let elem = b1.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(p),
            path: vec![Proj::Deref, Proj::Index(i)],
            mutable: true,
        },
        REF_I32,
        NO_ORIGIN,
    );
    b1.effect(e, OpKind::StoreThrough { ptr: elem, v }, NO_ORIGIN);
    b1.terminate(e, RTerm::Return(None));
    let f1 = b1.finish();
    let p1 = plan_of(&f1, &[(0, "p"), (1, "i"), (2, "v")]);
    let js1 = lower(
        &interns,
        "write_idx",
        &[],
        &body_of(fn_body_kind(), f1.sig.clone()),
        &f1,
        &p1,
        straight(&f1),
    );
    assert_eq!(js1.matches("__rt.unwindow(").count(), 1, "{js1}");
    assert!(
        js1.contains("($t0 = __rt.unwindow(p), $t0.$b)[$t0.$o + i] = v;"),
        "{js1}"
    );

    // 2. ConstantIndex with from_end: true (`(*p)[-1 of 4]`) uses array length 4, not buf.length.
    let mut b2 = FuncBuilder::new(item(2), signature(vec![RAW_ARR], I32));
    let p = b2.param(RAW_ARR, NO_ORIGIN);
    let last_ref = b2.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(p),
            path: vec![
                Proj::Deref,
                Proj::ConstantIndex {
                    offset: 1,
                    min_length: 1,
                    from_end: true,
                },
            ],
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let last_val = b2.op(e, OpKind::Deref(last_ref), I32, NO_ORIGIN);
    b2.terminate(e, RTerm::Return(Some(last_val)));
    let f2 = b2.finish();
    let p2 = plan_of(&f2, &[(0, "p")]);
    let js2 = lower(
        &interns,
        "read_last",
        &[],
        &body_of(fn_body_kind(), f2.sig.clone()),
        &f2,
        &p2,
        straight(&f2),
    );
    assert_eq!(js2.matches("__rt.unwindow(").count(), 1, "{js2}");
    assert!(
        js2.contains("($t0 = __rt.unwindow(p), $t0.$b)[$t0.$o + 3]"),
        "{js2}"
    );

    // 3. Raw borrow `&raw mut (*p)[i]` preserves backing buffer + shifted offset.
    let mut b3 = FuncBuilder::new(item(3), signature(vec![RAW_ARR, USIZE], RAW_I32));
    let p = b3.param(RAW_ARR, NO_ORIGIN);
    let i = b3.param(USIZE, NO_ORIGIN);
    let raw_elem = b3.op(
        e,
        OpKind::RawView {
            root: Root::Value(p),
            path: vec![Proj::Deref, Proj::Index(i)],
            mutable: true,
        },
        RAW_I32,
        NO_ORIGIN,
    );
    b3.terminate(e, RTerm::Return(Some(raw_elem)));
    let f3 = b3.finish();
    let p3 = plan_of(&f3, &[(0, "p"), (1, "i")]);
    let js3 = lower(
        &interns,
        "raw_elem",
        &[],
        &body_of(fn_body_kind(), f3.sig.clone()),
        &f3,
        &p3,
        straight(&f3),
    );
    assert_eq!(js3.matches("__rt.unwindow(").count(), 1, "{js3}");
    assert!(
        js3.contains("{ $b: ($t0 = __rt.unwindow(p), $t0.$b), $o: $t0.$o + i }"),
        "{js3}"
    );

    // 4. Subslice borrow `&mut (*p)[1..3]` (from_end: false and from_end: true) builds an aliasing
    // window via `__rt.array_ref` rather than copying with `.slice(...)`.
    for (idx, (to, from_end)) in [(3u64, false), (1u64, true)].into_iter().enumerate() {
        let mut b4 = FuncBuilder::new(item(4 + idx as u64), signature(vec![RAW_ARR], REF_ARRAY_2));
        let p = b4.param(RAW_ARR, NO_ORIGIN);
        let sub_ref = b4.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to,
                        from_end,
                    },
                ],
                mutable: true,
            },
            REF_ARRAY_2,
            NO_ORIGIN,
        );
        b4.terminate(e, RTerm::Return(Some(sub_ref)));
        let f4 = b4.finish();
        let p4 = plan_of(&f4, &[(0, "p")]);
        let js4 = lower(
            &interns,
            "sub_ref",
            &[],
            &body_of(fn_body_kind(), f4.sig.clone()),
            &f4,
            &p4,
            straight(&f4),
        );
        assert_eq!(js4.matches("__rt.unwindow(").count(), 1, "{js4}");
        assert!(
            js4.contains(
                "__rt.array_ref(($t0 = __rt.unwindow(p), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2, 4)"
            ),
            "{js4}"
        );
    }

    // 5. Hot-path check: a plain `&[i32; 4]` (non-slot array ref) still indexes directly without
    // `__rt.unwindow`.
    let mut b5 = FuncBuilder::new(item(6), signature(vec![REF_ARRAY, USIZE], I32));
    let a = b5.param(REF_ARRAY, NO_ORIGIN);
    let i = b5.param(USIZE, NO_ORIGIN);
    let elem = b5.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(a),
            path: vec![Proj::Deref, Proj::Index(i)],
            mutable: false,
        },
        REF_I32,
        NO_ORIGIN,
    );
    let val = b5.op(e, OpKind::Deref(elem), I32, NO_ORIGIN);
    b5.terminate(e, RTerm::Return(Some(val)));
    let f5 = b5.finish();
    let p5 = plan_of(&f5, &[(0, "a"), (1, "i")]);
    let js5 = lower(
        &interns,
        "read_ref_idx",
        &[],
        &body_of(fn_body_kind(), f5.sig.clone()),
        &f5,
        &p5,
        straight(&f5),
    );
    assert!(!js5.contains("unwindow"), "{js5}");
    assert!(js5.contains("return a[i];"), "{js5}");

    // 6. Borrow of `*p` where `p: *mut MaybeUninit<[i32; 4]>` (transparent union: `is_indirect`
    // is false, so `&mut MaybeUninit<[i32; 4]>` is a slot!) must return `p` directly without
    // `__rt.array_ref`, whereas borrowing the peeled `[i32; 4]` field calls `__rt.array_ref(p, 4)`.
    const MU_ARR: TypeId = TypeId(418);
    const RAW_MU_ARR: TypeId = TypeId(419);
    const REF_MU_ARR: TypeId = TypeId(420);
    let mu_name = interns.intern_str("MaybeUninit");
    let mut mu_arr = descriptor(
        MU_ARR,
        TypeKind::Adt {
            def: def(418),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: mu_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Transparent,
                    ARRAY,
                )]),
                opaque: false,
            },
        },
        16,
    );
    mu_arr.js.is_indirect = false;
    mu_arr.js.crosses_transparent_union = true;
    mu_arr.js.peeled = ARRAY;
    interns.intern_type(mu_arr);
    interns.intern_type(pointer(RAW_MU_ARR, MU_ARR, PointerForm::Slot, true));
    interns.intern_type(pointer(REF_MU_ARR, MU_ARR, PointerForm::Slot, false));

    let mut b6 = FuncBuilder::new(item(7), signature(vec![RAW_MU_ARR], REF_MU_ARR));
    let mp = b6.param(RAW_MU_ARR, NO_ORIGIN);
    let mu_ref = b6.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(mp),
            path: vec![Proj::Deref],
            mutable: true,
        },
        REF_MU_ARR,
        NO_ORIGIN,
    );
    b6.terminate(e, RTerm::Return(Some(mu_ref)));
    let f6 = b6.finish();
    let p6 = plan_of(&f6, &[(0, "p")]);
    let js6 = lower(
        &interns,
        "borrow_mu_arr",
        &[],
        &body_of(fn_body_kind(), f6.sig.clone()),
        &f6,
        &p6,
        straight(&f6),
    );
    assert_eq!(js6, "function borrow_mu_arr(p) {\n  return p;\n}\n");

    let mut b7 = FuncBuilder::new(item(8), signature(vec![RAW_MU_ARR], REF_ARRAY));
    let mp = b7.param(RAW_MU_ARR, NO_ORIGIN);
    let inner_ref = b7.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(mp),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: ARRAY,
                },
            ],
            mutable: true,
        },
        REF_ARRAY,
        NO_ORIGIN,
    );
    b7.terminate(e, RTerm::Return(Some(inner_ref)));
    let f7 = b7.finish();
    let p7 = plan_of(&f7, &[(0, "p")]);
    let js7 = lower(
        &interns,
        "borrow_mu_inner",
        &[],
        &body_of(fn_body_kind(), f7.sig.clone()),
        &f7,
        &p7,
        straight(&f7),
    );
    assert_eq!(
        js7,
        "function borrow_mu_inner(p) {\n  return __rt.array_ref(p, 4, 4);\n}\n"
    );

    // 7. Reborrowing a non-duplicable slot (`&mut *(*win)[i]` or `addr_of!((*(*win)[i]).0)` on
    // a transparent wrapper, or `&*(p as *const u8)` scaled byte pointer) must keep the slot
    // intact (`JsPlace::Slot`) without stripping `.sc`/`.w`/`.es`, dereferencing null/dangling
    // addresses, or allocating an unused `$t` temporary.
    const BYTE_WRAP: TypeId = TypeId(421);
    const RAW_BYTE_WRAP: TypeId = TypeId(422);
    const ARR_PTR_BW: TypeId = TypeId(423);
    const RAW_ARR_PTR_BW: TypeId = TypeId(424);
    const RAW_U8: TypeId = TypeId(425);
    const REF_U8: TypeId = TypeId(426);
    let bw_name = interns.intern_str("Byte");
    let mut bw = descriptor(
        BYTE_WRAP,
        TypeKind::Adt {
            def: def(421),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: bw_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Transparent,
                    U8,
                )]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        1,
    );
    bw.js.is_indirect = false;
    bw.js.peeled = U8;
    interns.intern_type(bw);
    interns.intern_type(pointer(RAW_BYTE_WRAP, BYTE_WRAP, PointerForm::Slot, true));
    let mut arr_ptr_bw = descriptor(
        ARR_PTR_BW,
        TypeKind::Array {
            element: RAW_BYTE_WRAP,
            length: 4,
        },
        16,
    );
    arr_ptr_bw.js.is_indirect = true;
    arr_ptr_bw.js.needs_clone = true;
    interns.intern_type(arr_ptr_bw);
    interns.intern_type(pointer(RAW_ARR_PTR_BW, ARR_PTR_BW, PointerForm::Slot, true));
    interns.intern_type(pointer(RAW_U8, U8, PointerForm::Slot, true));
    interns.intern_type(pointer(REF_U8, U8, PointerForm::Slot, false));

    let mut b8 = FuncBuilder::new(item(9), signature(vec![RAW_ARR_PTR_BW, USIZE], RAW_U8));
    let win = b8.param(RAW_ARR_PTR_BW, NO_ORIGIN);
    let idx = b8.param(USIZE, NO_ORIGIN);
    let raw_field = b8.op(
        e,
        OpKind::RawView {
            root: Root::Value(win),
            path: vec![
                Proj::Deref,
                Proj::Index(idx),
                Proj::Deref,
                Proj::Field { field: 0, ty: U8 },
            ],
            mutable: false,
        },
        RAW_U8,
        NO_ORIGIN,
    );
    b8.terminate(e, RTerm::Return(Some(raw_field)));
    let f8 = b8.finish();
    let p8 = plan_of(&f8, &[(0, "win"), (1, "i")]);
    let js8 = lower(
        &interns,
        "addr_of_transparent_through_window",
        &[],
        &body_of(fn_body_kind(), f8.sig.clone()),
        &f8,
        &p8,
        straight(&f8),
    );
    assert_eq!(
        js8,
        "function addr_of_transparent_through_window(win, i) {\n  let $t0;\n  return ($t0 = __rt.unwindow(win), $t0.$b)[$t0.$o + i];\n}\n"
    );

    let mut b9 = FuncBuilder::new(item(10), signature(vec![RAW_I32], REF_U8));
    let pi = b9.param(RAW_I32, NO_ORIGIN);
    let scaled = b9.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: pi,
            from: RAW_I32,
            to: RAW_U8,
        },
        RAW_U8,
        NO_ORIGIN,
    );
    let reborrowed = b9.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(scaled),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        NO_ORIGIN,
    );
    b9.terminate(e, RTerm::Return(Some(reborrowed)));
    let f9 = b9.finish();
    let p9 = plan_of(&f9, &[(0, "p")]);
    let js9 = lower(
        &interns,
        "reborrow_scaled_byte_ptr",
        &[],
        &body_of(fn_body_kind(), f9.sig.clone()),
        &f9,
        &p9,
        straight(&f9),
    );
    assert_eq!(
        js9,
        "function reborrow_scaled_byte_ptr(p) {\n  return __rt.scale_scalar(p, 4, \"i32\");\n}\n"
    );
}

#[test]
fn float_nan_payload_constants_preserve_bits_and_keep_canonical_nan_compact() {
    const F64: TypeId = TypeId(420);
    const F16: TypeId = TypeId(421);
    let mut interns = world();
    interns.intern_type(descriptor(
        F64,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    interns.intern_type(descriptor(
        F16,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F16),
        2,
    ));

    let emit_const = |name: &str, ty: TypeId, bits: u128, bytes: u8| -> String {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(1), signature(Vec::new(), ty));
        let v = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: match bytes {
                    1 => IntWidth::W8,
                    2 => IntWidth::W16,
                    4 => IntWidth::W32,
                    8 => IntWidth::W64,
                    16 => IntWidth::W128,
                    other => panic!("unexpected scalar byte width {other}"),
                },
            }),
            ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(v)));
        let f = b.finish();
        let p = plan_of(&f, &[]);
        lower(
            &interns,
            name,
            &[],
            &body_of(fn_body_kind(), f.sig.clone()),
            &f,
            &p,
            straight(&f),
        )
    };

    // Canonical quiet NaNs stay compact `NaN`.
    assert_eq!(
        emit_const("f32_canon", F32, u128::from(f32::NAN.to_bits()), 4),
        "function f32_canon() {\n  return NaN;\n}\n"
    );
    assert_eq!(
        emit_const("f64_canon", F64, u128::from(f64::NAN.to_bits()), 8),
        "function f64_canon() {\n  return NaN;\n}\n"
    );

    // Non-canonical quiet NaN payloads and negative NaNs preserve their exact bits.
    assert_eq!(
        emit_const("f32_payload", F32, 0x7fc0_0001, 4),
        "function f32_payload() {\n  return new Float32Array(Uint32Array.of(2143289345).buffer)[0];\n}\n"
    );
    assert_eq!(
        emit_const("f32_neg", F32, 0xffc0_0000, 4),
        "function f32_neg() {\n  return new Float32Array(Uint32Array.of(4290772992).buffer)[0];\n}\n"
    );
    assert_eq!(
        emit_const("f64_payload", F64, 0x7ff8_0000_0000_0001, 8),
        "function f64_payload() {\n  return new Float64Array(Uint32Array.of(1, 2146959360).buffer)[0];\n}\n"
    );
    assert_eq!(
        emit_const("f64_neg", F64, 0xfff8_0000_0000_0000, 8),
        "function f64_neg() {\n  return new Float64Array(Uint32Array.of(0, 4294443008).buffer)[0];\n}\n"
    );

    // Unsupported float widths decline cleanly rather than decoding as f64.
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(1), signature(Vec::new(), F16));
    let v = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W16,
        }),
        F16,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(v)));
    let f = b.finish();
    let p = plan_of(&f, &[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let summary = summary(&[]);
    let opts = Opts::default();
    let name = JsName::new("f16_const".to_owned());
    let _plans_15 = crate::lower::WholeProgramPlans {
        items: super::host::EMPTY_ITEMS,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &super::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_15,
        ascii: None,
    };
    let res = function::lower_raw(
        &input,
        &f,
        &p,
        straight(&f),
        crate::lower::LoweringPhase::SizeProbe,
    );
    assert!(res.is_err(), "expected f16 constant lowering to decline");
}

#[test]
fn mut_str_lowering_preserves_live_slice_and_converts_on_const_boundary() {
    const MUT_STR: TypeId = TypeId(430);
    const RAW_MUT_STR: TypeId = TypeId(431);
    const RAW_CONST_STR: TypeId = TypeId(432);
    const SLICE_U8: TypeId = TypeId(433);
    const MUT_SLICE_U8: TypeId = TypeId(434);
    const RAW_MUT_U8: TypeId = TypeId(435);

    let mut interns = world();
    let mut slice_u8 = descriptor(SLICE_U8, TypeKind::Slice(U8), 0);
    slice_u8.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice_u8.js.is_indirect = true;
    interns.intern_type(slice_u8);
    interns.intern_type(pointer(MUT_STR, STR, PointerForm::FatSlice, false));
    interns.intern_type(pointer(RAW_MUT_STR, STR, PointerForm::FatSlice, true));
    let mut raw_const_str = descriptor(
        RAW_CONST_STR,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: false,
        },
        4,
    );
    raw_const_str.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_const_str);
    interns.intern_type(pointer(
        MUT_SLICE_U8,
        SLICE_U8,
        PointerForm::FatSlice,
        false,
    ));
    interns.intern_type(pointer(RAW_MUT_U8, U8, PointerForm::Slot, true));

    let e = FuncBuilder::ENTRY;

    // 1. &mut [u8] -> &mut str (from_utf8_unchecked_mut) is identity.
    let mut b = FuncBuilder::new(item(1), signature(vec![MUT_SLICE_U8], MUT_STR));
    let s = b.param(MUT_SLICE_U8, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: s,
            from: MUT_SLICE_U8,
            to: MUT_STR,
        },
        MUT_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "to_mut_str", &[], &body, &f, &p, straight(&f)),
        "function to_mut_str(s) {\n  return s;\n}\n"
    );

    // 2. &mut str -> &mut [u8] (as_bytes_mut) is identity.
    let mut b = FuncBuilder::new(item(2), signature(vec![MUT_STR], MUT_SLICE_U8));
    let s = b.param(MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: s,
            from: MUT_STR,
            to: MUT_SLICE_U8,
        },
        MUT_SLICE_U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "as_bytes_mut", &[], &body, &f, &p, straight(&f)),
        "function as_bytes_mut(s) {\n  return s;\n}\n"
    );

    // 3. &mut str -> *mut u8 (as_mut_ptr) projects live { buf, off }.
    let mut b = FuncBuilder::new(item(3), signature(vec![MUT_STR], RAW_MUT_U8));
    let s = b.param(MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: s,
            from: MUT_STR,
            to: RAW_MUT_U8,
        },
        RAW_MUT_U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "as_mut_ptr", &[], &body, &f, &p, straight(&f)),
        "function as_mut_ptr(s) {\n  return { $b: s.$b, $o: s.$o };\n}\n"
    );

    // 4. Reborrow &*s on s: &mut str converts via __rt.bstr_of.
    let mut b = FuncBuilder::new(item(4), signature(vec![MUT_STR], STR_REF));
    let s = b.param(MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(s),
            path: vec![Proj::Deref],
            mutable: false,
        },
        STR_REF,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "reborrow_const", &[], &body, &f, &p, straight(&f)),
        "function reborrow_const(s) {\n  return __rt.bstr_of(s.$b, s.$o, s.$l);\n}\n"
    );

    // 5. PtrMetadata(*mut str) reads .len directly.
    let mut b = FuncBuilder::new(item(5), signature(vec![RAW_MUT_STR], USIZE));
    let s = b.param(RAW_MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s,
            ty: RAW_MUT_STR,
        },
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "mut_str_len", &[], &body, &f, &p, straight(&f)),
        "function mut_str_len(s) {\n  return s.$l;\n}\n"
    );

    // 6. *mut str == *mut str uses __rt.slice_ptr_eq.
    let mut b = FuncBuilder::new(item(6), signature(vec![RAW_MUT_STR, RAW_MUT_STR], BOOL));
    let a = b.param(RAW_MUT_STR, NO_ORIGIN);
    let c = b.param(RAW_MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: a,
            r: c,
            ty: RAW_MUT_STR,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "a"), (1, "b")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "mut_str_eq", &[], &body, &f, &p, straight(&f)),
        "function mut_str_eq(a, b) {\n  return __rt.slice_ptr_eq(a, b);\n}\n"
    );

    // 7. PointerCoercion (*mut str -> *const str) preserves live FatSlice (identity).
    let mut b = FuncBuilder::new(item(7), signature(vec![RAW_MUT_STR], RAW_CONST_STR));
    let s = b.param(RAW_MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: s,
            from: RAW_MUT_STR,
            to: RAW_CONST_STR,
        },
        RAW_CONST_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let p = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "mut_to_const", &[], &body, &f, &p, straight(&f)),
        "function mut_to_const(s) {\n  return s;\n}\n"
    );
}

#[test]
fn nonnull_unique_box_str_preserve_live_fat_slice_across_transmute_deref_and_location() {
    use mires_object::jir::types::TransparentField;

    const RAW_MUT_STR: TypeId = TypeId(440);
    const RAW_CONST_STR: TypeId = TypeId(441);
    const PAT_CONST_STR: TypeId = TypeId(442);
    const NONNULL_STR: TypeId = TypeId(443);
    const UNIQUE_STR: TypeId = TypeId(444);
    const BOX_STR: TypeId = TypeId(445);
    const MUT_STR: TypeId = TypeId(446);
    const RAW_MUT_U8: TypeId = TypeId(447);

    let mut interns = world();
    interns.intern_type(pointer(RAW_MUT_STR, STR, PointerForm::FatSlice, true));
    interns.intern_type(pointer(MUT_STR, STR, PointerForm::FatSlice, false));
    interns.intern_type(pointer(RAW_MUT_U8, U8, PointerForm::Slot, true));

    let mut raw_const_str = descriptor(
        RAW_CONST_STR,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: false,
        },
        8,
    );
    raw_const_str.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_const_str);

    let mut pat_const_str = descriptor(PAT_CONST_STR, TypeKind::Pattern(RAW_CONST_STR), 8);
    pat_const_str.js.peeled = RAW_CONST_STR;
    interns.intern_type(pat_const_str);

    // NonNull<str> declares `pointer: pat!(*const str is !null)` and peels naturally to
    // `*const str` (`PointerForm::FatSlice`).
    let nonnull_name = interns.intern_str("NonNull");
    let mut nonnull_str = descriptor(
        NONNULL_STR,
        TypeKind::Adt {
            def: def(443),
            args: vec![STR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: nonnull_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: PAT_CONST_STR,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    nonnull_str.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: PAT_CONST_STR,
    });
    nonnull_str.js.peeled = RAW_CONST_STR;
    interns.intern_type(nonnull_str);

    let unique_name = interns.intern_str("Unique");
    let mut unique_str = descriptor(
        UNIQUE_STR,
        TypeKind::Adt {
            def: def(444),
            args: vec![STR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: unique_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: NONNULL_STR,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    unique_str.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: NONNULL_STR,
    });
    unique_str.js.peeled = RAW_CONST_STR;
    interns.intern_type(unique_str);

    let box_name = interns.intern_str("Box");
    let mut box_str = descriptor(
        BOX_STR,
        TypeKind::Adt {
            def: def(445),
            args: vec![STR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: box_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: UNIQUE_STR,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    box_str.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: UNIQUE_STR,
    });
    box_str.js.peeled = RAW_CONST_STR;
    interns.intern_type(box_str);

    let e = FuncBuilder::ENTRY;

    // 1. transmute::<*mut str, NonNull<str>> (NonNull::new_unchecked) is identity.
    let mut b = FuncBuilder::new(item(1), signature(vec![RAW_MUT_STR], NONNULL_STR));
    let p = b.param(RAW_MUT_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p,
            from: RAW_MUT_STR,
            to: NONNULL_STR,
        },
        NONNULL_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "p")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "nn_new", &[], &body, &f, &pl, straight(&f)),
        "function nn_new(p) {\n  return p;\n}\n"
    );

    // 2. &str -> *const str (`NonNull::from_ref`) converts Str -> FatSlice via __rt.bstr_bytes.
    let mut b = FuncBuilder::new(item(2), signature(vec![STR_REF], RAW_CONST_STR));
    let s = b.param(STR_REF, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: s,
            from: STR_REF,
            to: RAW_CONST_STR,
        },
        RAW_CONST_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "s")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(
            &interns,
            "str_to_const_ptr",
            &[],
            &body,
            &f,
            &pl,
            straight(&f)
        ),
        "function str_to_const_ptr(s) {\n  return __rt.bstr_bytes(s);\n}\n"
    );

    // 3. &mut *b on Box<str> (and ElaborateBoxDerefs `*const str`) preserves live FatSlice;
    //    &*b converts via __rt.bstr_of.
    let mut b = FuncBuilder::new(item(3), signature(vec![RAW_CONST_STR], MUT_STR));
    let bx = b.param(RAW_CONST_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(bx),
            path: vec![Proj::Deref],
            mutable: true,
        },
        MUT_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "b")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "box_deref_mut", &[], &body, &f, &pl, straight(&f)),
        "function box_deref_mut(b) {\n  return __rt.byte_slice_ref(__rt.detach_str_memo(b));\n}\n"
    );

    let mut b = FuncBuilder::new(item(4), signature(vec![BOX_STR], STR_REF));
    let bx = b.param(BOX_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(bx),
            path: vec![Proj::Deref],
            mutable: false,
        },
        STR_REF,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "b")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "box_deref", &[], &body, &f, &pl, straight(&f)),
        "function box_deref(b) {\n  return __rt.bstr_of(b.$b, b.$o, b.$l);\n}\n"
    );

    // 4. NonNull<str> -> *mut u8 cast detaches memoized `&str` views while preserving live heap
    //    `{ buf, off }` for dealloc.
    let mut b = FuncBuilder::new(item(5), signature(vec![NONNULL_STR], RAW_MUT_U8));
    let nn = b.param(NONNULL_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: nn,
            from: NONNULL_STR,
            to: RAW_MUT_U8,
        },
        RAW_MUT_U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "nn")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "nn_to_u8", &[], &body, &f, &pl, straight(&f)),
        "function nn_to_u8(nn) {\n  let $t0;\n  return $t0 = __rt.detach_str_memo(nn), { $b: $t0.$b, $o: $t0.$o };\n}\n"
    );

    // 5. Elaborated Box<str> `&raw mut (*p)` on `p: *const str` guards against memoized `&str`
    //    views via `__rt.detach_str_memo` while passing live heap/stack `FatSlice` through.
    let mut b = FuncBuilder::new(item(6), signature(vec![RAW_CONST_STR], RAW_MUT_STR));
    let p = b.param(RAW_CONST_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::RawView {
            root: Root::Value(p),
            path: vec![Proj::Deref],
            mutable: true,
        },
        RAW_MUT_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "p")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(
            &interns,
            "raw_mut_from_const_str",
            &[],
            &body,
            &f,
            &pl,
            straight(&f)
        ),
        "function raw_mut_from_const_str(p) {\n  return __rt.detach_str_memo(p);\n}\n"
    );

    // 6. `*const str as *mut str` calls `__rt.detach_str_memo`, while `*mut str -> *const str`
    //    and `*mut str -> *mut str` stay identity.
    let mut b = FuncBuilder::new(item(7), signature(vec![RAW_CONST_STR], RAW_MUT_STR));
    let p = b.param(RAW_CONST_STR, NO_ORIGIN);
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: p,
            from: RAW_CONST_STR,
            to: RAW_MUT_STR,
        },
        RAW_MUT_STR,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "p")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(
            &interns,
            "const_str_to_mut_str",
            &[],
            &body,
            &f,
            &pl,
            straight(&f)
        ),
        "function const_str_to_mut_str(p) {\n  return __rt.detach_str_memo(p);\n}\n"
    );

    // 7. Inlined `<Box<str> as Deref>::deref` + `str::as_bytes` (`bytes_str` -> `str_to_bytes`)
    //    must wrap the folded byte slice in `__rt.byte_slice_ref(...)` so a fresh 1-byte heap
    //    block commits `block.fresh = false` before any downstream `unscale_scalar` (`is_ascii`).
    const SLICE_U8: TypeId = TypeId(710);
    const REF_SLICE_U8: TypeId = TypeId(711);
    let mut slice_u8 = descriptor(SLICE_U8, TypeKind::Slice(U8), 0);
    slice_u8.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice_u8.js.is_indirect = true;
    interns.intern_type(slice_u8);
    let mut ref_slice_u8 = descriptor(
        REF_SLICE_U8,
        TypeKind::Reference {
            pointee: SLICE_U8,
            mutable: false,
        },
        8,
    );
    ref_slice_u8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(ref_slice_u8);

    let mut b = FuncBuilder::new(item(8), signature(vec![BOX_STR], REF_SLICE_U8));
    let bx = b.param(BOX_STR, NO_ORIGIN);
    let deref_str = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(bx),
            path: vec![Proj::Deref],
            mutable: false,
        },
        STR_REF,
        NO_ORIGIN,
    );
    let bytes = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: deref_str,
            from: STR_REF,
            to: REF_SLICE_U8,
        },
        REF_SLICE_U8,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(bytes)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "b")]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    assert_eq!(
        lower(&interns, "box_as_bytes", &[], &body, &f, &pl, straight(&f)),
        "function box_as_bytes(b) {\n  return __rt.byte_slice_ref({ $b: b.$b, $o: b.$o, $l: b.$l });\n}\n"
    );
}

#[test]
fn wide_ptr_ordering_dispatches_slice_ptr_cmp_and_fat_ptr_cmp() {
    use mires_object::jir::types::TransparentField;

    let mut interns = world();

    const RAW_SLICE_UNIT: TypeId = TypeId(720);
    const SLICE_UNIT: TypeId = TypeId(721);
    const RAW_SLICE_U32: TypeId = TypeId(722);
    const SLICE_U32: TypeId = TypeId(723);
    const RAW_CONST_STR: TypeId = TypeId(724);
    const RAW_MUT_STR: TypeId = TypeId(725);
    const RAW_DYN: TypeId = TypeId(726);
    const TAIL_STRUCT: TypeId = TypeId(727);
    const RAW_TAIL: TypeId = TypeId(728);

    let mut slice_unit = descriptor(SLICE_UNIT, TypeKind::Slice(UNIT), 0);
    slice_unit.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice_unit.js.is_indirect = true;
    interns.intern_type(slice_unit);
    let mut raw_slice_unit = descriptor(
        RAW_SLICE_UNIT,
        TypeKind::RawPointer {
            pointee: SLICE_UNIT,
            mutable: false,
        },
        8,
    );
    raw_slice_unit.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_slice_unit);

    let mut slice_u32 = descriptor(SLICE_U32, TypeKind::Slice(U32), 0);
    slice_u32.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice_u32.js.is_indirect = true;
    interns.intern_type(slice_u32);
    let mut raw_slice_u32 = descriptor(
        RAW_SLICE_U32,
        TypeKind::RawPointer {
            pointee: SLICE_U32,
            mutable: false,
        },
        8,
    );
    raw_slice_u32.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_slice_u32);

    let mut raw_const_str = descriptor(
        RAW_CONST_STR,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: false,
        },
        8,
    );
    raw_const_str.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_const_str);

    let mut raw_mut_str = descriptor(
        RAW_MUT_STR,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: true,
        },
        8,
    );
    raw_mut_str.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(raw_mut_str);

    let mut raw_dyn = descriptor(
        RAW_DYN,
        TypeKind::RawPointer {
            pointee: DYNAMIC,
            mutable: false,
        },
        8,
    );
    raw_dyn.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatDyn);
    interns.intern_type(raw_dyn);

    let hdr_key = FieldKey::Name(interns.intern_str("hdr"));
    let tail_key = FieldKey::Name(interns.intern_str("tail"));
    let mut tail_struct = descriptor(
        TAIL_STRUCT,
        TypeKind::Adt {
            def: def(727),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: interns.intern_str("MySlice"),
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: hdr_key,
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: tail_key,
                        ty: SLICE_U32,
                        offset: 4,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        0,
    );
    tail_struct.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    tail_struct.js.is_indirect = true;
    tail_struct.js.shape = mires_object::jir::types::JsShape::UnsizedTail(TransparentField {
        field: mires_object::jir::types::FieldIdx(1),
        ty: SLICE_U32,
    });
    interns.intern_type(tail_struct);
    let mut raw_tail = descriptor(
        RAW_TAIL,
        TypeKind::RawPointer {
            pointee: TAIL_STRUCT,
            mutable: false,
        },
        8,
    );
    raw_tail.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatTail);
    interns.intern_type(raw_tail);

    let cases = [
        (
            1,
            "zst_slice_lt",
            RAW_SLICE_UNIT,
            BinaryOp::Lt,
            "__rt.slice_ptr_cmp(a, b, 0) < 0",
        ),
        (
            2,
            "u32_slice_gt",
            RAW_SLICE_U32,
            BinaryOp::Gt,
            "__rt.slice_ptr_cmp(a, b, 4) > 0",
        ),
        (
            3,
            "const_str_le",
            RAW_CONST_STR,
            BinaryOp::Le,
            "__rt.slice_ptr_cmp(a, b, 1) <= 0",
        ),
        (
            4,
            "mut_str_ge",
            RAW_MUT_STR,
            BinaryOp::Ge,
            "__rt.slice_ptr_cmp(a, b, 1) >= 0",
        ),
        (
            5,
            "dyn_lt",
            RAW_DYN,
            BinaryOp::Lt,
            "__rt.fat_ptr_cmp(a, b, 1) < 0",
        ),
        (
            6,
            "tail_lt",
            RAW_TAIL,
            BinaryOp::Lt,
            "__rt.fat_ptr_cmp(a, b, 1) < 0",
        ),
    ];

    for (idx, name, ptr_ty, op, expected_expr) in cases {
        let mut b = FuncBuilder::new(item(idx), signature(vec![ptr_ty, ptr_ty], BOOL));
        let a = b.param(ptr_ty, NO_ORIGIN);
        let c = b.param(ptr_ty, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let out = b.op(
            e,
            OpKind::Binary {
                op,
                l: a,
                r: c,
                ty: ptr_ty,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let f = b.finish();
        let p = plan_of(&f, &[(0, "a"), (1, "b")]);
        let body = body_of(fn_body_kind(), f.sig.clone());
        assert_eq!(
            lower(&interns, name, &[], &body, &f, &p, straight(&f)),
            format!("function {name}(a, b) {{\n  return {expected_expr};\n}}\n")
        );
    }
}

#[test]
fn transmute_rebuild_preserves_zst_padded_tuple_arity_and_index() {
    let mut interns = world();

    const PADDED_TUPLE: TypeId = TypeId(740);
    const NESTED_TUPLE: TypeId = TypeId(741);
    const ARRAY_ONE_U32: TypeId = TypeId(742);
    const PADDED_ARRAY_TUPLE: TypeId = TypeId(743);

    // `((), u32, ())`
    let mut padded = descriptor(PADDED_TUPLE, TypeKind::Tuple(vec![UNIT, U32, UNIT]), 4);
    padded.js.is_indirect = true;
    padded.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![
            field(FieldKey::Index(0), UNIT),
            field(FieldKey::Index(1), U32),
            field(FieldKey::Index(2), UNIT),
        ]),
    );
    interns.intern_type(padded);

    // `((), (), ((), u32, ()))`
    let mut nested = descriptor(
        NESTED_TUPLE,
        TypeKind::Tuple(vec![UNIT, UNIT, PADDED_TUPLE]),
        4,
    );
    nested.js.is_indirect = true;
    nested.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![
            field(FieldKey::Index(0), UNIT),
            field(FieldKey::Index(1), UNIT),
            field(FieldKey::Index(2), PADDED_TUPLE),
        ]),
    );
    interns.intern_type(nested);

    // `[u32; 1]` and `((), [u32; 1], ())`
    let mut arr1 = descriptor(
        ARRAY_ONE_U32,
        TypeKind::Array {
            element: U32,
            length: 1,
        },
        4,
    );
    arr1.js.is_indirect = true;
    arr1.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![field(FieldKey::Index(0), U32)]),
    );
    interns.intern_type(arr1);

    let mut padded_arr = descriptor(
        PADDED_ARRAY_TUPLE,
        TypeKind::Tuple(vec![UNIT, ARRAY_ONE_U32, UNIT]),
        4,
    );
    padded_arr.js.is_indirect = true;
    padded_arr.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(vec![
            field(FieldKey::Index(0), UNIT),
            field(FieldKey::Index(1), ARRAY_ONE_U32),
            field(FieldKey::Index(2), UNIT),
        ]),
    );
    interns.intern_type(padded_arr);

    let cases = [
        (
            1,
            "decode_padded",
            U32,
            PADDED_TUPLE,
            "[undefined, x, undefined]",
        ),
        (
            2,
            "decode_nested",
            U32,
            NESTED_TUPLE,
            "[undefined, undefined, [undefined, x, undefined]]",
        ),
        (
            3,
            "decode_padded_arr",
            U32,
            PADDED_ARRAY_TUPLE,
            "[undefined, [x], undefined]",
        ),
    ];

    for (idx, name, from_ty, to_ty, expected) in cases {
        let mut b = FuncBuilder::new(item(idx), signature(vec![from_ty], to_ty));
        let x = b.param(from_ty, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let out = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: x,
                from: from_ty,
                to: to_ty,
            },
            to_ty,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let f = b.finish();
        let p = plan_of(&f, &[(0, "x")]);
        let body = body_of(fn_body_kind(), f.sig.clone());
        assert_eq!(
            lower(&interns, name, &[], &body, &f, &p, straight(&f)),
            format!("function {name}(x) {{\n  return {expected};\n}}\n")
        );
    }
}

#[test]
fn array_ref_and_local_subslice_build_aliasing_window_slots() {
    let mut interns = world();
    const MUT_REF_ARRAY: TypeId = TypeId(720);
    const ARRAY_2: TypeId = TypeId(721);
    const MUT_REF_ARRAY_2: TypeId = TypeId(722);
    const RAW_MUT_ARRAY_2: TypeId = TypeId(723);
    const ARRAY_0: TypeId = TypeId(724);
    const REF_ARRAY_0: TypeId = TypeId(725);
    const RAW_ARRAY_0: TypeId = TypeId(726);

    let mut mut_ref_arr = descriptor(
        MUT_REF_ARRAY,
        TypeKind::Reference {
            pointee: ARRAY,
            mutable: true,
        },
        4,
    );
    mut_ref_arr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(mut_ref_arr);

    let mut arr2 = descriptor(
        ARRAY_2,
        TypeKind::Array {
            element: I32,
            length: 2,
        },
        8,
    );
    arr2.js.is_indirect = true;
    arr2.js.needs_clone = true;
    interns.intern_type(arr2);

    let mut mut_ref_arr2 = descriptor(
        MUT_REF_ARRAY_2,
        TypeKind::Reference {
            pointee: ARRAY_2,
            mutable: true,
        },
        4,
    );
    mut_ref_arr2.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(mut_ref_arr2);

    let mut raw_mut_arr2 = descriptor(
        RAW_MUT_ARRAY_2,
        TypeKind::RawPointer {
            pointee: ARRAY_2,
            mutable: true,
        },
        4,
    );
    raw_mut_arr2.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(raw_mut_arr2);

    let mut arr0 = descriptor(
        ARRAY_0,
        TypeKind::Array {
            element: I32,
            length: 0,
        },
        0,
    );
    arr0.js.is_indirect = true;
    interns.intern_type(arr0);

    let mut ref_arr0 = descriptor(
        REF_ARRAY_0,
        TypeKind::Reference {
            pointee: ARRAY_0,
            mutable: false,
        },
        4,
    );
    ref_arr0.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(ref_arr0);

    let mut raw_arr0 = descriptor(
        RAW_ARRAY_0,
        TypeKind::RawPointer {
            pointee: ARRAY_0,
            mutable: false,
        },
        4,
    );
    raw_arr0.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(raw_arr0);

    let e = FuncBuilder::ENTRY;

    // 1. Mutable subslice `&mut (*a)[1..3]` from `&mut [i32; 4]` (both `from_end` modes).
    for (idx, (to, from_end)) in [(3u64, false), (1u64, true)].into_iter().enumerate() {
        let mut b = FuncBuilder::new(
            item(1 + idx as u64),
            signature(vec![MUT_REF_ARRAY], MUT_REF_ARRAY_2),
        );
        let a = b.param(MUT_REF_ARRAY, NO_ORIGIN);
        let mid = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to,
                        from_end,
                    },
                ],
                mutable: true,
            },
            MUT_REF_ARRAY_2,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(mid)));
        let f = b.finish();
        let pl = plan_of(&f, &[(0, "a")]);
        let js = lower(
            &interns,
            "mut_mid",
            &[],
            &body_of(fn_body_kind(), f.sig.clone()),
            &f,
            &pl,
            straight(&f),
        );
        assert!(
            js.contains(
                "__rt.array_ref(($t0 = __rt.unwindow(a), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2, 4)"
            ),
            "{js}"
        );
        assert!(!js.contains(".slice("), "{js}");
    }

    // 2. Mutable subslice directly on a local `[i32; 4]` value.
    let mut b2 = FuncBuilder::new(item(3), signature(vec![ARRAY], MUT_REF_ARRAY_2));
    let local = b2.param(ARRAY, NO_ORIGIN);
    let local_mid = b2.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(local),
            path: vec![Proj::Subslice {
                from: 1,
                to: 1,
                from_end: true,
            }],
            mutable: true,
        },
        MUT_REF_ARRAY_2,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(local_mid)));
    let f2 = b2.finish();
    let pl2 = plan_of(&f2, &[(0, "arr")]);
    let js2 = lower(
        &interns,
        "local_mid",
        &[],
        &body_of(fn_body_kind(), f2.sig.clone()),
        &f2,
        &pl2,
        straight(&f2),
    );
    assert!(
        js2.contains(
            "__rt.array_ref(($t0 = __rt.unwindow(arr), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2, 4)"
        ),
        "{js2}"
    );
    assert!(!js2.contains(".slice("), "{js2}");

    // 3. Raw pointer `&raw mut (*a)[1..3]` returns the window slot directly (not `__rt.box(.slice)`).
    let mut b3 = FuncBuilder::new(item(4), signature(vec![MUT_REF_ARRAY], RAW_MUT_ARRAY_2));
    let a3 = b3.param(MUT_REF_ARRAY, NO_ORIGIN);
    let raw_mid = b3.op(
        e,
        OpKind::RawView {
            root: Root::Value(a3),
            path: vec![
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 1,
                    from_end: true,
                },
            ],
            mutable: true,
        },
        RAW_MUT_ARRAY_2,
        NO_ORIGIN,
    );
    b3.terminate(e, RTerm::Return(Some(raw_mid)));
    let f3 = b3.finish();
    let pl3 = plan_of(&f3, &[(0, "a")]);
    let js3 = lower(
        &interns,
        "raw_mid",
        &[],
        &body_of(fn_body_kind(), f3.sig.clone()),
        &f3,
        &pl3,
        straight(&f3),
    );
    assert!(
        js3.contains("return $t0 = __rt.unwindow(a), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 };"),
        "{js3}"
    );
    assert!(!js3.contains("__rt.box("), "{js3}");

    // 4. Empty subslice `&(*a)[2..2]` and `&raw const (*a)[2..2]` emit zero-width `array_ref`.
    for (idx, is_raw) in [(5u64, false), (6u64, true)] {
        let ret_ty = if is_raw { RAW_ARRAY_0 } else { REF_ARRAY_0 };
        let mut b4 = FuncBuilder::new(item(idx), signature(vec![REF_ARRAY], ret_ty));
        let a4 = b4.param(REF_ARRAY, NO_ORIGIN);
        let kind = if is_raw {
            OpKind::RawView {
                root: Root::Value(a4),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 2,
                        to: 2,
                        from_end: true,
                    },
                ],
                mutable: false,
            }
        } else {
            OpKind::BorrowView {
                root: Root::Value(a4),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 2,
                        to: 2,
                        from_end: true,
                    },
                ],
                mutable: false,
            }
        };
        let empty = b4.op(e, kind, ret_ty, NO_ORIGIN);
        b4.terminate(e, RTerm::Return(Some(empty)));
        let f4 = b4.finish();
        let pl4 = plan_of(&f4, &[(0, "a")]);
        let js4 = lower(
            &interns,
            "empty_sub",
            &[],
            &body_of(fn_body_kind(), f4.sig.clone()),
            &f4,
            &pl4,
            straight(&f4),
        );
        assert!(
            js4.contains(
                "__rt.array_ref(($t0 = __rt.unwindow(a), { $b: $t0.$b, $o: $t0.$o + 2, $w: 0 }), 0, 4)"
            ),
            "{js4}"
        );
    }

    // 5. By-value read `(*a)[1..3]` uses `__rt.read_array` to produce a detached array copy.
    let mut b5 = FuncBuilder::new(item(7), signature(vec![REF_ARRAY], ARRAY_2));
    let a5 = b5.param(REF_ARRAY, NO_ORIGIN);
    let view5 = b5.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(a5),
            path: vec![
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 1,
                    from_end: true,
                },
            ],
            mutable: false,
        },
        MUT_REF_ARRAY_2,
        NO_ORIGIN,
    );
    let val5 = b5.op(e, OpKind::Deref(view5), ARRAY_2, NO_ORIGIN);
    let copy5 = b5.op(e, OpKind::Copy(val5), ARRAY_2, NO_ORIGIN);
    b5.terminate(e, RTerm::Return(Some(copy5)));
    let f5 = b5.finish();
    let pl5 = plan_of(&f5, &[(0, "a")]);
    let js5 = lower(
        &interns,
        "copy_mid",
        &[],
        &body_of(fn_body_kind(), f5.sig.clone()),
        &f5,
        &pl5,
        straight(&f5),
    );
    assert!(
        js5.contains(
            "__rt.read_array(($t0 = __rt.unwindow(a), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2).slice()"
        ),
        "{js5}"
    );
}

#[test]
fn zero_value_handles_transparent_union_over_reference() {
    let mut interns = world();
    let maybe_uninit_ty = TypeId(990);
    let val_name = interns.intern_str("value");
    let variant_name = interns.intern_str("MaybeUninit");

    let mut desc = descriptor(
        maybe_uninit_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 990,
            },
            args: vec![STR_REF],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: variant_name,
                fields: mires_object::index_vec::IndexVec::from(vec![field(
                    FieldKey::Name(val_name),
                    STR_REF,
                )]),
                opaque: false,
            },
        },
        8,
    );
    desc.js.peeled = STR_REF;
    desc.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
        ty: STR_REF,
    });
    interns.types.insert(desc);

    assert!(
        super::value::zero_value(&interns.types, &interns, STR_REF).is_none(),
        "bare `&str` must not have a zero value"
    );
    assert_eq!(
        super::value::zero_value(&interns.types, &interns, maybe_uninit_ty),
        Some(jsast::undefined()),
        "transparent union `MaybeUninit<&str>` must decode to `undefined`"
    );
}

#[test]
fn i64_div_helper_is_bigint_free_and_exact_on_edge_cases() {
    let referenced = BTreeSet::from([JsName::new(super::i64_pair::HELPER_DIV.to_owned())]);
    let existing = BTreeSet::new();
    let preamble: String = super::i64_pair::needed_helper_items(&referenced, &existing)
        .into_iter()
        .map(|item| item.js)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !preamble.contains("BigInt"),
        "64-bit division helper must not allocate BigInt:\n{preamble}"
    );
    let check_js = format!(
        r#"{preamble}
const cases = [
  // [signed, a, b]
  [false, 0n, 1n],
  [false, 42n, 10n],
  [false, 18446744073709551615n, 10n],
  [false, 18446744073709551615n, 2097152n],
  [false, 18446744073709551615n, 2097153n],
  [false, 18446744073709551615n, 4294967296n],
  [false, 18446744073709551615n, 9223372036854775809n],
  [false, 9007199254740991n, 1234567n],
  [false, 0x8000000000000000n, 0x4000000000000001n],
  [true, -9223372036854775808n, 10n],
  [true, -9223372036854775808n, -10n],
  [true, -9223372036854775808n, 1n],
  [true, -9223372036854775808n, 9223372036854775807n],
  [true, 9223372036854775807n, -9223372036854775808n],
  [true, -1234567890123456789n, 987654321098765n],
  [true, 1234567890123456789n, -987654321098765n],
];
for (const [signed, a, b] of cases) {{
  for (const rem of [false, true]) {{
    const al = Number(BigInt.asIntN(32, a));
    const ah = Number(BigInt.asIntN(32, a >> 32n));
    const bl = Number(BigInt.asIntN(32, b));
    const bh = Number(BigInt.asIntN(32, b >> 32n));
    const lo = $__mires_i64_div(al, ah, bl, bh, signed, rem);
    const hi = $__mires_i64_hi;
    const got = signed
      ? (BigInt(hi) << 32n) | BigInt(lo >>> 0)
      : (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
    const exp = rem ? a % b : a / b;
    if (got !== exp) {{
      throw new Error(`mismatch signed=${{signed}} rem=${{rem}} a=${{a}} b=${{b}} got=${{got}} exp=${{exp}}`);
    }}
  }}
}}
"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&check_js)
        .output()
        .expect("node must run i64 div oracle");
    assert!(
        out.status.success(),
        "i64 div oracle failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn release_speed_inlines_f2i_strips_int32_only_wraps_and_uses_typed_array_repeat() {
    let mut interns = world();
    let f64_ty = TypeId(990);
    interns.types.insert(descriptor(
        f64_ty,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    let rot_name = interns.intern_str("rotate_right");
    let arr16_u32 = TypeId(991);
    interns.types.insert(descriptor(
        arr16_u32,
        TypeKind::Array {
            element: U32,
            length: 16,
        },
        64,
    ));

    // 1. Inline saturating float-to-int under ReleaseSpeed.
    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(10), signature(vec![f64_ty], I32));
    let x = b.param(f64_ty, NO_ORIGIN);
    let cast = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::FloatToInt,
            v: x,
            from: f64_ty,
            to: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(cast)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "x")]);
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let lower_speed = |name: &str, func: &Func, plan: &Plan, region| {
        let js_name = JsName::new(name.to_owned());
        let summary = summary(&[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let items = super::host::ItemIndex::new();
        let vtables = super::unsize::VtableIndex::new();
        let _plans_16 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &speed_opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_16,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(
                &input,
                func,
                plan,
                region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower")
            .decl,
        )
    };
    let js_f2i = lower_speed("f2i_speed", &f, &pl, straight(&f));
    assert!(
        !js_f2i.contains("__rt.f2i") && js_f2i.contains("-2147483648") && js_f2i.contains("x | 0"),
        "ReleaseSpeed should inline saturating f2i:\n{js_f2i}"
    );

    // 2. `int32_only` strips redundant `>>> 0` on bitwise/rotate_right chains crossing a block param.
    let mut b2 = FuncBuilder::new(item(11), signature(vec![U32, U32], I32));
    let a = b2.param(U32, NO_ORIGIN);
    let c = b2.param(U32, NO_ORIGIN);
    let seven = b2.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let ror = b2.op(
        e,
        OpKind::Intrinsic {
            name: rot_name,
            args: vec![a, seven],
            types: vec![U32],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        U32,
        NO_ORIGIN,
    );
    let xor = b2.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: ror,
            r: c,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let cont = b2.block();
    let bp = b2.block_param(cont, U32, NO_ORIGIN);
    b2.terminate(e, RTerm::Goto(BlockTarget::new(cont, vec![xor])));
    let as_i32 = b2.op(
        cont,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: bp,
            from: U32,
            to: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b2.terminate(cont, RTerm::Return(Some(as_i32)));
    let f2 = b2.finish();
    let pl2 = plan_of(&f2, &[(0, "a"), (1, "c"), (bp.0, "bp")]);
    let reg2 = Region::Seq(vec![
        Region::Block(payload(&f2, 0, Some((0, 1)))),
        Region::Block(payload(&f2, 1, None)),
        Region::Return,
    ]);
    let js_i32 = lower_speed("ror_xor", &f2, &pl2, reg2);
    assert!(
        !js_i32.contains(">>> 0"),
        "int32_only chain across rotate_right + block param must emit zero `>>> 0`:\n{js_i32}"
    );

    // 3. `Repeat` on `[0u32; 16]` emits `new Uint32Array(16)` under ReleaseSpeed.
    let mut b3 = FuncBuilder::new(item(12), signature(vec![], arr16_u32));
    let zero = b3.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let arr = b3.op(
        e,
        OpKind::Repeat { v: zero, count: 16 },
        arr16_u32,
        NO_ORIGIN,
    );
    b3.terminate(e, RTerm::Return(Some(arr)));
    let f3 = b3.finish();
    let pl3 = plan_of(&f3, &[]);
    let js_arr = lower_speed("mk_arr", &f3, &pl3, straight(&f3));
    assert!(
        js_arr.contains("new Uint32Array(16)"),
        "ReleaseSpeed numeric repeat >= 8 should emit TypedArray:\n{js_arr}"
    );
}

#[test]
fn phase3_typed_heap_lowers_hooks_plain_put_and_zero_offset_guard() {
    use mires_object::jir::semantic::StandardOperation;

    let mut interns = world();
    let f_x = interns.intern_str("x");
    let hook_alloc = interns.intern_str("mires_typed_alloc");
    let hook_dealloc = interns.intern_str("mires_typed_dealloc");
    let hook_box = interns.intern_str("mires_box_new");
    let write_via_move = interns.intern_str("write_via_move");

    let ptr_u32 = TypeId(500);
    let js_val_adt = TypeId(501);
    let ptr_js_val = TypeId(502);
    let pair_adt = TypeId(503);
    let ptr_pair = TypeId(504);

    let mk_raw = |id: TypeId, pointee: TypeId| {
        let mut d = descriptor(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: true,
            },
            4,
        );
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    let mk_struct = |id: TypeId, def_hash: u64, peeled: TypeId, indirect: bool| {
        let mut d = descriptor(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: def_hash,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: f_x,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_x),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        d.js.peeled = peeled;
        d.js.is_indirect = indirect;
        d.js.needs_clone = indirect;
        d
    };

    interns.types.insert(mk_raw(ptr_u32, U32));
    // A host handle can wrap arbitrary JS values despite its Rust u32 layout.
    interns.types.insert(mk_struct(js_val_adt, 1, U32, false));
    interns.types.insert(mk_raw(ptr_js_val, js_val_adt));
    interns.types.insert(mk_struct(pair_adt, 2, pair_adt, true));
    interns.types.insert(mk_raw(ptr_pair, pair_adt));

    let tier_a = crate::analysis::heap::HeapPlan::test_unregistered()
        .with_native_string(false)
        .with_native_vec(false);
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let lower_with =
        |name: &str, func: &Func, plan: &Plan, region, heap: &crate::analysis::heap::HeapPlan| {
            let sum = summary(&[]);
            let body = body_of(fn_body_kind(), func.sig.clone());
            let js_name = JsName::new(name.to_owned());
            let _plans_17 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: super::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &sum,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &speed_opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::default(),
                origin_object: None,
                plans: &_plans_17,
                ascii: None,
            };
            jsast::stmt_to_string(
                &function::lower_raw(
                    &input,
                    func,
                    plan,
                    region,
                    crate::lower::LoweringPhase::SizeProbe,
                )
                .expect("lower")
                .decl,
            )
        };

    // 1. TypedAlloc<u32> -> Uint32Array, TypedAlloc<JsValue> -> Array, BoxNew + TypedDealloc -> no-op.
    let e = RBlockId(0);
    let mut b = FuncBuilder::new(item(90), signature(vec![USIZE], ptr_pair));
    let cap = b.param(USIZE, NO_ORIGIN);
    let f_bool = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        BOOL,
        NO_ORIGIN,
    );
    let p_u32 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(91),
                link_name: hook_alloc,
            },
            args: vec![cap, f_bool],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
        },
        ptr_u32,
        NO_ORIGIN,
    );
    let p_js = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(92),
                link_name: hook_alloc,
            },
            args: vec![cap, f_bool],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
        },
        ptr_js_val,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(93),
                link_name: hook_dealloc,
            },
            args: vec![p_u32, cap],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
        },
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(94),
                link_name: hook_dealloc,
            },
            args: vec![p_js, cap],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
        },
        NO_ORIGIN,
    );
    let pair_val = b.op(
        e,
        OpKind::Aggregate {
            ty: pair_adt,
            variant: 0,
            active_field: None,
            fields: vec![cap],
        },
        pair_adt,
        NO_ORIGIN,
    );
    let boxed = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(95),
                link_name: hook_box,
            },
            args: vec![pair_val],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
        },
        ptr_pair,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(boxed)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "cap"), (p_u32.0, "pu"), (p_js.0, "pj")]);
    let js = lower_with("tier_a_allocs", &f, &pl, straight(&f), &tier_a);
    assert!(js.contains("new Uint32Array(cap)"), "{js}");
    assert!(js.contains("new Array(cap)"), "{js}");
    assert!(!js.contains("mires_typed_"), "{js}");
    assert!(!js.contains("t_dealloc"), "{js}");
    assert!(js.contains("{ $b: [{ x: cap }], $o: 0 }"), "{js}");

    // 2. Dynamic `ptr_add` guards `n === 0` when returned, and folds directly to `_put_plain(p.buf, p.off + n, v)` on write.
    let mut b2 = FuncBuilder::new(
        item(96),
        signature(vec![ptr_pair, USIZE, pair_adt], ptr_pair),
    );
    let p = b2.param(ptr_pair, NO_ORIGIN);
    let n = b2.param(USIZE, NO_ORIGIN);
    let v = b2.param(pair_adt, NO_ORIGIN);
    let dst = b2.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: p,
            r: n,
            ty: ptr_pair,
        },
        ptr_pair,
        NO_ORIGIN,
    );
    b2.effect(
        e,
        OpKind::Intrinsic {
            name: write_via_move,
            types: vec![pair_adt],
            fallback: None,
            args: vec![dst, v],
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    let ret_p = b2.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: p,
            r: n,
            ty: ptr_pair,
        },
        ptr_pair,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(ret_p)));
    let f2 = b2.finish();
    let pl2 = plan_of(&f2, &[(0, "p"), (1, "n"), (2, "v")]);
    let js2 = lower_with("put_and_offset", &f2, &pl2, straight(&f2), &tier_a);
    assert!(
        js2.contains("p.$b[p.$o + n] = v;"),
        "write through dynamic offset on untracked ADT must fold to direct store without slot allocation:\n{js2}"
    );
    assert!(
        js2.contains("n === 0 ? p : { $b: p.$b, $o: p.$o + n }"),
        "returned dynamic offset must guard zero count for dangling pointers:\n{js2}"
    );
}

#[test]
fn phase4_inline_overwrite_copy_one_and_sfp_len() {
    let mut interns = world();
    let copy_nonoverlapping = interns.intern_str("copy_nonoverlapping");

    let pair_adt = TypeId(560);
    let mut_ref_pair = TypeId(561);
    let opt_adt = TypeId(562);
    let mut_ref_opt = TypeId(563);
    let ptr_u32 = TypeId(564);
    let slice_u32 = TypeId(565);
    let ref_slice_u32 = TypeId(566);

    let fx = interns.intern_str("x");
    let fy = interns.intern_str("y");
    let f0 = interns.intern_str("_0");
    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");

    let mut pair_desc = descriptor(
        pair_adt,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: fx,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(fx), U32),
                    field(FieldKey::Name(fy), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = false;
    interns.types.insert(pair_desc);
    interns
        .types
        .insert(pointer(mut_ref_pair, pair_adt, PointerForm::Thin, false));

    let mut opt_desc = descriptor(
        opt_adt,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_none, Vec::new(), 0, Some(0)),
                    variant(v_some, vec![field(FieldKey::Name(f0), U32)], 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        8,
    );
    opt_desc.js.is_indirect = true;
    opt_desc.js.needs_clone = false;
    opt_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(opt_desc);
    interns
        .types
        .insert(pointer(mut_ref_opt, opt_adt, PointerForm::Thin, false));
    interns
        .types
        .insert(pointer(ptr_u32, U32, PointerForm::Slot, true));
    interns
        .types
        .insert(descriptor(slice_u32, TypeKind::Slice(U32), 0));
    interns.types.insert(pointer(
        ref_slice_u32,
        slice_u32,
        PointerForm::FatSlice,
        true,
    ));

    let tier_a = crate::analysis::heap::HeapPlan::test_unregistered()
        .with_native_string(false)
        .with_native_vec(false);
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let lower_tier_a = |name: &str, func: &Func, plan: &Plan, region| {
        let sum = summary(&[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js_name = JsName::new(name.to_owned());
        let _plans_18 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &tier_a,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &speed_opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_18,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(
                &input,
                func,
                plan,
                region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower")
            .decl,
        )
    };

    // 1. Bare `&mut Struct` and `&mut Option<u32>` overwrites inline field assignments without `__rt.overwrite` or `delete`.
    let e = RBlockId(0);
    let mut b1 = FuncBuilder::new(
        item(100),
        signature(vec![mut_ref_pair, mut_ref_opt, U32], UNIT),
    );
    let dst_pair = b1.param(mut_ref_pair, NO_ORIGIN);
    let dst_opt = b1.param(mut_ref_opt, NO_ORIGIN);
    let val = b1.param(U32, NO_ORIGIN);
    let pair_val = b1.op(
        e,
        OpKind::Aggregate {
            ty: pair_adt,
            variant: 0,
            active_field: None,
            fields: vec![val, val],
        },
        pair_adt,
        NO_ORIGIN,
    );
    b1.effect(
        e,
        OpKind::StoreThrough {
            ptr: dst_pair,
            v: pair_val,
        },
        NO_ORIGIN,
    );
    let none_val = b1.op(
        e,
        OpKind::Aggregate {
            ty: opt_adt,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        opt_adt,
        NO_ORIGIN,
    );
    b1.effect(
        e,
        OpKind::StoreThrough {
            ptr: dst_opt,
            v: none_val,
        },
        NO_ORIGIN,
    );
    b1.terminate(e, RTerm::Return(None));
    let f1 = b1.finish();
    let pl1 = plan_of(&f1, &[(0, "dp"), (1, "do"), (2, "v")]);
    let js1 = lower_tier_a("inline_overwrites", &f1, &pl1, straight(&f1));
    assert!(!js1.contains("__rt.overwrite"), "{js1}");
    assert!(!js1.contains("delete "), "{js1}");
    assert!(js1.contains("dp.x = v;"), "{js1}");
    assert!(js1.contains("dp.y = v;"), "{js1}");
    assert!(js1.contains("do.TAG = \"None\";"), "{js1}");
    assert!(js1.contains("do._0 = undefined;"), "{js1}");

    // 2. `copy_nonoverlapping` with constant count 1 inlines directly to element copy without runtime call.
    let mut b2 = FuncBuilder::new(item(101), signature(vec![ptr_u32, ptr_u32], UNIT));
    let src = b2.param(ptr_u32, NO_ORIGIN);
    let dst = b2.param(ptr_u32, NO_ORIGIN);
    let one = b2.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    b2.effect(
        e,
        OpKind::Intrinsic {
            name: copy_nonoverlapping,
            types: vec![U32],
            fallback: None,
            args: vec![src, dst, one],
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(None));
    let f2 = b2.finish();
    let pl2 = plan_of(&f2, &[(0, "s"), (1, "d")]);
    let js2 = lower_tier_a("copy_one", &f2, &pl2, straight(&f2));
    assert!(!js2.contains("copy_nonoverlapping"), "{js2}");
    assert!(js2.contains("d.$b[d.$o] = s.$b[s.$o];"), "{js2}");

    // 3. Tier A `Aggregate(RawPtr)` slice construction uses `__rt.sfp` and `PtrMetadata` folds to `len`.
    let mut b3 = FuncBuilder::new(item(102), signature(vec![ptr_u32, USIZE], USIZE));
    let sp = b3.param(ptr_u32, NO_ORIGIN);
    let slen = b3.param(USIZE, NO_ORIGIN);
    let slice = b3.op(
        e,
        OpKind::Aggregate {
            ty: ref_slice_u32,
            variant: 0,
            active_field: None,
            fields: vec![sp, slen],
        },
        ref_slice_u32,
        NO_ORIGIN,
    );
    let out_len = b3.op(
        e,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: ref_slice_u32,
        },
        USIZE,
        NO_ORIGIN,
    );
    b3.terminate(e, RTerm::Return(Some(out_len)));
    let f3 = b3.finish();
    let pl3 = plan_of(&f3, &[(0, "p"), (1, "n")]);
    let js3 = lower_tier_a("sfp_len_fold", &f3, &pl3, straight(&f3));
    assert!(js3.contains("return n;"), "{js3}");
    assert!(!js3.contains("slice_from_parts"), "{js3}");
}

#[test]
fn smi_u32_struct_fields_store_and_compare_signed_i32_and_cast_back_to_u32() {
    let mut interns = world();
    let prev_k = interns.intern_str("prev_z");
    let next_k = interns.intern_str("next_z");
    let node_name = interns.intern_str("Node");
    let node_ty = TypeId(500);
    let node_fields = vec![
        field(FieldKey::Name(prev_k), U32),
        field(FieldKey::Name(next_k), U32),
    ];
    let mut node_desc = descriptor(
        node_ty,
        TypeKind::Adt {
            def: def(500),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: node_name,
                fields: mires_object::index_vec::IndexVec::from(node_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    node_desc.js.is_indirect = true;
    node_desc.js.needs_clone = true;
    interns.types.insert(node_desc);

    let mut_ref_node = TypeId(501);
    interns
        .types
        .insert(pointer(mut_ref_node, node_ty, PointerForm::Thin, false));

    let heap = crate::analysis::heap::HeapPlan::default()
        .with_smi_u32_fields(BTreeSet::from([(node_ty, 0), (node_ty, 1)]));

    // Function: takes `(out: &mut Node, p: Node, x: u32) -> usize`, stores
    // `Node { prev_z: u32::MAX, next_z: x }` into `*out`, checks `p.prev_z == u32::MAX`,
    // and returns `p.next_z as usize` (must wrap back to `>>> 0`).
    let mut b = FuncBuilder::new(
        item(500),
        signature(vec![mut_ref_node, node_ty, U32], USIZE),
    );
    let e = RBlockId(0);
    let out = b.param(mut_ref_node, NO_ORIGIN);
    let p = b.param(node_ty, NO_ORIGIN);
    let x = b.param(U32, NO_ORIGIN);
    let none = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u32::MAX),
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let node = b.op(
        e,
        OpKind::Aggregate {
            ty: node_ty,
            variant: 0,
            active_field: None,
            fields: vec![none, x],
        },
        node_ty,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: out, v: node }, NO_ORIGIN);
    let pz = b.op(
        e,
        OpKind::Field {
            base: p,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let is_none = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: pz,
            r: none,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    let nz = b.op(
        e,
        OpKind::Field {
            base: p,
            variant: None,
            field: 1,
        },
        U32,
        NO_ORIGIN,
    );
    let nz_usize = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: nz,
            from: U32,
            to: USIZE,
        },
        USIZE,
        NO_ORIGIN,
    );
    let b_then = b.block();
    let b_else = b.block();
    b.terminate(
        e,
        RTerm::Switch {
            scrut: is_none,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, b_then)],
            default: BlockTarget::bare(b_else),
        },
    );
    let zero = b.op(
        b_then,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        USIZE,
        NO_ORIGIN,
    );
    b.terminate(b_then, RTerm::Return(Some(zero)));
    b.terminate(b_else, RTerm::Return(Some(nz_usize)));

    let f = b.finish();
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let fuse_plan = crate::lower::fuse::plan_raw(&f, None, &interns.types, &interns, &opts);
    let structured =
        crate::lower::structure::structure_raw(&f, &fuse_plan, &interns.types).unwrap();
    let sum = summary(&[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let js_name = JsName::new("smi_node_test".to_owned());
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let _plans_19 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        heap: &heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_19,
        ascii: None,
    };
    let lowered = super::function::lower_raw(
        &input,
        &f,
        &fuse_plan,
        structured.region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .unwrap();
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        (js.contains("prev_z: -1") || js.contains("prev_z = -1"))
            && (js.contains("next_z: $v2 | 0") || js.contains("next_z = $v2 | 0")),
        "expected Smi i32 aggregate store (`prev_z: -1`, `next_z: $v2 | 0`): {js}"
    );
    assert!(
        js.contains("=== -1") && !js.contains("4294967295"),
        "expected Smi `=== -1` comparison without 4294967295: {js}"
    );
    assert!(
        js.contains("next_z >>> 0"),
        "expected `u32 as usize` to canonicalize signed Smi field back via `>>> 0`: {js}"
    );
}

#[test]
fn split_i64_struct_fields_lower_bigint_free_with_clone_and_zero_init() {
    let mut interns = world();
    let acc_k = interns.intern_str("acc");
    let tag_k = interns.intern_str("tag");
    let state_name = interns.intern_str("AccState");
    let state_ty = TypeId(502);
    let state_fields = vec![
        field(FieldKey::Name(acc_k), I64),
        field(FieldKey::Name(tag_k), U32),
    ];
    let mut state_desc = descriptor(
        state_ty,
        TypeKind::Adt {
            def: def(502),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: state_name,
                fields: mires_object::index_vec::IndexVec::from(state_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
    );
    state_desc.js.is_indirect = true;
    state_desc.js.needs_clone = true;
    interns.types.insert(state_desc);

    let mut_ref_state = TypeId(503);
    interns
        .types
        .insert(pointer(mut_ref_state, state_ty, PointerForm::Thin, false));

    let heap = crate::analysis::heap::HeapPlan::default()
        .with_split_i64_fields(BTreeSet::from([(state_ty, 0)]));

    // Verify `clone_expr_with_flat_plans`, `fresh_container_for_with_plans`, and `zero_value_for_heap_plan_with_plans`.
    let cloned = jsast::expr_to_string(&super::value::clone_expr_with_flat_plans(
        &interns.types,
        &interns,
        state_ty,
        jsast::id("s"),
        crate::lower::NestedClone::default(),
        super::value::ClonePolicy::Speed,
        super::value::FlatPlans {
            split_i64_fields: Some(heap.split_i64_fields()),
            ..super::value::FlatPlans::default()
        },
    ));
    assert!(
        cloned.contains("acc$lo: s.acc$lo") && cloned.contains("acc$hi: s.acc$hi"),
        "expected split i64 struct clone keys: {cloned}"
    );
    let zero = jsast::expr_to_string(
        &super::value::zero_value_for_heap_plan_with_plans(
            &interns.types,
            &interns,
            state_ty,
            &heap,
            None,
            None,
        )
        .expect("zero value"),
    );
    assert!(
        zero.contains("acc$lo: 0") && zero.contains("acc$hi: 0") && !zero.contains("0n"),
        "expected Int32 zero init for split i64 struct: {zero}"
    );
    let fresh = jsast::expr_to_string(
        &super::value::fresh_container_for_with_plans(
            &interns.types,
            &interns,
            state_ty,
            true,
            None,
            None,
            Some(heap.split_i64_fields()),
        )
        .expect("fresh container"),
    );
    assert!(
        fresh.contains("acc$lo:") && fresh.contains("acc$hi:"),
        "expected split i64 fresh container keys: {fresh}"
    );

    // Function: `(s: &mut AccState, delta: u32) -> u32` computing
    // `s.acc = s.acc.wrapping_add(delta as u64); ((s.acc >> 32) ^ s.acc) as u32`.
    let mut b = FuncBuilder::new(item(502), signature(vec![mut_ref_state, U32], U32));
    let e = RBlockId(0);
    let s = b.param(mut_ref_state, NO_ORIGIN);
    let delta = b.param(U32, NO_ORIGIN);
    let view = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(s),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: I64 }],
            mutable: true,
        },
        TypeId(504),
        NO_ORIGIN,
    );
    interns
        .types
        .insert(pointer(TypeId(504), I64, PointerForm::Slot, false));
    let cur = b.op(e, OpKind::Deref(view), I64, NO_ORIGIN);
    let delta64 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: delta,
            from: U32,
            to: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let next = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: cur,
            r: delta64,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: view, v: next }, NO_ORIGIN);
    let c32 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 32,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let hi = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Shr,
            l: next,
            r: c32,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let xored = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: hi,
            r: next,
            ty: I64,
        },
        I64,
        NO_ORIGIN,
    );
    let out = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: xored,
            from: I64,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));

    let f = b.finish();
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let fuse_plan = crate::lower::fuse::plan_raw(&f, None, &interns.types, &interns, &opts);
    let structured =
        crate::lower::structure::structure_raw(&f, &fuse_plan, &interns.types).unwrap();
    let sum = summary(&[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let js_name = JsName::new("split_i64_test".to_owned());
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let _plans_20 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        heap: &heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_20,
        ascii: None,
    };
    let lowered = super::function::lower_raw(
        &input,
        &f,
        &fuse_plan,
        structured.region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .unwrap();
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains("acc$lo") && js.contains("acc$hi"),
        "expected split acc$lo / acc$hi field accesses: {js}"
    );
    assert!(
        !js.contains("BigInt"),
        "expected zero BigInt allocations for split i64 struct update: {js}"
    );
}

#[test]
fn pow2_unsigned_div_rem_shifts_and_masks_while_signed_keeps_div_rem() {
    let interns = world();
    let e = RBlockId(0);

    // 1. Unsigned u32 div/rem by power-of-2 constants (both single-use inline and multi-use
    //    materialized constant `32`, plus `/ 2`, `/ 1`, `% 1`, and non-pow2 `/ 3`).
    let mut b = FuncBuilder::new(item(600), signature(vec![U32, U8], U32));
    let x = b.param(U32, NO_ORIGIN);
    let byte_v = b.param(U8, NO_ORIGIN);
    let c32 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 32,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let d32 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: x,
            r: c32,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let r32 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Rem,
            l: x,
            r: c32,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c2 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let d2 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: x,
            r: c2,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c1 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let d1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: d2,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let r1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Rem,
            l: x,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c4_u8 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 4,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        U8,
        NO_ORIGIN,
    );
    let b_div4 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: byte_v,
            r: c4_u8,
            ty: U8,
        },
        U8,
        NO_ORIGIN,
    );
    let b_u32 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: b_div4,
            from: U8,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    // Combine via XOR of nonneg_i31 operands (should NOT need trailing `>>> 0`!).
    let t1 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: d32,
            r: r32,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let t2 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: t1,
            r: d1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let t3 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: t2,
            r: r1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let out = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: t3,
            r: b_u32,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(out)));
    let f_u = b.finish();
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let fuse_u = crate::lower::fuse::plan_raw(&f_u, None, &interns.types, &interns, &opts);
    let struct_u = crate::lower::structure::structure_raw(&f_u, &fuse_u, &interns.types).unwrap();
    let sum = summary(&[]);
    let body_u = body_of(fn_body_kind(), f_u.sig.clone());
    let js_name_u = JsName::new("unsigned_pow2".to_owned());
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let _plans_21 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input_u = LowerInput {
        name: &js_name_u,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body_u),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_21,
        ascii: None,
    };
    let js_u = jsast::stmt_to_string(
        &super::function::lower_raw(
            &input_u,
            &f_u,
            &fuse_u,
            struct_u.region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .unwrap()
        .decl,
    );
    assert!(
        js_u.contains(">>> 5")
            && js_u.contains("& 31")
            && js_u.contains(">>> 1")
            && js_u.contains(">>> 2"),
        "expected pow2 unsigned div/rem lowered to shifts and masks:\n{js_u}"
    );
    assert!(
        !js_u.contains("/ 32")
            && !js_u.contains("% 32")
            && !js_u.contains("/ 2")
            && !js_u.contains(">>> 0"),
        "expected zero float div/rem and zero redundant >>> 0:\n{js_u}"
    );

    // 2. Signed `i32` division/remainder by power of 2 MUST keep `/` and `%` (truncates toward 0).
    let mut bs = FuncBuilder::new(item(601), signature(vec![I32], I32));
    let sx = bs.param(I32, NO_ORIGIN);
    let sc2 = bs.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let sd2 = bs.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: sx,
            r: sc2,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let sr2 = bs.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Rem,
            l: sx,
            r: sc2,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let sout = bs.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sd2,
            r: sr2,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    bs.terminate(e, RTerm::Return(Some(sout)));
    let f_s = bs.finish();
    let fuse_s = crate::lower::fuse::plan_raw(&f_s, None, &interns.types, &interns, &opts);
    let struct_s = crate::lower::structure::structure_raw(&f_s, &fuse_s, &interns.types).unwrap();
    let body_s = body_of(fn_body_kind(), f_s.sig.clone());
    let js_name_s = JsName::new("signed_pow2".to_owned());
    let _plans_22 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input_s = LowerInput {
        name: &js_name_s,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body_s),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_22,
        ascii: None,
    };
    let js_s = jsast::stmt_to_string(
        &super::function::lower_raw(
            &input_s,
            &f_s,
            &fuse_s,
            struct_s.region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .unwrap()
        .decl,
    );
    assert!(
        js_s.contains("/ 2")
            && js_s.contains("% 2")
            && !js_s.contains(">>> 1")
            && !js_s.contains(">> 1"),
        "signed i32 div/rem by power of 2 must NOT become shift/mask:\n{js_s}"
    );
}

#[test]
fn licm_does_not_hoist_var_reassigned_before_continue_with_trailing_throw() {
    use mires_jsast::jsast::Stmt;
    use std::collections::HashSet;

    // Regression for `core$fmt$write`: a branch containing `{ w = next; continue; }` followed by
    // a trailing unreachable `throw` must NOT be treated as `stmts_definitely_diverge`!
    let mut body = vec![
        Stmt::Lets(vec![
            ("w".to_owned(), None),
            ("e".to_owned(), None),
            ("d".to_owned(), None),
        ]),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("w"),
            jsast::member(jsast::id("b"), "template"),
        ),
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("e"),
                jsast::index(
                    jsast::member(jsast::id("w"), "buf"),
                    jsast::member(jsast::id("w"), "off"),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d"),
                jsast::object_of(vec![
                    ("buf", jsast::member(jsast::id("w"), "buf")),
                    (
                        "off",
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(jsast::id("w"), "off"),
                            jsast::num(1),
                        ),
                    ),
                ]),
            ),
            Stmt::If(
                jsast::binary(jsast::BinOp::StrictEq, jsast::id("e"), jsast::num(0)),
                vec![Stmt::Return(Some(jsast::num(0)))],
                Some(vec![
                    Stmt::Labeled(
                        "a".to_owned(),
                        Box::new(Stmt::Block(vec![
                            jsast::assign_stmt(jsast::AssignTarget::ident("w"), jsast::id("d")),
                            Stmt::Continue(None),
                        ])),
                    ),
                    Stmt::Throw(jsast::call(jsast::id("$ur_1"), vec![])),
                ]),
            ),
        ]),
    ];
    let mut local_names: HashSet<String> = ["b", "w", "e", "d"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    let imm = HashSet::new();
    super::loop_opt::hoist_loop_invariant_props(
        &mut body,
        &mut local_names,
        &mut extra_decls,
        &imm,
        None,
    );
    let printed = jsast::stmt_to_string(&Stmt::Block(body));
    assert!(
        extra_decls.is_empty() && !printed.contains("= w.buf;") && !printed.contains("= w.off;"),
        "must not hoist w.buf/w.off when w is reassigned before continue:\n{printed}"
    );
}

#[test]
fn root2_resolve_addr_note_prefix_and_one_elem_indirect_array_transmute() {
    use mires_object::jir::types::FieldDescriptor;

    const RAW_U8: TypeId = TypeId(450);
    const RAW_POINT: TypeId = TypeId(451);
    const RAW_UNIT: TypeId = TypeId(452);
    const REF_OWNED: TypeId = TypeId(453);
    const OWNED: TypeId = TypeId(454);
    const ASCII_ENUM: TypeId = TypeId(455);
    const ARR_ENUM_4: TypeId = TypeId(456);
    const RAW_ARR_ENUM_4: TypeId = TypeId(457);
    const ARR_U8_4: TypeId = TypeId(458);
    const RAW_ARR_U8_4: TypeId = TypeId(459);
    const ONE_PT_ARR: TypeId = TypeId(460);
    const MU_ONE_PT_ARR: TypeId = TypeId(461);

    let mut interns = world();
    interns.intern_type(pointer(RAW_U8, U8, PointerForm::Slot, true));
    interns.intern_type(pointer(RAW_POINT, POINT, PointerForm::Slot, true));
    interns.intern_type(pointer(RAW_UNIT, UNIT, PointerForm::Thin, true));

    // 1. `usize -> *mut u8` emits `__rt.resolve_addr(addr, 1)` for non-small unsigned addresses.
    let e = FuncBuilder::ENTRY;
    let mut b1 = FuncBuilder::new(item(1), signature(vec![USIZE], RAW_U8));
    let a1 = b1.param(USIZE, NO_ORIGIN);
    let p1 = b1.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerWithExposedProvenance,
            v: a1,
            from: USIZE,
            to: RAW_U8,
        },
        RAW_U8,
        NO_ORIGIN,
    );
    b1.terminate(e, RTerm::Return(Some(p1)));
    let f1 = b1.finish();
    let plan1 = plan_of(&f1, &[(0, "addr")]);
    let body1 = body_of(fn_body_kind(), f1.sig.clone());
    let js1 = lower(
        &interns,
        "recover_u8",
        &[],
        &body1,
        &f1,
        &plan1,
        straight(&f1),
    );
    assert!(
        js1.contains("__rt.resolve_addr(addr, 1)"),
        "expected resolve_addr(addr, 1): {js1}"
    );

    // 2. Indirect struct with strict offset-0 prefix (`Owned { rc: u32, payload: Point }`)
    // erased to `*mut ()` records its prefix chain via `__rt.note_prefix`.
    let rc_k = interns.intern_str("rc");
    let pay_k = interns.intern_str("payload");
    let owned_name = interns.intern_str("Owned");
    let mut owned_desc = descriptor(
        OWNED,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 454,
            },
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: owned_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(rc_k),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(pay_k),
                        ty: POINT,
                        offset: 4,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        12,
    );
    owned_desc.js.is_indirect = true;
    interns.intern_type(owned_desc);
    interns.intern_type(pointer(REF_OWNED, OWNED, PointerForm::Thin, false));

    let mut b2 = FuncBuilder::new(item(2), signature(vec![REF_OWNED], RAW_UNIT));
    let o2 = b2.param(REF_OWNED, NO_ORIGIN);
    let erased = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: o2,
            from: REF_OWNED,
            to: RAW_UNIT,
        },
        RAW_UNIT,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(erased)));
    let f2 = b2.finish();
    let plan2 = plan_of(&f2, &[(0, "owned")]);
    let body2 = body_of(fn_body_kind(), f2.sig.clone());
    let js2 = lower(
        &interns,
        "erase_owned",
        &[],
        &body2,
        &f2,
        &plan2,
        straight(&f2),
    );
    assert!(
        js2.contains("__rt.note_prefix(owned, [12, \"rc\", 4])"),
        "expected __rt.note_prefix for strict offset-0 erasure: {js2}"
    );

    // 3. `*const [AsciiEnum; 4] -> *const [u8; 4]` skips `unscale` and uses `pod_window_slot`.
    let mut enum_desc = descriptor(
        ASCII_ENUM,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 455,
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
    enum_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: mires_object::jir::types::IntWidth::W8,
            signed: false,
        });
    interns.intern_type(enum_desc);
    let mut arr_enum = descriptor(
        ARR_ENUM_4,
        TypeKind::Array {
            element: ASCII_ENUM,
            length: 4,
        },
        4,
    );
    arr_enum.js.is_indirect = true;
    interns.intern_type(arr_enum);
    interns.intern_type(pointer(RAW_ARR_ENUM_4, ARR_ENUM_4, PointerForm::Slot, true));
    let mut arr_u8 = descriptor(
        ARR_U8_4,
        TypeKind::Array {
            element: U8,
            length: 4,
        },
        4,
    );
    arr_u8.js.is_indirect = true;
    interns.intern_type(arr_u8);
    interns.intern_type(pointer(RAW_ARR_U8_4, ARR_U8_4, PointerForm::Slot, true));

    let mut b3 = FuncBuilder::new(item(3), signature(vec![RAW_ARR_ENUM_4], RAW_ARR_U8_4));
    let p3 = b3.param(RAW_ARR_ENUM_4, NO_ORIGIN);
    let c3 = b3.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: p3,
            from: RAW_ARR_ENUM_4,
            to: RAW_ARR_U8_4,
        },
        RAW_ARR_U8_4,
        NO_ORIGIN,
    );
    b3.terminate(e, RTerm::Return(Some(c3)));
    let f3 = b3.finish();
    let plan3 = plan_of(&f3, &[(0, "p")]);
    let body3 = body_of(fn_body_kind(), f3.sig.clone());
    let js3 = lower(
        &interns,
        "cast_enum_arr",
        &[],
        &body3,
        &f3,
        &plan3,
        straight(&f3),
    );
    assert!(
        js3.contains("__rt.pod_window_slot") && !js3.contains("__rt.unscale("),
        "1-byte enum array cast must skip unscale: {js3}"
    );

    // 4. `MaybeUninit<[Point; 1]> -> [Point; 1]` transmute must stay an identity move (not
    // dereference `x[0].field` on an uninitialized 1-element array, as in `smallvec::test_retain`).
    let mut one_pt = descriptor(
        ONE_PT_ARR,
        TypeKind::Array {
            element: POINT,
            length: 1,
        },
        8,
    );
    one_pt.js.is_indirect = true;
    interns.intern_type(one_pt);
    let mu_name = interns.intern_str("MaybeUninit");
    let mut mu_one_pt = descriptor(
        MU_ONE_PT_ARR,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 461,
            },
            args: vec![ONE_PT_ARR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: mu_name,
                fields: mires_object::index_vec::IndexVec::new(),
                opaque: false,
            },
        },
        8,
    );
    mu_one_pt.js.is_indirect = true;
    mu_one_pt.js.peeled = ONE_PT_ARR;
    interns.intern_type(mu_one_pt);

    let mut b4 = FuncBuilder::new(item(4), signature(vec![MU_ONE_PT_ARR], ONE_PT_ARR));
    let m4 = b4.param(MU_ONE_PT_ARR, NO_ORIGIN);
    let t4 = b4.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: m4,
            from: MU_ONE_PT_ARR,
            to: ONE_PT_ARR,
        },
        ONE_PT_ARR,
        NO_ORIGIN,
    );
    b4.terminate(e, RTerm::Return(Some(t4)));
    let f4 = b4.finish();
    let plan4 = plan_of(&f4, &[(0, "m")]);
    let body4 = body_of(fn_body_kind(), f4.sig.clone());
    let js4 = lower(
        &interns,
        "assume_init_one",
        &[],
        &body4,
        &f4,
        &plan4,
        straight(&f4),
    );
    assert_eq!(
        js4, "function assume_init_one(m) {\n  return m;\n}\n",
        "MaybeUninit<[Indirect; 1]> assume_init must be an identity move: {js4}"
    );
}

#[test]
fn optimized_inline_overwrite_without_typed_heap_and_array_literal() {
    let mut interns = world();
    let pair_adt = TypeId(720);
    let mut_ref_pair = TypeId(721);
    let opt_adt = TypeId(722);
    let mut_ref_opt = TypeId(723);
    let arr4_u32 = TypeId(724);
    let mut_ref_arr4 = TypeId(725);

    let fx = interns.intern_str("x");
    let fy = interns.intern_str("y");
    let f0 = interns.intern_str("_0");
    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");

    let mut pair_desc = descriptor(
        pair_adt,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: fx,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(fx), U32),
                    field(FieldKey::Name(fy), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = true;
    interns.types.insert(pair_desc);
    interns
        .types
        .insert(pointer(mut_ref_pair, pair_adt, PointerForm::Thin, false));

    let mut opt_desc = descriptor(
        opt_adt,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 21,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_none, Vec::new(), 0, Some(0)),
                    variant(v_some, vec![field(FieldKey::Name(f0), U32)], 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        8,
    );
    opt_desc.js.is_indirect = true;
    opt_desc.js.needs_clone = true;
    opt_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(opt_desc);
    interns
        .types
        .insert(pointer(mut_ref_opt, opt_adt, PointerForm::Thin, false));

    let mut arr4_desc = descriptor(
        arr4_u32,
        TypeKind::Array {
            element: U32,
            length: 4,
        },
        16,
    );
    arr4_desc.js.is_indirect = true;
    arr4_desc.js.needs_clone = true;
    interns.types.insert(arr4_desc);
    interns
        .types
        .insert(pointer(mut_ref_arr4, arr4_u32, PointerForm::Thin, false));

    // Tier A disabled (`typed_heap_enabled == false`, as on `regex`/`toml`/`encoding_rs`),
    // while optimizer is ON (`opts.is_optimized() == true`).
    let no_tier_a = crate::analysis::heap::HeapPlan::default();
    assert!(!no_tier_a.typed_heap_enabled());
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let lower_opt = |name: &str, func: &Func, plan: &Plan| {
        let sum = summary(&[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js_name = JsName::new(name.to_owned());
        let _plans_23 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            heap: &no_tier_a,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let _phase_23 = crate::lower::LoweringPhase::Final {
            abi: None,
            bigints: None,
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &speed_opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_23,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(&input, func, plan, straight(func), _phase_23)
                .expect("lower")
                .decl,
        )
    };

    // 1. Struct, enum, and `[u32; 4]` literal overwrites inline without `typed_heap_enabled`.
    let e = RBlockId(0);
    let mut b1 = FuncBuilder::new(
        item(110),
        signature(vec![mut_ref_pair, mut_ref_opt, mut_ref_arr4, U32], UNIT),
    );
    let dp = b1.param(mut_ref_pair, NO_ORIGIN);
    let dopt = b1.param(mut_ref_opt, NO_ORIGIN);
    let da = b1.param(mut_ref_arr4, NO_ORIGIN);
    let v = b1.param(U32, NO_ORIGIN);
    let pair_val = b1.op(
        e,
        OpKind::Aggregate {
            ty: pair_adt,
            variant: 0,
            active_field: None,
            fields: vec![v, v],
        },
        pair_adt,
        NO_ORIGIN,
    );
    b1.effect(
        e,
        OpKind::StoreThrough {
            ptr: dp,
            v: pair_val,
        },
        NO_ORIGIN,
    );
    let none_val = b1.op(
        e,
        OpKind::Aggregate {
            ty: opt_adt,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        opt_adt,
        NO_ORIGIN,
    );
    b1.effect(
        e,
        OpKind::StoreThrough {
            ptr: dopt,
            v: none_val,
        },
        NO_ORIGIN,
    );
    let arr_val = b1.op(
        e,
        OpKind::Aggregate {
            ty: arr4_u32,
            variant: 0,
            active_field: None,
            fields: vec![v, v, v, v],
        },
        arr4_u32,
        NO_ORIGIN,
    );
    b1.effect(
        e,
        OpKind::StoreThrough {
            ptr: da,
            v: arr_val,
        },
        NO_ORIGIN,
    );
    b1.terminate(e, RTerm::Return(None));
    let f1 = b1.finish();
    let pl1 = plan_of(&f1, &[(0, "dp"), (1, "dopt"), (2, "da"), (3, "v")]);
    let js1 = lower_opt("inline_no_tier_a", &f1, &pl1);
    assert!(
        !js1.contains("__rt.overwrite"),
        "expected try_inline_overwrite to run without typed_heap_enabled:\n{js1}"
    );
    assert!(
        js1.contains("dp.x = v;") && js1.contains("dp.y = v;"),
        "{js1}"
    );
    assert!(
        js1.contains("dopt.TAG = \"None\";") && js1.contains("dopt._0 = undefined;"),
        "{js1}"
    );
    assert!(
        js1.contains("da[0] = v;")
            && js1.contains("da[1] = v;")
            && js1.contains("da[2] = v;")
            && js1.contains("da[3] = v;"),
        "expected array literal overwrite to inline element stores:\n{js1}"
    );

    // 2. Non-literal `[u32; 4]` value keeps `__rt.overwrite` fallback (for TypedArray `.set`).
    let mut b2 = FuncBuilder::new(item(111), signature(vec![mut_ref_arr4, arr4_u32], UNIT));
    let da2 = b2.param(mut_ref_arr4, NO_ORIGIN);
    let src2 = b2.param(arr4_u32, NO_ORIGIN);
    b2.effect(e, OpKind::StoreThrough { ptr: da2, v: src2 }, NO_ORIGIN);
    b2.terminate(e, RTerm::Return(None));
    let f2 = b2.finish();
    let pl2 = plan_of(&f2, &[(0, "da"), (1, "src")]);
    let js2 = lower_opt("array_var_overwrite", &f2, &pl2);
    assert!(
        js2.contains("__rt.overwrite(da, src)"),
        "non-literal array overwrite must keep __rt.overwrite fallback:\n{js2}"
    );
}

#[test]
fn inline_read_array_window_folds_from_le_bytes_when_clean() {
    let mut interns = world();
    let read_via_copy_sym = interns.intern_str("read_via_copy");
    let u16_ty = TypeId(730);
    let ptr_u8 = TypeId(731);
    let arr2_u8 = TypeId(732);
    let ptr_arr2_u8 = TypeId(733);
    let arr4_u8 = TypeId(734);
    let ptr_arr4_u8 = TypeId(735);

    interns.types.insert(int(u16_ty, false, 16));
    interns
        .types
        .insert(pointer(ptr_u8, U8, PointerForm::Slot, true));
    let mut arr2_desc = descriptor(
        arr2_u8,
        TypeKind::Array {
            element: U8,
            length: 2,
        },
        2,
    );
    arr2_desc.js.is_indirect = true;
    arr2_desc.js.needs_clone = true;
    interns.types.insert(arr2_desc);
    interns
        .types
        .insert(pointer(ptr_arr2_u8, arr2_u8, PointerForm::Slot, true));

    let mut arr4_desc = descriptor(
        arr4_u8,
        TypeKind::Array {
            element: U8,
            length: 4,
        },
        4,
    );
    arr4_desc.js.is_indirect = true;
    arr4_desc.js.needs_clone = true;
    interns.types.insert(arr4_desc);
    interns
        .types
        .insert(pointer(ptr_arr4_u8, arr4_u8, PointerForm::Slot, true));

    let clean_heap = crate::analysis::heap::HeapPlan::test_unregistered()
        .with_native_string(false)
        .with_native_vec(false);
    let dirty_heap = crate::analysis::heap::HeapPlan::default();
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();

    let lower_case = |name: &str,
                      func: &Func,
                      plan: &Plan,
                      bv: crate::analysis::byte_views::ByteViewPlan,
                      heap: &crate::analysis::heap::HeapPlan| {
        let sum = summary(&[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js_name = JsName::new(name.to_owned());
        let _plans_24 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: bv,
            heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let _phase_24 = crate::lower::LoweringPhase::Final {
            abi: None,
            bigints: None,
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &speed_opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_24,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(&input, func, plan, straight(func), _phase_24)
                .expect("lower")
                .decl,
        )
    };

    // Build `u16::from_le_bytes(ptr::read(c as *const [u8; 2]))`
    let e = RBlockId(0);
    let mut b2 = FuncBuilder::new(item(120), signature(vec![ptr_u8], u16_ty));
    let c2 = b2.param(ptr_u8, NO_ORIGIN);
    let win2 = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: c2,
            from: ptr_u8,
            to: ptr_arr2_u8,
        },
        ptr_arr2_u8,
        NO_ORIGIN,
    );
    let bytes2 = b2.op(
        e,
        OpKind::Intrinsic {
            name: read_via_copy_sym,
            types: vec![arr2_u8],
            fallback: None,
            args: vec![win2],
            track_caller: CallerLocation::None,
        },
        arr2_u8,
        NO_ORIGIN,
    );
    let res2 = b2.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: bytes2,
            from: arr2_u8,
            to: u16_ty,
        },
        u16_ty,
        NO_ORIGIN,
    );
    b2.terminate(e, RTerm::Return(Some(res2)));
    let f2 = b2.finish();
    let pl2 = crate::lower::fuse::plan_raw(&f2, None, &interns.types, &interns, &speed_opts);

    let clean_bv = crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar;
    let js_u16 = lower_case("read_u16_clean", &f2, &pl2, clean_bv, &clean_heap);
    assert!(
        !js_u16.contains("__rt.read_array")
            && !js_u16.contains(".slice()")
            && !js_u16.contains("=>")
            && !js_u16.contains("$w:"),
        "expected clean u16 window read to fold with zero allocations and zero helper calls:\n{js_u16}"
    );
    assert!(
        js_u16.contains("$v1$$b[$v1$$o] | $v1$$b[$v1$$o + 1] << 8"),
        "expected scalarized direct element reads:\n{js_u16}"
    );

    // Build `u32::from_le_bytes(ptr::read(c as *const [u8; 4]))`
    let mut b4 = FuncBuilder::new(item(121), signature(vec![ptr_u8], U32));
    let c4 = b4.param(ptr_u8, NO_ORIGIN);
    let win4 = b4.op(
        e,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: c4,
            from: ptr_u8,
            to: ptr_arr4_u8,
        },
        ptr_arr4_u8,
        NO_ORIGIN,
    );
    let bytes4 = b4.op(
        e,
        OpKind::Intrinsic {
            name: read_via_copy_sym,
            types: vec![arr4_u8],
            fallback: None,
            args: vec![win4],
            track_caller: CallerLocation::None,
        },
        arr4_u8,
        NO_ORIGIN,
    );
    let res4 = b4.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: bytes4,
            from: arr4_u8,
            to: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b4.terminate(e, RTerm::Return(Some(res4)));
    let f4 = b4.finish();
    let pl4 = crate::lower::fuse::plan_raw(&f4, None, &interns.types, &interns, &speed_opts);

    let js_u32 = lower_case("read_u32_clean", &f4, &pl4, clean_bv, &clean_heap);
    assert!(
        !js_u32.contains("__rt.read_array")
            && !js_u32.contains(".slice()")
            && !js_u32.contains("=>")
            && !js_u32.contains("$w:"),
        "expected clean u32 window read to fold with zero allocations and zero helper calls:\n{js_u32}"
    );
    assert!(
        js_u32.contains("$v1$$b[$v1$$o]")
            && js_u32.contains("$v1$$b[$v1$$o + 1] << 8")
            && js_u32.contains("$v1$$b[$v1$$o + 2] << 16")
            && js_u32.contains("$v1$$b[$v1$$o + 3] << 24"),
        "expected scalarized direct element reads:\n{js_u32}"
    );

    // Negative 1: dirty `raw_byte_derefs` keeps `__rt.read_array` (but post_opt strips `.slice()`).
    let dirty_bv = crate::analysis::byte_views::ByteViewPlan::RawByteDerefs;
    let js_dirty_bv = lower_case("read_u16_dirty_bv", &f2, &pl2, dirty_bv, &clean_heap);
    assert!(
        js_dirty_bv.contains("__rt.read_array") && !js_dirty_bv.contains(".slice()"),
        "dirty byte_views must keep __rt.read_array while stripping redundant .slice():\n{js_dirty_bv}"
    );

    // Clean byte views still inline `read_array` even when `non_rc_raw_alloc_reachable` is true:
    // `_split_init` requires both byte stores/offsets and a wide cast on the same raw allocation,
    // which always marks `ByteViewPlan::RawByteDerefs`.
    let js_dirty_heap = lower_case("read_u16_dirty_heap", &f2, &pl2, clean_bv, &dirty_heap);
    assert!(
        !js_dirty_heap.contains("__rt.read_array") && !js_dirty_heap.contains(".slice()"),
        "clean byte_views with raw-alloc heap should inline read_array:\n{js_dirty_heap}"
    );

    // Un-inlined single-write window local `$t0 = { $b, $o, $w: 2 }` also strips `.slice()`.
    let pl2_uninlined = plan_of(&f2, &[(0, "c")]);
    let js_uninlined = lower_case(
        "read_u16_uninlined",
        &f2,
        &pl2_uninlined,
        dirty_bv,
        &clean_heap,
    );
    assert!(
        js_uninlined.contains("__rt.read_array") && !js_uninlined.contains(".slice()"),
        "un-inlined window local read_array must still strip redundant .slice():\n{js_uninlined}"
    );
}

#[test]
fn direct_plain_store_under_raw_alloc_respects_box_tracking_and_proto_guard() {
    let mut interns = world();
    let fx = interns.intern_str("x");
    let fy = interns.intern_str("y");
    let write_via_move = interns.intern_str("write_via_move");
    let copy_nonoverlapping = interns.intern_str("copy_nonoverlapping");

    let plain_def = DefinitionId {
        crate_id: 12,
        local_hash: 1,
    };
    let tracked_def = DefinitionId {
        crate_id: 12,
        local_hash: 2,
    };
    let plain_adt = TypeId(760);
    let ptr_plain = TypeId(761);
    let arr_plain = TypeId(762);
    let ptr_arr_plain = TypeId(763);
    let tracked_adt = TypeId(764);
    let ptr_tracked = TypeId(765);
    let arr_tracked = TypeId(766);
    let ptr_arr_tracked = TypeId(767);

    let mk_pair = |id: TypeId, def: DefinitionId| {
        let mut d = descriptor(
            id,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: fx,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        field(FieldKey::Name(fx), U32),
                        field(FieldKey::Name(fy), U32),
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
        );
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d
    };
    let mk_arr = |id: TypeId, elem: TypeId| {
        let mut d = descriptor(
            id,
            TypeKind::Array {
                element: elem,
                length: 2,
            },
            16,
        );
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d
    };

    interns.types.insert(mk_pair(plain_adt, plain_def));
    interns
        .types
        .insert(pointer(ptr_plain, plain_adt, PointerForm::Slot, true));
    interns.types.insert(mk_arr(arr_plain, plain_adt));
    interns
        .types
        .insert(pointer(ptr_arr_plain, arr_plain, PointerForm::Slot, true));

    interns.types.insert(mk_pair(tracked_adt, tracked_def));
    interns
        .types
        .insert(pointer(ptr_tracked, tracked_adt, PointerForm::Slot, true));
    interns.types.insert(mk_arr(arr_tracked, tracked_adt));
    interns.types.insert(pointer(
        ptr_arr_tracked,
        arr_tracked,
        PointerForm::Slot,
        true,
    ));

    // Models crates like `regex` / `bytes`: raw alloc is reachable (`typed_heap_enabled == false`),
    // while `HeapPlan::needs_box_tracking` distinguishes untracked ADTs from `boxed_defs`.
    let raw_alloc_heap = crate::analysis::heap::HeapPlan::default()
        .with_string_capacity_observed(false)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
        .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(BTreeSet::from([
            tracked_def,
        ])))
        .with_boxed_non_adt_keys(crate::analysis::heap::TrackedSet::empty())
        .with_observed_zst_fields(crate::analysis::heap::TrackedSet::empty())
        .with_clean_ext();
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let dev_opts = Opts::default();
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let lower_case = |name: &str, interns_ref: &Interns, opts: &Opts, func: &Func, plan: &Plan| {
        let sum = summary(&[]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let js_name = JsName::new(name.to_owned());
        let _plans_25 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: &raw_alloc_heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: interns_ref,
            table: &interns_ref.types,
            opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_25,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(
                &input,
                func,
                plan,
                straight(func),
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower")
            .decl,
        )
    };

    let build_stores =
        |id: u64, elem_ty: TypeId, ptr_ty: TypeId, arr_ty: TypeId, ptr_arr_ty: TypeId| {
            let e = RBlockId(0);
            let mut b = FuncBuilder::new(
                item(id),
                signature(
                    vec![ptr_ty, ptr_ty, USIZE, elem_ty, ptr_arr_ty, arr_ty],
                    UNIT,
                ),
            );
            let p = b.param(ptr_ty, NO_ORIGIN);
            let src = b.param(ptr_ty, NO_ORIGIN);
            let n = b.param(USIZE, NO_ORIGIN);
            let v = b.param(elem_ty, NO_ORIGIN);
            let pa = b.param(ptr_arr_ty, NO_ORIGIN);
            let va = b.param(arr_ty, NO_ORIGIN);
            let dst = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p,
                    r: n,
                    ty: ptr_ty,
                },
                ptr_ty,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: write_via_move,
                    types: vec![elem_ty],
                    fallback: None,
                    args: vec![dst, v],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p, v }, NO_ORIGIN);
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: write_via_move,
                    types: vec![arr_ty],
                    fallback: None,
                    args: vec![pa, va],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: copy_nonoverlapping,
                    types: vec![elem_ty],
                    fallback: None,
                    args: vec![src, p, n],
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(None));
            let f = b.finish();
            let pl = plan_of(
                &f,
                &[
                    (0, "p"),
                    (1, "src"),
                    (2, "n"),
                    (3, "v"),
                    (4, "pa"),
                    (5, "va"),
                ],
            );
            (f, pl)
        };

    // 1. Untracked ADT under `non_rc_raw_alloc_reachable: true` + optimized -> direct stores & plain=true.
    let (f_plain, pl_plain) = build_stores(140, plain_adt, ptr_plain, arr_plain, ptr_arr_plain);
    let js_plain = lower_case(
        "plain_raw_alloc",
        &interns,
        &speed_opts,
        &f_plain,
        &pl_plain,
    );
    assert!(
        !js_plain.contains("__rt._put"),
        "untracked ADT under raw alloc must emit direct stores instead of __rt._put:\n{js_plain}"
    );
    assert!(
        js_plain.contains("p.$b[p.$o + n] = v;") && js_plain.contains("p.$b[p.$o] = v;"),
        "expected direct element assignments for write_via_move and StoreThrough:\n{js_plain}"
    );
    assert!(
        js_plain.contains("__rt.write_array(pa, va, true, true);"),
        "expected write_array to pass plain=true for untracked indirect elements:\n{js_plain}"
    );
    assert!(
        js_plain.contains(
            "__rt.copy_nonoverlapping(p, src, n, ($e) => ({ x: $e.x, y: $e.y }), true);"
        ),
        "expected copy_nonoverlapping to pass plain=true for untracked indirect elements:\n{js_plain}"
    );

    // 2. Tracked ADT (`needs_box_tracking == true`) -> must keep `__rt._put` (not `_put_tracked`) and omit `plain`.
    let (f_tracked, pl_tracked) =
        build_stores(141, tracked_adt, ptr_tracked, arr_tracked, ptr_arr_tracked);
    let js_tracked = lower_case(
        "tracked_raw_alloc",
        &interns,
        &speed_opts,
        &f_tracked,
        &pl_tracked,
    );
    assert!(
        js_tracked.contains("__rt._put(p.$b, p.$o + n, v);")
            && js_tracked.contains("__rt._put(p.$b, p.$o, v);")
            && !js_tracked.contains("_put_tracked"),
        "tracked ADT under raw alloc must keep __rt._put:\n{js_tracked}"
    );
    assert!(
        js_tracked.contains("__rt.write_array(pa, va, true);"),
        "tracked ADT write_array must omit plain=true:\n{js_tracked}"
    );
    assert!(
        js_tracked.contains("__rt.copy_nonoverlapping(p, src, n, ($e) => ({ x: $e.x, y: $e.y }));"),
        "tracked ADT copy_nonoverlapping must omit plain=true:\n{js_tracked}"
    );

    // 3. Unoptimized / dev build keeps `__rt._put` even for untracked ADTs.
    let js_dev = lower_case("plain_dev", &interns, &dev_opts, &f_plain, &pl_plain);
    assert!(
        js_dev.contains("__rt._put("),
        "unoptimized lowering must keep __rt._put:\n{js_dev}"
    );

    // 4. Direct named-field `IndirectDest::Slot { key: SlotKey::Field(..) }` on `write_indirect`
    // still emits `__rt._put` even when `can_direct_plain_store` holds.
    let sum = summary(&[]);
    let raw_alloc_plans = crate::lower::WholeProgramPlans {
        heap: &raw_alloc_heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = super::JsCx::for_test(
        &f_plain,
        &pl_plain,
        &interns.types,
        &interns,
        &speed_opts,
        &sum,
        super::TestLowerConfig {
            plans: &raw_alloc_plans,
            ..super::TestLowerConfig::default()
        },
    );
    let member_stmts = cx
        .write_indirect(
            plain_adt,
            super::ptr::IndirectDest::slot_field(jsast::id("holder"), "field"),
            jsast::id("val"),
        )
        .expect("write_indirect member");
    let member_js: String = member_stmts.iter().map(jsast::stmt_to_string).collect();
    assert!(
        member_js.contains("__rt._put(holder, \"field\", val);"),
        "named-field write_indirect must still use __rt._put:\n{member_js}"
    );

    // 5. `"__proto__"` present in interns disables direct plain store for safety (`static_proto_field`).
    let mut proto_interns = interns.clone();
    proto_interns.intern_str("__proto__");
    let js_proto = lower_case(
        "plain_with_proto",
        &proto_interns,
        &speed_opts,
        &f_plain,
        &pl_plain,
    );
    assert!(
        js_proto.contains("__rt._put(p.$b, p.$o + n, v);")
            && js_proto.contains("__rt._put(p.$b, p.$o, v);"),
        "__proto__ in interns must keep __rt._put:\n{js_proto}"
    );
    assert!(
        js_proto.contains("__rt.write_array(pa, va, true);"),
        "__proto__ in interns must omit plain=true on write_array:\n{js_proto}"
    );
    assert!(
        js_proto.contains("__rt.copy_nonoverlapping(p, src, n, ($e) => ({ x: $e.x, y: $e.y }));"),
        "__proto__ in interns must omit plain=true on copy_nonoverlapping:\n{js_proto}"
    );
}

#[test]
fn deref_through_double_mut_ref_overwrites_pointee_in_place() {
    let mut interns = world();
    let fx = interns.intern_str("x");
    let fy = interns.intern_str("y");

    let pair_adt = TypeId(770);
    let mut_ref_pair = TypeId(771);
    let mut_ref_mut_ref_pair = TypeId(772);

    let mut pair_desc = descriptor(
        pair_adt,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 12,
                local_hash: 9,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: fx,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    field(FieldKey::Name(fx), U32),
                    field(FieldKey::Name(fy), U32),
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = true;
    interns.types.insert(pair_desc);
    // `&mut Pair` is Thin (bare object); `&mut &mut Pair` is a Slot pointing at the `&mut Pair` reference.
    interns
        .types
        .insert(pointer(mut_ref_pair, pair_adt, PointerForm::Thin, false));
    interns.types.insert(pointer(
        mut_ref_mut_ref_pair,
        mut_ref_pair,
        PointerForm::Slot,
        false,
    ));

    let e = RBlockId(0);
    let mut b = FuncBuilder::new(
        item(145),
        signature(vec![mut_ref_mut_ref_pair, pair_adt], UNIT),
    );
    let rr = b.param(mut_ref_mut_ref_pair, NO_ORIGIN);
    let v = b.param(pair_adt, NO_ORIGIN);
    // Inline view `&mut **rr`: `walk_place` produces `JsPlace::Deref(Expr::Index(rr.$b, rr.$o))`.
    let target = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(rr),
            path: vec![Proj::Deref, Proj::Deref],
            mutable: true,
        },
        mut_ref_pair,
        NO_ORIGIN,
    );
    b.effect(e, OpKind::StoreThrough { ptr: target, v }, NO_ORIGIN);
    b.terminate(e, RTerm::Return(None));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "rr"), (1, "v")]);

    let raw_alloc_heap = crate::analysis::heap::HeapPlan::default()
        .with_string_capacity_observed(false)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
        .with_no_boxes()
        .with_observed_zst_fields(crate::analysis::heap::TrackedSet::empty());
    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let sum = summary(&[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let js_name = JsName::new("overwrite_double_ref".to_owned());
    let _plans_26 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        heap: &raw_alloc_heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &speed_opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_26,
        ascii: None,
    };
    let js = jsast::stmt_to_string(
        &function::lower_raw(
            &input,
            &f,
            &pl,
            straight(&f),
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("lower")
        .decl,
    );
    assert!(
        !js.contains("rr.$b[rr.$o] = v"),
        "**rr = v must overwrite the pointee object in place, never rebind the reference slot:\n{js}"
    );
    assert!(
        js.contains(".x = v.x;") && js.contains(".y = v.y;"),
        "expected inlined in-place field overwrites through rr.$b[rr.$o]:\n{js}"
    );
}

#[test]
fn ssa_ptr_to_int_addr_diff_lowers_same_stride_and_rejects_escapes_and_effects() {
    let mut interns = world();
    let raw_u8 = TypeId(910);
    let arr3_u32 = TypeId(911);
    let raw_arr3 = TypeId(912);
    interns.types.insert(descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    ));
    interns.types.insert(descriptor(
        arr3_u32,
        TypeKind::Array {
            element: U32,
            length: 3,
        },
        12,
    ));
    interns.types.insert(descriptor(
        raw_arr3,
        TypeKind::RawPointer {
            pointee: arr3_u32,
            mutable: false,
        },
        4,
    ));
    let transmute_name = interns.intern_str("transmute");
    let wrap_sub_name = interns.intern_str("wrapping_sub");
    let callee_link = interns.intern_str("side_effect");

    // 1. Materialized (non-inline) SSA `v1 = PtrToInt(p1, 1); v2 = PtrToInt(p2, 1); Sub(v1, v2)`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(201), signature(vec![raw_u8, raw_u8], USIZE));
        let p1 = b.param(raw_u8, NO_ORIGIN);
        let p2 = b.param(raw_u8, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p1,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p2,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: v1,
                r: v2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();
        // Force `v1` and `v2` to be non-inline named locals to exercise SSA lowering.
        let mut pl = plan_of(&f, &[(0, "p1"), (1, "p2"), (2, "a1"), (3, "a2"), (4, "d")]);
        pl.inline.clear();
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_u8_mat",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr_diff(p1, p2)") && !js.contains("__rt.addr("),
            "expected __rt.addr_diff(p1, p2) with zero __rt.addr:\n{js}"
        );
        assert!(
            !js.contains("a1") && !js.contains("a2"),
            "deferred PtrToInt locals must not be declared or assigned:\n{js}"
        );
    }

    // 2. Stride == 12 with `usize -> isize` aliases -> `__rt.addr_diff(p1, p2, 12) | 0`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(202), signature(vec![raw_arr3, raw_arr3], ISIZE));
        let p1 = b.param(raw_arr3, NO_ORIGIN);
        let p2 = b.param(raw_arr3, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p1,
                from: raw_arr3,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v1s = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: v1,
                from: USIZE,
                to: ISIZE,
            },
            ISIZE,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p2,
                from: raw_arr3,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v2s = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: v2,
                from: USIZE,
                to: ISIZE,
            },
            ISIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: v1s,
                r: v2s,
                ty: ISIZE,
            },
            ISIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_stride_12_signed",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr_diff($v0, $v1, 12) | 0") && !js.contains("__rt.addr("),
            "expected signed stride-12 __rt.addr_diff(..., 12) | 0 with zero __rt.addr:\n{js}"
        );
    }

    // 3. `transmute` (`ptr.addr()`) + `wrapping_sub` intrinsic -> `__rt.addr_diff(p1, p2)`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(203), signature(vec![raw_u8, raw_u8], USIZE));
        let p1 = b.param(raw_u8, NO_ORIGIN);
        let p2 = b.param(raw_u8, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Intrinsic {
                name: transmute_name,
                types: vec![raw_u8, USIZE],
                args: vec![p1],
                track_caller: CallerLocation::None,
                fallback: None,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Intrinsic {
                name: transmute_name,
                types: vec![raw_u8, USIZE],
                args: vec![p2],
                track_caller: CallerLocation::None,
                fallback: None,
            },
            USIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Intrinsic {
                name: wrap_sub_name,
                types: vec![USIZE],
                args: vec![v1, v2],
                track_caller: CallerLocation::None,
                fallback: None,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_transmute_wrap_sub",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr_diff(") && !js.contains("__rt.addr("),
            "expected transmute + wrapping_sub to lower to __rt.addr_diff:\n{js}"
        );
    }

    // 4. Negative: `v1` has a second non-Sub use -> must keep `__rt.addr` and NOT emit `addr_diff`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(204), signature(vec![raw_u8, raw_u8], USIZE));
        let p1 = b.param(raw_u8, NO_ORIGIN);
        let p2 = b.param(raw_u8, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p1,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p2,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: v1,
                r: v2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let mix = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: diff,
                r: v1,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(mix)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_extra_use",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.addr_diff("),
            "second non-Sub use of v1 must prevent addr_diff:\n{js}"
        );
    }

    // 5. Negative: intervening mutating call between `v1` and `Sub` -> must keep `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(205), signature(vec![raw_u8, raw_u8], USIZE));
        let p1 = b.param(raw_u8, NO_ORIGIN);
        let p2 = b.param(raw_u8, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p1,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let _call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(999),
                    link_name: callee_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p2,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: v1,
                r: v2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_intervening_call",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.addr_diff("),
            "intervening mutating call must prevent deferring PtrToInt into addr_diff:\n{js}"
        );
    }

    // 6. Negative: mismatched element strides (`1` vs `4`) -> must keep `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(206), signature(vec![raw_u8, RAW_I32], USIZE));
        let p1 = b.param(raw_u8, NO_ORIGIN);
        let p2 = b.param(RAW_I32, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p1,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let v2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p2,
                from: RAW_I32,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: v1,
                r: v2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "diff_mismatched_stride",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.addr_diff("),
            "mismatched element strides must NOT emit addr_diff:\n{js}"
        );
    }
}

#[test]
fn ssa_ptr_to_int_align_mask_lowers_multi_use_and_neg_and_rejects_wide_masks_or_shifts() {
    let mut interns = world();
    let callee_link = interns.intern_str("side_effect");

    // 1. Multi-use materialized `v = PtrToInt(p_i32)` across an intervening call, masked by `& 3`
    //    and `& 7` -> emits `ptr_align_mask(p, 4, 7)` ONCE at def(v) with zero `__rt.addr(`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(211), signature(vec![RAW_I32], USIZE));
        let p = b.param(RAW_I32, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: RAW_I32,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let _call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(999),
                    link_name: callee_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            NO_ORIGIN,
        );
        let m3 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let m7 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let r1 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: v,
                r: m3,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let r2 = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: v,
                r: m7,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r1,
                r: r2,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "align_multi_use",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.ptr_align_mask($v0, 4, 7)")
                && js.contains("& 3")
                && !js.contains("& 7")
                && !js.contains("__rt.addr("),
            "multi-use align mask must emit ptr_align_mask($v0, 4, 7) with zero __rt.addr:\n{js}"
        );
    }

    // 2. `align_offset(16)` pattern `(-v) & 15` -> emits `ptr_align_mask(..., 15)` with zero `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(212), signature(vec![RAW_I32], USIZE));
        let p = b.param(RAW_I32, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: RAW_I32,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let neg = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::Neg,
                v,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let m15 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 15,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let res = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: neg,
                r: m15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "align_offset_neg",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.ptr_align_mask($v0, 4, 15)") && !js.contains("__rt.addr("),
            "(-v) & 15 must emit ptr_align_mask(..., 15) with zero __rt.addr:\n{js}"
        );
    }

    // 3. Negative: shift `v >>> 1` (`core::fmt::Arguments` tag bit) MUST keep `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(213), signature(vec![RAW_I32], USIZE));
        let p = b.param(RAW_I32, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: RAW_I32,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let shifted = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: v,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(shifted)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "addr_shift_kept",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.ptr_align_mask("),
            "v >>> 1 must keep __rt.addr:\n{js}"
        );
    }
}

#[test]
fn ssa_ptr_to_int_zero_eq_lowers_materialized_null_and_non_16_const_and_rejects_mixed_uses() {
    let mut interns = world();
    let raw_u8 = TypeId(920);
    interns.types.insert(descriptor(
        raw_u8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    ));
    let callee_link = interns.intern_str("side_effect");

    // 1. Materialized `v = PtrToInt(p_i32)` + `Copy` alias compared against `0` -> `__rt.ptr_is_null(p, 4)`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(221), signature(vec![RAW_I32], BOOL));
        let p = b.param(RAW_I32, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: RAW_I32,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let alias = b.op(e, OpKind::Copy(v), USIZE, NO_ORIGIN);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: alias,
                r: zero,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        let f = b.finish();
        let mut pl = plan_of(&f, &[(0, "p"), (1, "a"), (2, "a2"), (3, "z"), (4, "r")]);
        pl.inline.clear();
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "zero_eq_mat",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.ptr_is_null(p, 4)") && !js.contains("__rt.addr("),
            "materialized null check must lower to __rt.ptr_is_null(p, 4):\n{js}"
        );
    }

    // 2. Materialized `v = PtrToInt(p_u8)` compared against `u32::MAX` -> guarded `ptr_align_mask`
    //    without eager `a = __rt.addr(p, 1)`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(222), signature(vec![raw_u8], BOOL));
        let p = b.param(raw_u8, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let umax = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(u32::MAX),
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: v,
                r: umax,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        let f = b.finish();
        let mut pl = plan_of(&f, &[(0, "p"), (1, "a"), (2, "c"), (3, "r")]);
        pl.inline.clear();
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "dangling_max_eq",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.ptr_align_mask(p, 1, 15) === 15") && !js.contains("a = __rt.addr("),
            "non-16-aligned constant check must use guarded ptr_align_mask without eager addr:\n{js}"
        );
    }

    // 3. Negative: `v` used in BOTH `Eq(v, 0)` and `Shr(v, 1)` -> must keep eager `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(223), signature(vec![raw_u8], USIZE));
        let p = b.param(raw_u8, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let is_zero = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: v,
                r: zero,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        let flag_u = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: is_zero,
                from: BOOL,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let shifted = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: v,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: shifted,
                r: flag_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "mixed_zero_and_shift",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.ptr_is_null("),
            "mixed Eq(v, 0) + Shr(v, 1) must NOT emit ptr_is_null:\n{js}"
        );
    }

    // 4. Negative: intervening call between `PtrToInt` and `Eq(v, 0)` -> must keep eager `__rt.addr`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(224), signature(vec![raw_u8], BOOL));
        let p = b.param(raw_u8, NO_ORIGIN);
        let v = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: p,
                from: raw_u8,
                to: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let _call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(999),
                    link_name: callee_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            NO_ORIGIN,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: v,
                r: zero,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        let f = b.finish();
        let pl = super::super::fuse::plan_raw(&f, None, &interns.types, &interns, &Opts::default());
        let body = body_of(fn_body_kind(), f.sig.clone());
        let js = lower_with(
            &interns,
            "zero_eq_intervening_call",
            &body,
            &f,
            &pl,
            straight(&f),
            LowerWithOpts::default(),
        );
        assert!(
            js.contains("__rt.addr(") && !js.contains("__rt.ptr_is_null("),
            "intervening mutating call must prevent deferring zero-eq into ptr_is_null:\n{js}"
        );
    }
}

#[test]
fn smi_range_demotion_uses_bitor_zero_for_bounded_loops_and_keeps_ushr_for_unbounded() {
    let mut interns = world();
    let slice_u8 = TypeId(930);
    let ref_slice_u8 = TypeId(931);
    interns
        .types
        .insert(descriptor(slice_u8, TypeKind::Slice(U8), 0));
    interns.types.insert(pointer(
        ref_slice_u8,
        slice_u8,
        PointerForm::FatSlice,
        false,
    ));

    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let lower_with_opts = |name: &str, f: &Func, opts: &Opts| -> String {
        let pl = super::super::fuse::plan_raw(f, None, &interns.types, &interns, opts);
        let region = super::super::structure::structure_raw(f, &pl, &interns.types)
            .expect("region")
            .region;
        let js_name = JsName::new(name.to_owned());
        let sum = summary(&[]);
        let body = body_of(fn_body_kind(), f.sig.clone());
        let items = super::host::ItemIndex::new();
        let vtables = super::unsize::VtableIndex::new();
        let _plans_27 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: super::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::default(),
            origin_object: None,
            plans: &_plans_27,
            ascii: None,
        };
        jsast::stmt_to_string(
            &function::lower_raw(
                &input,
                f,
                &pl,
                region,
                crate::lower::LoweringPhase::SizeProbe,
            )
            .expect("lower")
            .decl,
        )
    };

    // 1. Counted loop bounded by slice length (`<= isize::MAX = i32::MAX`):
    //    `i + 1` and `len - i` demote `>>> 0` -> `| 0` under optimization, and stay `>>> 0` unopt.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(231), signature(vec![ref_slice_u8], USIZE));
        let s = b.param(ref_slice_u8, NO_ORIGIN);
        let len = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: ref_slice_u8,
            },
            USIZE,
            NO_ORIGIN,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let hdr = b.block();
        let i_param = b.block_param(hdr, USIZE, NO_ORIGIN);
        let acc_param = b.block_param(hdr, USIZE, NO_ORIGIN);
        let body_blk = b.block();
        let exit = b.block();

        b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![zero, zero])));
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_param,
                r: len,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body_blk),
            },
        );
        let one = b.op(
            body_blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        // `rem = len - i` is proven in `[1, i32::MAX]` by dominating `i < len`.
        let rem = b.op(
            body_blk,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len,
                r: i_param,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        // `next_acc = acc + rem` is UNBOUNDED (can wrap past `2^31`) -> must keep `>>> 0`!
        let next_acc = b.op(
            body_blk,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc_param,
                r: rem,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        // `next_i = i + 1` is proven in `[1, i32::MAX]` by dominating `i < len` -> emits `| 0`!
        let next_i = b.op(
            body_blk,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i_param,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            body_blk,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc_param)));
        let f = b.finish();

        let smi_set = crate::opt::range::nonneg_i31_u32_values(&f, &interns.types, &interns, None);
        assert!(
            smi_set.contains(&next_i),
            "next_i must be proven [0, i32::MAX]"
        );
        assert!(
            smi_set.contains(&rem),
            "len - i under i < len must be proven [0, i32::MAX]"
        );
        assert!(
            !smi_set.contains(&next_acc),
            "unbounded loop accumulator must NOT be proven [0, i32::MAX]"
        );

        let js_opt = lower_with_opts("counted_loop_smi", &f, &speed_opts);
        assert!(
            js_opt.contains("+ 1 | 0"),
            "counted loop step must demote to `| 0` under optimization:\n{js_opt}"
        );
        assert!(
            js_opt.contains("- ") && js_opt.contains(" | 0"),
            "bounded `len - i` must demote to `| 0` under optimization:\n{js_opt}"
        );
        assert!(
            js_opt.contains(">>> 0"),
            "unbounded accumulator must keep `>>> 0`:\n{js_opt}"
        );

        let js_unopt = lower_with_opts("counted_loop_unopt", &f, &Opts::default());
        assert!(
            js_unopt.contains("+ 1 >>> 0"),
            "unoptimized mode must preserve `>>> 0`:\n{js_unopt}"
        );
    }

    // 2. Right-shift `x >> 1` emits bare `x >>> 1` (no `>>> 0`, no redundant `| 0`), while
    //    unbounded `u32` wrapping add/sub/hash/or-high-bit keep `>>> 0`.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(232), signature(vec![U32, U32], U32));
        let x = b.param(U32, NO_ORIGIN);
        let y = b.param(U32, NO_ORIGIN);
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let half = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: x,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let fnv_prime = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 16_777_619,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let hash = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: y,
                r: fnv_prime,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let diff = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: half,
                r: hash,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(diff)));
        let f = b.finish();

        let js = lower_with_opts("shift_and_hash", &f, &speed_opts);
        assert!(
            js.contains("$v0 >>> 1")
                && !js.contains("($v0 >>> 1) | 0")
                && !js.contains("($v0 >>> 1) >>> 0"),
            "x >> 1 must emit bare `>>> 1` with no redundant `| 0` or `>>> 0`:\n{js}"
        );
        assert!(
            js.contains(">>> 0"),
            "unbounded wrapping mul/sub must keep `>>> 0`:\n{js}"
        );
    }

    // 3. `0x7fff_ffff + 1` overflows `i32::MAX` (`0x8000_0000`) -> MUST NOT be in Smi set.
    {
        let e = FuncBuilder::ENTRY;
        let mut b = FuncBuilder::new(item(233), signature(vec![U32], U32));
        let x = b.param(U32, NO_ORIGIN);
        let hi_bit = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x8000_0000,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let ored = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: x,
                r: hi_bit,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(ored)));
        let f = b.finish();
        let smi_set = crate::opt::range::nonneg_i31_u32_values(&f, &interns.types, &interns, None);
        assert!(
            !smi_set.contains(&ored),
            "x | 0x8000_0000 can be >= 2^31 and must NOT be in smi_set"
        );
        let js = lower_with_opts("or_hi_bit", &f, &speed_opts);
        assert!(
            js.contains(">>> 0"),
            "x | 0x8000_0000 must keep `>>> 0`:\n{js}"
        );
    }
}

#[test]
fn bytes_expr_to_i64_pair_peels_seq_array_and_elides_known_u8_masks() {
    let mut interns = world();
    let slice_u8 = TypeId(601);
    let ref_slice_u8 = TypeId(602);
    interns.intern_type(TypeDescriptor {
        id: slice_u8,
        name: None,
        kind: TypeKind::Slice(U8),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: slice_u8,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_slice_u8,
        name: None,
        kind: TypeKind::Reference {
            pointee: slice_u8,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ref_slice_u8,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
            is_freeze: false,
        },
    });

    let e = FuncBuilder::ENTRY;
    let mut b = FuncBuilder::new(item(240), signature(vec![ref_slice_u8], UNIT));
    let _s = b.param(ref_slice_u8, NO_ORIGIN);
    b.terminate(e, RTerm::Return(None));
    let f = b.finish();
    let plan = plan_of(&f, &[(0, "s")]);
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let _plans_1 = crate::lower::WholeProgramPlans {
        byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = super::JsCx::for_test(
        &f,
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

    // `($t0 = s.$b, $t1 = s.$o, [$t0[$t1], $t0[$t1 + 1], ..., $t0[$t1 + 7]])`
    let seq_arr = mires_jsast::jsast::Expr::Seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident("$t0"),
            mires_jsast::ptr::slot_buf(jsast::id("s")),
        ),
        jsast::assign(
            jsast::AssignTarget::ident("$t1"),
            mires_jsast::ptr::slot_off(jsast::id("s")),
        ),
        jsast::array(
            (0..8)
                .map(|i| {
                    let idx = if i == 0 {
                        jsast::id("$t1")
                    } else {
                        jsast::binary(jsast::BinOp::Add, jsast::id("$t1"), jsast::num(i as f64))
                    };
                    jsast::index(jsast::id("$t0"), idx)
                })
                .collect(),
        ),
    ]);
    let mut stmts = Vec::new();
    let (lo, hi) =
        super::i64_pair::bytes_expr_to_i64_pair(&mut cx, &mut stmts, seq_arr).into_pair();
    let stmts_js = jsast::program_to_string(&stmts);
    let lo_js = jsast::expr_to_string(&lo);
    let hi_js = jsast::expr_to_string(&hi);
    assert!(
        stmts_js.contains("$t0 = s.$b;")
            && stmts_js.contains("$t1 = s.$o;")
            && !stmts_js.contains('['),
        "must emit prefix without allocating an 8-element array:\n{stmts_js}"
    );
    assert!(
        !lo_js.contains("& 255") && !hi_js.contains("& 255"),
        "known &[u8] bytes must omit redundant & 255 masks: lo={lo_js}, hi={hi_js}"
    );
}

#[test]
fn parallel_switch_edges_to_same_target_preserve_distinct_args() {
    let interns = world();
    // Shape produced after `collapse_forwarders` on `Ordering::then`:
    //   Switch(scrut: i32) { 0 => merge(b), _ => merge(a) }
    // Both edges jump to `merge` with different block arguments.
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let a = b.param(I32, NO_ORIGIN);
    let other = b.param(I32, NO_ORIGIN);
    let e = FuncBuilder::ENTRY;
    let merge = b.block();
    let res = b.block_param(merge, I32, NO_ORIGIN);
    b.terminate(
        e,
        RTerm::Switch {
            scrut: a,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(merge, vec![other]))],
            default: BlockTarget::new(merge, vec![a]),
        },
    );
    b.terminate(merge, RTerm::Return(Some(res)));
    let func = b.finish();
    let plan =
        super::super::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
    assert!(
        plan.copies.contains_key(&EdgeKey::new(e, 0))
            && plan.copies.contains_key(&EdgeKey::new(e, 1)),
        "both outgoing switch edges must retain their own copy sequences: {:?}",
        plan.copies
    );
    let structured = super::super::structure::structure_raw(&func, &plan, &interns.types)
        .expect("structuring parallel switch edges succeeds");
    let body = body_of(fn_body_kind(), func.sig.clone());
    let js = lower(
        &interns,
        "pick_int",
        &[],
        &body,
        &func,
        &plan,
        structured.region,
    );
    assert!(
        js.contains("if (") || js.contains("switch ("),
        "parallel switch edges with distinct args must not collapse into unconditional jump:\n{js}"
    );
    assert!(
        js.contains("= $v0;") && js.contains("= $v1;"),
        "both $v0 and $v1 assignments must survive:\n{js}"
    );

    // Same invariant for `bool` switches lowered via `Term::Cond`.
    let mut b2 = FuncBuilder::new(item(2), signature(vec![BOOL, I32, I32], I32));
    let cond = b2.param(BOOL, NO_ORIGIN);
    let x = b2.param(I32, NO_ORIGIN);
    let y = b2.param(I32, NO_ORIGIN);
    let e2 = FuncBuilder::ENTRY;
    let m2 = b2.block();
    let r2 = b2.block_param(m2, I32, NO_ORIGIN);
    b2.terminate(
        e2,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(0, BlockTarget::new(m2, vec![y]))],
            default: BlockTarget::new(m2, vec![x]),
        },
    );
    b2.terminate(m2, RTerm::Return(Some(r2)));
    let func2 = b2.finish();
    let plan2 =
        super::super::fuse::plan_raw(&func2, None, &interns.types, &interns, &Opts::default());
    let structured2 = super::super::structure::structure_raw(&func2, &plan2, &interns.types)
        .expect("structuring bool parallel switch edges succeeds");
    let body2 = body_of(fn_body_kind(), func2.sig.clone());
    let js2 = lower(
        &interns,
        "pick_bool",
        &[],
        &body2,
        &func2,
        &plan2,
        structured2.region,
    );
    assert!(
        js2.contains("if (") && js2.contains("= $v1;") && js2.contains("= $v2;"),
        "bool switch with parallel distinct-arg edges must keep both arms:\n{js2}"
    );
}

#[test]
fn same_width_ptr_to_ptr_scalar_ptr_bool_sign_and_fnptr_transmutes_execute_in_node() {
    use mires_object::jir::types::{Niche, SigDescriptor};

    let mut interns = world();
    let e = FuncBuilder::ENTRY;

    let t_i8 = TypeId(600);
    let t_u16 = TypeId(601);
    let t_i16 = TypeId(602);
    let t_u64 = TypeId(603);
    let t_u128 = TypeId(604);
    let t_i128 = TypeId(605);
    let t_raw_u8 = TypeId(606);
    let t_raw_i8 = TypeId(607);
    let t_raw_bool = TypeId(608);
    let t_raw_u16 = TypeId(609);
    let t_raw_i16 = TypeId(610);
    let t_raw_u32 = TypeId(611);
    let t_raw_usize = TypeId(612);
    let t_raw_u64 = TypeId(613);
    let t_raw_i64 = TypeId(614);
    let t_raw_u128 = TypeId(615);
    let t_raw_i128 = TypeId(616);
    let t_raw_char = TypeId(617);
    let t_raw_unit = TypeId(618);
    let t_fn_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![I32],
        output: I32,
        abi: mires_object::jir::types::SigAbi::Rust,
        track_caller: false,
        unwind: true,
    });
    let t_fnptr = TypeId(619);
    let t_raw_fnptr = TypeId(620);
    let t_raw_raw_i32 = TypeId(621);
    let t_raw_raw_u32 = TypeId(622);
    let t_raw_ref_point = TypeId(623);
    let t_raw_raw_point = TypeId(624);
    let t_raw_ref_i32 = TypeId(625);
    let t_slice_u32 = TypeId(626);
    let t_slice_i32 = TypeId(627);
    let t_raw_slice_u32 = TypeId(628);
    let t_raw_slice_i32 = TypeId(629);
    let t_slice_fnptr = TypeId(630);
    let t_slice_usize = TypeId(631);
    let t_raw_slice_fnptr = TypeId(632);
    let t_raw_slice_usize = TypeId(633);
    let t_slice_bool = TypeId(634);
    let t_slice_u8 = TypeId(635);
    let t_raw_slice_bool = TypeId(636);
    let t_raw_slice_u8 = TypeId(637);
    let t_slice_f32 = TypeId(638);
    let t_raw_slice_f32 = TypeId(639);
    let t_enum_i16 = TypeId(640);
    let t_raw_enum_i16 = TypeId(641);
    let t_enum_u8 = TypeId(642);
    let t_raw_enum_u8 = TypeId(643);
    let t_opt_raw_i32 = TypeId(644);
    let t_raw_opt_raw_i32 = TypeId(645);
    let t_arr_u8_4 = TypeId(646);
    let t_arr_usize_2 = TypeId(647);
    let t_arr_fnptr_2 = TypeId(648);
    let t_raw_raw_unit = TypeId(649);
    let t_opt_fnptr = TypeId(650);
    let t_raw_opt_fnptr = TypeId(651);

    interns.intern_type(int(t_i8, true, 8));
    interns.intern_type(int(t_u16, false, 16));
    interns.intern_type(int(t_i16, true, 16));
    interns.intern_type(int(t_u64, false, 64));
    interns.intern_type(int(t_u128, false, 128));
    interns.intern_type(int(t_i128, true, 128));
    interns.intern_type(descriptor(t_fnptr, TypeKind::FnPtr { sig: t_fn_sig }, 4));

    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");
    let v_neg = interns.intern_str("Neg");
    let v_pos = interns.intern_str("Pos");
    let v_zero = interns.intern_str("Zero");
    let v_one = interns.intern_str("One");

    let mut d_enum_i16 = descriptor(
        t_enum_i16,
        TypeKind::Adt {
            def: def(640),
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_neg, vec![], -1, Some(0xffff)),
                    variant(v_pos, vec![], 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W16),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        2,
    );
    d_enum_i16.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W16,
            signed: true,
        });
    interns.intern_type(d_enum_i16);

    let mut d_enum_u8 = descriptor(
        t_enum_u8,
        TypeKind::Adt {
            def: def(642),
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_zero, vec![], 0, Some(0)),
                    variant(v_one, vec![], 1, Some(1)),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    d_enum_u8.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
    interns.intern_type(d_enum_u8);

    let mut d_opt_raw = descriptor(
        t_opt_raw_i32,
        TypeKind::Adt {
            def: def(644),
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_none, vec![], 0, None),
                    variant(v_some, vec![field(FieldKey::Index(0), RAW_I32)], 1, None),
                ]),
                tag_layout: EnumTagLayout::Niche(Niche {
                    untagged_variant: mires_object::jir::types::VariantIdx(1),
                    niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                    niche_start: 0,
                    valid_range: (1, u32::MAX as u128),
                }),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        4,
    );
    d_opt_raw.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(d_opt_raw);
    interns.types.set_specialized_enum_repr(
        t_opt_raw_i32,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );

    let mut d_opt_fn = descriptor(
        t_opt_fnptr,
        TypeKind::Adt {
            def: def(650),
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    variant(v_none, vec![], 0, None),
                    variant(v_some, vec![field(FieldKey::Index(0), t_fnptr)], 1, None),
                ]),
                tag_layout: EnumTagLayout::Niche(Niche {
                    untagged_variant: mires_object::jir::types::VariantIdx(1),
                    niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                    niche_start: 0,
                    valid_range: (1, u32::MAX as u128),
                }),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        4,
    );
    d_opt_fn.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.intern_type(d_opt_fn);
    interns.types.set_specialized_enum_repr(
        t_opt_fnptr,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        },
    );

    let mk_slice = |id: TypeId, elem: TypeId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Slice(elem),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    };
    let mk_arr = |id: TypeId, elem: TypeId, len: u64, elem_sz: u64| {
        let mut d = descriptor(
            id,
            TypeKind::Array {
                element: elem,
                length: len,
            },
            len * elem_sz,
        );
        d.js.is_indirect = true;
        d
    };
    interns.intern_type(mk_slice(t_slice_u32, U32));
    interns.intern_type(mk_slice(t_slice_i32, I32));
    interns.intern_type(mk_slice(t_slice_fnptr, t_fnptr));
    interns.intern_type(mk_slice(t_slice_usize, USIZE));
    interns.intern_type(mk_slice(t_slice_bool, BOOL));
    interns.intern_type(mk_slice(t_slice_u8, U8));
    interns.intern_type(mk_slice(t_slice_f32, F32));
    interns.intern_type(mk_arr(t_arr_u8_4, U8, 4, 1));
    interns.intern_type(mk_arr(t_arr_usize_2, USIZE, 2, 4));
    interns.intern_type(mk_arr(t_arr_fnptr_2, t_fnptr, 2, 4));

    for (id, pt, form) in [
        (t_raw_u8, U8, PointerForm::Slot),
        (t_raw_i8, t_i8, PointerForm::Slot),
        (t_raw_bool, BOOL, PointerForm::Slot),
        (t_raw_u16, t_u16, PointerForm::Slot),
        (t_raw_i16, t_i16, PointerForm::Slot),
        (t_raw_u32, U32, PointerForm::Slot),
        (t_raw_usize, USIZE, PointerForm::Slot),
        (t_raw_u64, t_u64, PointerForm::Slot),
        (t_raw_i64, I64, PointerForm::Slot),
        (t_raw_u128, t_u128, PointerForm::Slot),
        (t_raw_i128, t_i128, PointerForm::Slot),
        (t_raw_char, CHAR, PointerForm::Slot),
        (t_raw_unit, UNIT, PointerForm::Thin),
        (t_raw_fnptr, t_fnptr, PointerForm::Slot),
        (t_raw_raw_i32, RAW_I32, PointerForm::Slot),
        (t_raw_raw_u32, t_raw_u32, PointerForm::Slot),
        (t_raw_ref_point, REF_POINT, PointerForm::Slot),
        (t_raw_raw_point, RAW_POINT, PointerForm::Slot),
        (t_raw_ref_i32, REF_I32, PointerForm::Slot),
        (t_raw_slice_u32, t_slice_u32, PointerForm::FatSlice),
        (t_raw_slice_i32, t_slice_i32, PointerForm::FatSlice),
        (t_raw_slice_fnptr, t_slice_fnptr, PointerForm::FatSlice),
        (t_raw_slice_usize, t_slice_usize, PointerForm::FatSlice),
        (t_raw_slice_bool, t_slice_bool, PointerForm::FatSlice),
        (t_raw_slice_u8, t_slice_u8, PointerForm::FatSlice),
        (t_raw_slice_f32, t_slice_f32, PointerForm::FatSlice),
        (t_raw_enum_i16, t_enum_i16, PointerForm::Slot),
        (t_raw_enum_u8, t_enum_u8, PointerForm::Slot),
        (t_raw_opt_raw_i32, t_opt_raw_i32, PointerForm::Slot),
        (t_raw_raw_unit, t_raw_unit, PointerForm::Slot),
        (t_raw_opt_fnptr, t_opt_fnptr, PointerForm::Slot),
    ] {
        interns.intern_type(pointer(id, pt, form, true));
    }

    let mut next_item = 100u64;
    let mut emit_cast_fn = |name: &str, kind: CastKind, from: TypeId, to: TypeId| -> String {
        next_item += 1;
        let mut b = FuncBuilder::new(item(next_item), signature(vec![from], to));
        let p = b.param(from, NO_ORIGIN);
        let out = b.op(
            e,
            OpKind::Cast {
                kind,
                v: p,
                from,
                to,
            },
            to,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();
        let plan = plan_of(&func, &[(0, "p")]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        lower(&interns, name, &[], &body, &func, &plan, straight(&func))
    };

    let mut js_defs = String::new();
    for (name, kind, from, to) in [
        ("u16_to_i16", CastKind::PtrToPtr, t_raw_u16, t_raw_i16),
        ("i16_to_u16", CastKind::PtrToPtr, t_raw_i16, t_raw_u16),
        ("u32_to_i32", CastKind::PtrToPtr, t_raw_u32, RAW_I32),
        ("i32_to_u32", CastKind::PtrToPtr, RAW_I32, t_raw_u32),
        ("u64_to_i64", CastKind::PtrToPtr, t_raw_u64, t_raw_i64),
        ("i64_to_u64", CastKind::PtrToPtr, t_raw_i64, t_raw_u64),
        ("u128_to_i128", CastKind::PtrToPtr, t_raw_u128, t_raw_i128),
        ("i128_to_u128", CastKind::PtrToPtr, t_raw_i128, t_raw_u128),
        ("u8_to_i8", CastKind::PtrToPtr, t_raw_u8, t_raw_i8),
        ("char_to_i32", CastKind::PtrToPtr, t_raw_char, RAW_I32),
        (
            "enum_i16_to_u16",
            CastKind::PtrToPtr,
            t_raw_enum_i16,
            t_raw_u16,
        ),
        (
            "u16_to_enum_i16",
            CastKind::PtrToPtr,
            t_raw_u16,
            t_raw_enum_i16,
        ),
        ("bool_to_u8", CastKind::PtrToPtr, t_raw_bool, t_raw_u8),
        ("u8_to_bool", CastKind::PtrToPtr, t_raw_u8, t_raw_bool),
        ("i8_to_bool", CastKind::PtrToPtr, t_raw_i8, t_raw_bool),
        ("bool_to_i8", CastKind::PtrToPtr, t_raw_bool, t_raw_i8),
        (
            "bool_to_enum_u8",
            CastKind::PtrToPtr,
            t_raw_bool,
            t_raw_enum_u8,
        ),
        (
            "enum_u8_to_bool",
            CastKind::PtrToPtr,
            t_raw_enum_u8,
            t_raw_bool,
        ),
        ("fn_to_usize", CastKind::PtrToPtr, t_raw_fnptr, t_raw_usize),
        ("usize_to_fn", CastKind::PtrToPtr, t_raw_usize, t_raw_fnptr),
        (
            "raw_i32_to_usize",
            CastKind::PtrToPtr,
            t_raw_raw_i32,
            t_raw_usize,
        ),
        (
            "usize_to_raw_i32",
            CastKind::PtrToPtr,
            t_raw_usize,
            t_raw_raw_i32,
        ),
        (
            "ref_point_to_usize",
            CastKind::PtrToPtr,
            t_raw_ref_point,
            t_raw_usize,
        ),
        (
            "usize_to_ref_point",
            CastKind::PtrToPtr,
            t_raw_usize,
            t_raw_ref_point,
        ),
        (
            "ref_i32_to_usize",
            CastKind::PtrToPtr,
            t_raw_ref_i32,
            t_raw_usize,
        ),
        (
            "ref_point_to_raw_point",
            CastKind::PtrToPtr,
            t_raw_ref_point,
            t_raw_raw_point,
        ),
        (
            "raw_point_to_ref_point",
            CastKind::PtrToPtr,
            t_raw_raw_point,
            t_raw_ref_point,
        ),
        (
            "ref_point_to_raw_unit",
            CastKind::PtrToPtr,
            t_raw_ref_point,
            t_raw_raw_unit,
        ),
        (
            "nested_u32_to_i32",
            CastKind::PtrToPtr,
            t_raw_raw_u32,
            t_raw_raw_i32,
        ),
        (
            "slice_u32_to_i32",
            CastKind::PtrToPtr,
            t_raw_slice_u32,
            t_raw_slice_i32,
        ),
        (
            "slice_fn_to_usize",
            CastKind::PtrToPtr,
            t_raw_slice_fnptr,
            t_raw_slice_usize,
        ),
        (
            "slice_usize_to_fn",
            CastKind::PtrToPtr,
            t_raw_slice_usize,
            t_raw_slice_fnptr,
        ),
        (
            "slice_bool_to_u8",
            CastKind::PtrToPtr,
            t_raw_slice_bool,
            t_raw_slice_u8,
        ),
        (
            "slice_u8_to_bool",
            CastKind::PtrToPtr,
            t_raw_slice_u8,
            t_raw_slice_bool,
        ),
        (
            "slice_f32_to_u32",
            CastKind::PtrToPtr,
            t_raw_slice_f32,
            t_raw_slice_u32,
        ),
        (
            "opt_raw_to_raw",
            CastKind::PtrToPtr,
            t_raw_opt_raw_i32,
            t_raw_raw_i32,
        ),
        (
            "raw_to_opt_raw",
            CastKind::PtrToPtr,
            t_raw_raw_i32,
            t_raw_opt_raw_i32,
        ),
        (
            "opt_fn_to_usize",
            CastKind::PtrToPtr,
            t_raw_opt_fnptr,
            t_raw_usize,
        ),
        (
            "usize_to_opt_fn",
            CastKind::PtrToPtr,
            t_raw_usize,
            t_raw_opt_fnptr,
        ),
        ("tm_usize_to_fn", CastKind::Transmute, USIZE, t_fnptr),
        ("tm_isize_to_fn", CastKind::Transmute, ISIZE, t_fnptr),
        ("tm_fn_to_usize", CastKind::Transmute, t_fnptr, USIZE),
        (
            "tm_unit_ptr_to_fn",
            CastKind::Transmute,
            t_raw_unit,
            t_fnptr,
        ),
        ("tm_bytes4_to_fn", CastKind::Transmute, t_arr_u8_4, t_fnptr),
        (
            "tm_arr_usize_to_fn",
            CastKind::Transmute,
            t_arr_usize_2,
            t_arr_fnptr_2,
        ),
    ] {
        js_defs.push_str(&emit_cast_fn(name, kind, from, to));
    }

    // Also test `RCallee::Indirect` with `has_int_to_ptr = true` vs `false`.
    let build_indirect_call = |item_id: u64, has_int_to_ptr: bool, fn_name: &str| -> String {
        let mut b = FuncBuilder::new(item(item_id), signature(vec![t_fnptr, I32], I32));
        let f = b.param(t_fnptr, NO_ORIGIN);
        let x = b.param(I32, NO_ORIGIN);
        let res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: f,
                    signature: t_fnptr,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        let func = b.finish();
        let plan = plan_of(&func, &[(0, "f"), (1, "x")]);
        let body = body_of(fn_body_kind(), func.sig.clone());
        let opts = Opts::default();
        let js_name = JsName::new(fn_name.to_owned());
        let sum = summary(&[]);
        let plans = crate::lower::WholeProgramPlans {
            has_int_to_ptr,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let out = function::lower_raw(
            &input,
            &func,
            &plan,
            straight(&func),
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("lower indirect call");
        jsast::stmt_to_string(&out.decl)
    };
    let indirect_with_i2p = build_indirect_call(901, true, "call_indirect_i2p");
    let indirect_no_i2p = build_indirect_call(902, false, "call_indirect_clean");
    assert!(
        indirect_with_i2p.contains("__rt.resolve_fn_addr(f)(x)"),
        "expected resolve_fn_addr guard when has_int_to_ptr=true:\n{indirect_with_i2p}"
    );
    assert!(
        !indirect_no_i2p.contains("resolve_fn_addr") && !indirect_no_i2p.contains("resolve_addr"),
        "must not emit resolve_fn_addr on indirect call when has_int_to_ptr=false:\n{indirect_no_i2p}"
    );
    js_defs.push_str(&indirect_with_i2p);

    let script = format!(
        "{shim}\n{js_defs}\n{driver}",
        shim = crate::runtime_shim::SHIM,
        driver = r#"
const assertEq = (a, b, msg) => {
  if (a !== b) throw new Error(`${msg}: expected ${String(b)} (${typeof b}), got ${String(a)} (${typeof a})`);
};

// 1. Integer signedness (u16/i16, u32/i32, u64/i64, u128/i128, u8/i8, char/i32, #[repr(i16)] enum).
{
  const b16 = __rt.box(0xffff);
  const p = u16_to_i16(b16);
  assertEq(p.$b[p.$o], -1, 'u16::MAX -> i16');
  p.$b[p.$o] = -2;
  assertEq(b16.$b[0], 0xfffe, 'write i16(-2) -> u16');
  const back = i16_to_u16(p);
  assertEq(back.$b, b16.$b, 'u16->i16->u16 unwrap');

  const s16 = __rt.box(-1);
  const pu16 = i16_to_u16(s16);
  assertEq(pu16.$b[pu16.$o], 65535, 'i16(-1) -> u16');
  pu16.$b[pu16.$o] = 65530;
  assertEq(s16.$b[0], -6, 'write u16 -> i16');

  const b32 = __rt.box(0xffffffff);
  const pi32 = u32_to_i32(b32);
  assertEq(pi32.$b[pi32.$o], -1, 'u32::MAX -> i32');
  pi32.$b[pi32.$o] = -7;
  assertEq(b32.$b[0], 0xfffffff9, 'write i32 -> u32');

  const ch = __rt.box(0xffffffff);
  assertEq(char_to_i32(ch).$b[0], -1, 'char -> i32');

  const e16 = __rt.box(-1);
  assertEq(enum_i16_to_u16(e16).$b[0], 65535, '#[repr(i16)] -> u16');
  const u16e = __rt.box(65535);
  assertEq(u16_to_enum_i16(u16e).$b[0], -1, 'u16 -> #[repr(i16)]');

  const b64 = __rt.box(18446744073709551615n);
  const pi64 = u64_to_i64(b64);
  assertEq(pi64.$b[pi64.$o], -1n, 'u64::MAX -> i64');
  pi64.$b[pi64.$o] = -5n;
  assertEq(b64.$b[0], 18446744073709551611n, 'write i64 -> u64');

  const s64 = __rt.box(-1n);
  assertEq(i64_to_u64(s64).$b[0], 18446744073709551615n, 'i64(-1n) -> u64');

  const max128 = (1n << 128n) - 1n;
  const b128 = __rt.box(max128);
  const pi128 = u128_to_i128(b128);
  assertEq(pi128.$b[pi128.$o], -1n, 'u128::MAX -> i128');
  pi128.$b[pi128.$o] = -3n;
  assertEq(b128.$b[0], max128 - 2n, 'write i128 -> u128');
  assertEq(i128_to_u128(__rt.box(-1n)).$b[0], max128, 'i128(-1n) -> u128');

  const fldObj = { a: 255 };
  const p8 = u8_to_i8({ $b: fldObj, $o: 'a' });
  assertEq(p8.$b[p8.$o], -1, 'field u8 -> i8');
  p8.$b[p8.$o] = -2;
  assertEq(fldObj.a, 254, 'field write i8 -> u8');
}

// 2. bool <-> u8 and 1-byte #[repr(u8)] enum.
{
  const bb = __rt.box(true);
  const pb = bool_to_u8(bb);
  assertEq(pb.$b[pb.$o], 1, 'true -> u8');
  pb.$b[pb.$o] = 0;
  assertEq(bb.$b[0], false, 'write 0 -> bool');

  const bu = __rt.box(1);
  const pbool = u8_to_bool(bu);
  assertEq(pbool.$b[pbool.$o], true, '1u8 -> bool');
  pbool.$b[pbool.$o] = false;
  assertEq(bu.$b[0], 0, 'write false -> u8');

  const be = __rt.box(true);
  assertEq(bool_to_enum_u8(be).$b[0], 1, 'bool -> #[repr(u8)]');
  const eb = __rt.box(1);
  assertEq(enum_u8_to_bool(eb).$b[0], true, '#[repr(u8)] -> bool');
}

// 3. FnPtr <-> usize (PtrToPtr & Transmute & Indirect call).
{
  function inc10(x) { return x + 10; }
  function mul3(x) { return x * 3; }

  const fSlot = __rt.box(inc10);
  const fAsUsize = fn_to_usize(fSlot);
  const a1 = fAsUsize.$b[fAsUsize.$o];
  assertEq(typeof a1, 'number', 'FnPtr read via *const usize must be number');
  assertEq(a1, __rt.addr(inc10, 1) >>> 0, 'FnPtr read via *const usize matches addr');

  // Read back through *const FnPtr.
  const aSlot = __rt.box(a1);
  const aAsFn = usize_to_fn(aSlot);
  const recovered = aAsFn.$b[aAsFn.$o];
  assertEq(recovered, inc10, 'usize read via *const FnPtr must recover JS function');
  assertEq(recovered(32), 42, 'recovered FnPtr call');

  // Write through *mut usize into FnPtr slot.
  const aMul3 = __rt.addr(mul3, 1) >>> 0;
  fAsUsize.$b[fAsUsize.$o] = aMul3;
  assertEq(fSlot.$b[0], mul3, 'write exposed fn addr via *mut usize updates FnPtr slot');
  assertEq(fSlot.$b[0](7), 21, 'updated FnPtr call');

  // Write FnPtr through *mut FnPtr into usize slot.
  aAsFn.$b[aAsFn.$o] = mul3;
  assertEq(aSlot.$b[0], aMul3, 'write FnPtr via *mut FnPtr stores numeric addr');

  // Direct transmutes & indirect call resolution.
  const tmAddr = tm_fn_to_usize(inc10);
  assertEq(tmAddr, a1, 'transmute fn->usize matches addr');
  const tmFn = tm_usize_to_fn(tmAddr);
  assertEq(tmFn, inc10, 'transmute usize->fn resolves');
  assertEq(tmFn(5), 15, 'transmute usize->fn call');
  assertEq(tm_isize_to_fn(tmAddr | 0), inc10, 'transmute isize->fn resolves');
  assertEq(tm_unit_ptr_to_fn(tmAddr), inc10, 'transmute *const ()(num)->fn resolves');
  assertEq(tm_unit_ptr_to_fn(inc10), inc10, 'transmute *const ()(fn)->fn passes through');
  const bytes4 = [a1 & 255, (a1 >>> 8) & 255, (a1 >>> 16) & 255, (a1 >>> 24) & 255];
  assertEq(tm_bytes4_to_fn(bytes4), inc10, 'transmute [u8; 4]->fn resolves');
  const fnArr = tm_arr_usize_to_fn([a1, aMul3]);
  assertEq(fnArr[0], inc10, '[usize; 2]->[fn; 2] elem 0');
  assertEq(fnArr[1], mul3, '[usize; 2]->[fn; 2] elem 1');
  assertEq(call_indirect_i2p(a1, 11), 21, 'RCallee::Indirect resolves numeric fn addr');
  assertEq(call_indirect_i2p(mul3, 9), 27, 'RCallee::Indirect calls JS function directly');
}

// 4. Thin RawPointer / Reference <-> usize, &Point <-> *const Point, nested *const *const u32 -> *const *const i32.
{
  const x = __rt.box(42);
  const y = __rt.box(99);
  const pBox = __rt.box(x);
  const pAsU = raw_i32_to_usize(pBox);
  const ax = __rt.addr(x, 4) >>> 0;
  const ay = __rt.addr(y, 4) >>> 0;
  assertEq(pAsU.$b[pAsU.$o], ax, '*const i32 read via *const usize');
  pAsU.$b[pAsU.$o] = ay;
  assertEq(pBox.$b[0].$b[pBox.$b[0].$o], 99, 'write ay via *mut usize updates *const i32');
  assertEq(x.$b[0], 42, 'aliasing x must NOT be overwritten');

  const aBox = __rt.box(ax);
  const uAsP = usize_to_raw_i32(aBox);
  const loadedP = uAsP.$b[uAsP.$o];
  assertEq(loadedP.$b[loadedP.$o], 42, 'usize read via *const *const i32 derefs to 42');
  uAsP.$b[uAsP.$o] = y;
  assertEq(aBox.$b[0], ay, 'write *const i32 via *mut *const i32 stores numeric addr');

  // Indirect aggregate reference &Point <-> usize and *const Point.
  const pt = { x: 10, y: 20 };
  const refBox = __rt.box(pt);
  const refAsU = ref_point_to_usize(refBox);
  const apt = __rt.addr(__rt.box(pt), 8) >>> 0;
  assertEq(refAsU.$b[refAsU.$o], apt, '&Point read via *const usize yields numeric addr');

  const ptAddrBox = __rt.box(apt);
  const uAsRefPt = usize_to_ref_point(ptAddrBox);
  assertEq(uAsRefPt.$b[uAsRefPt.$o], pt, 'usize read via *const &Point recovers bare Point object');

  const refAsRaw = ref_point_to_raw_point(refBox);
  const rawPt = refAsRaw.$b[refAsRaw.$o];
  assertEq(rawPt.$b[rawPt.$o], pt, '*const &Point -> *const *const Point boxes to slot');
  const rawBox = __rt.box(rawPt);
  const rawAsRef = raw_point_to_ref_point(rawBox);
  assertEq(rawAsRef.$b[rawAsRef.$o], pt, '*const *const Point -> *const &Point unboxes to bare Point');

  // Direct slot ref &i32 -> usize.
  const ri32Box = __rt.box(x);
  assertEq(ref_i32_to_usize(ri32Box).$b[0], ax, '&i32 read via *const usize');

  // Nested *const (*const u32) -> *const (*const i32).
  const u32Val = __rt.box(0xffffffff);
  const ptrToU32 = __rt.box(u32Val);
  const ptrToI32 = nested_u32_to_i32(ptrToU32);
  const innerI32 = ptrToI32.$b[ptrToI32.$o];
  assertEq(innerI32.$b[innerI32.$o], -1, 'nested *const *const u32 -> *const *const i32 derefs to -1');
}

// 5. Fat slices: [u32]->[i32], [fn]->[usize]->[fn], [bool]<->[u8], [f32]->[u32].
{
  const sU32 = { $b: new Uint32Array([0xffffffff, 7]), $o: 0, $l: 2 };
  const sI32 = slice_u32_to_i32(sU32);
  assertEq(sI32.$l, 2, 'slice [u32]->[i32] len');
  assertEq(sI32.$b[0], -1, 'slice [u32]->[i32] elem 0');
  sI32.$b[1] = -3;
  assertEq(sU32.$b[1], 0xfffffffd, 'slice [u32]->[i32] write');

  function f1(x) { return x + 1; }
  function f2(x) { return x + 2; }
  const sFn = { $b: [f1, f2], $o: 0, $l: 2 };
  const sUs = slice_fn_to_usize(sFn);
  assertEq(sUs.$l, 2, 'slice [fn]->[usize] len');
  assertEq(sUs.$b[0], __rt.addr(f1, 1) >>> 0, 'slice [fn]->[usize] elem 0');
  const sFn2 = slice_usize_to_fn({ $b: [sUs.$b[0], sUs.$b[1]], $o: 0, $l: 2 });
  assertEq(sFn2.$l, 2, 'slice [usize]->[fn] len');
  assertEq(sFn2.$b[1](40), 42, 'slice [usize]->[fn] elem 1 call');

  const sBool = { $b: [true, false], $o: 0, $l: 2 };
  const sByte = slice_bool_to_u8(sBool);
  assertEq(sByte.$l, 2, 'slice [bool]->[u8] len');
  assertEq(sByte.$b[0], 1, 'slice [bool]->[u8] elem 0');
  assertEq(sByte.$b[1], 0, 'slice [bool]->[u8] elem 1');
  const sBool2 = slice_u8_to_bool({ $b: new Uint8Array([0, 1]), $o: 0, $l: 2 });
  assertEq(sBool2.$l, 2, 'slice [u8]->[bool] len');
  assertEq(sBool2.$b[0], false, 'slice [u8]->[bool] elem 0');
  assertEq(sBool2.$b[1], true, 'slice [u8]->[bool] elem 1');

  const sF32 = { $b: new Float32Array([1.0, -2.0]), $o: 0, $l: 2 };
  const sBits = slice_f32_to_u32(sF32);
  assertEq(sBits.$l, 2, 'slice [f32]->[u32] len');
  assertEq(sBits.$b[0], 0x3f800000, 'slice [f32]->[u32] 1.0 bits');
  assertEq(sBits.$b[1], 0xc0000000, 'slice [f32]->[u32] -2.0 bits');
}

// 6. NullNiche Option<*const i32> <-> *const i32, Option<fn()> <-> usize, &Point -> *const (), i8 -> bool -> u8.
{
  const live = __rt.box(77);
  const optNone = __rt.box(null);
  assertEq(opt_raw_to_raw(optNone).$b[0], 0, 'Option::None -> *const i32 (0)');
  const optSome = __rt.box(live);
  assertEq(opt_raw_to_raw(optSome).$b[0], live, 'Option::Some(p) -> *const i32 preserves slot');
  const rawNull = __rt.box(0);
  assertEq(raw_to_opt_raw(rawNull).$b[0], null, '*const i32(0) -> Option::None (null)');
  const rawLive = __rt.box(live);
  assertEq(raw_to_opt_raw(rawLive).$b[0], live, '*const i32(p) -> Option::Some preserves slot');

  function fnOpt(x) { return x + 99; }
  const optFnNone = __rt.box(null);
  assertEq(opt_fn_to_usize(optFnNone).$b[0], 0, 'Option<fn()>::None -> usize (0)');
  const optFnSome = __rt.box(fnOpt);
  const optFnAddr = opt_fn_to_usize(optFnSome).$b[0];
  assertEq(optFnAddr, __rt.addr(fnOpt, 1) >>> 0, 'Option<fn()>::Some -> usize');
  assertEq(usize_to_opt_fn(__rt.box(0)).$b[0], null, 'usize(0) -> Option<fn()>::None');
  assertEq(usize_to_opt_fn(__rt.box(optFnAddr)).$b[0](1), 100, 'usize(addr) -> Option<fn()>::Some calls fn');

  const pt = { x: 5, y: 6 };
  const refPtBox = __rt.box(pt);
  const rawUnit = ref_point_to_raw_unit(refPtBox).$b[0];
  assertEq(rawUnit, pt, '&Point -> *const () produces canonical erased pointer');
  const restoredPt = __rt.thin(rawUnit, 8);
  assertEq(restoredPt.$b[restoredPt.$o], pt, 'erased *const () restores to *const Point via __rt.thin');

  const negI8 = __rt.box(-1);
  const viaBool = bool_to_u8(i8_to_bool(negI8));
  assertEq(viaBool.$b[0], 255, 'i8(-1) -> bool -> u8 preserves raw unsigned byte without unwrapping negative i8');
  assertEq(bool_to_i8(__rt.box(true)).$b[0], 1, 'bool(true) -> i8');
}

console.log('ALL_OK');
"#
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("run node");
    assert!(
        out.status.success(),
        "node test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ALL_OK");
}

#[test]
fn missing_interned_field_and_const_strings_decline_loudly() {
    let mut interns = world();
    let missing = StrId(999_999);
    assert_eq!(
        super::value::key_name(&interns, FieldKey::Name(missing)),
        None,
        "uninterned FieldKey::Name must return None rather than empty string"
    );

    let broken_adt = TypeId(9001);
    let broken_name = interns.intern_str("Broken");
    let mut broken_desc = descriptor(
        broken_adt,
        TypeKind::Adt {
            def: def(9001),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: broken_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(missing),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(missing),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    broken_desc.js.is_indirect = true;
    interns.types.insert(broken_desc);

    let e = RBlockId(0);
    let mut b = FuncBuilder::new(item(9001), signature(vec![U32, U32], broken_adt));
    let a = b.param(U32, NO_ORIGIN);
    let c = b.param(U32, NO_ORIGIN);
    let agg = b.op(
        e,
        OpKind::Aggregate {
            ty: broken_adt,
            variant: 0,
            active_field: None,
            fields: vec![a, c],
        },
        broken_adt,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(agg)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "a"), (1, "c")]);
    let opts = crate::opts::Opts::default();
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let sum = summary(&[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let js_name = JsName::new("broken_field_key".to_owned());
    let _plans_28 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_28,
        ascii: None,
    };
    let err = function::lower_raw(
        &input,
        &f,
        &pl,
        straight(&f),
        crate::lower::LoweringPhase::SizeProbe,
    )
    .err()
    .expect("aggregate with uninterned field name must decline");
    assert!(
        err.to_string().contains("missing interned string"),
        "unexpected decline: {err}"
    );
}

#[test]
fn store_through_unfolded_deref_field_borrow_preserves_object_identity() {
    let mut interns = world();
    let x_name = interns.intern_str("x");
    let y_name = interns.intern_str("y");
    let pair_name = interns.intern_str("StatePair");
    let tup_ty = TypeId(9101);
    let mut tup_desc = descriptor(
        tup_ty,
        TypeKind::Adt {
            def: def(9101),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: pair_name,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(x_name),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(y_name),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    tup_desc.js.is_indirect = true;
    tup_desc.js.needs_clone = true;
    interns.types.insert(tup_desc);

    let state_name = interns.intern_str("state");
    let scan_name = interns.intern_str("Scan");
    let scan_ty = TypeId(9102);
    let mut scan_desc = descriptor(
        scan_ty,
        TypeKind::Adt {
            def: def(9102),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: scan_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(state_name),
                    ty: tup_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    scan_desc.js.is_indirect = true;
    scan_desc.js.needs_clone = true;
    interns.types.insert(scan_desc);

    let ref_scan = TypeId(9103);
    interns
        .types
        .insert(pointer(ref_scan, scan_ty, PointerForm::Thin, false));
    let ref_tup = TypeId(9104);
    interns
        .types
        .insert(pointer(ref_tup, tup_ty, PointerForm::Thin, false));

    let e = RBlockId(0);
    let mut b = FuncBuilder::new(item(9101), signature(vec![ref_scan], U32));
    let p_scan = b.param(ref_scan, NO_ORIGIN);
    let v_state = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(p_scan),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: tup_ty,
                },
            ],
            mutable: true,
        },
        ref_tup,
        NO_ORIGIN,
    );
    let v_old = b.op(e, OpKind::Deref(v_state), tup_ty, NO_ORIGIN);
    let v_old0 = b.op(
        e,
        OpKind::Field {
            base: v_old,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let c1 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let v_inc = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: v_old0,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let c77 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 77,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let v_new = b.op(
        e,
        OpKind::Aggregate {
            ty: tup_ty,
            variant: 0,
            active_field: None,
            fields: vec![v_inc, c77],
        },
        tup_ty,
        NO_ORIGIN,
    );
    // Reborrow `&mut *v_state` unfolds in `pointee_place_inner` to `[Deref, Field(state)]`
    // on `p_scan`; `StoreThrough` must overwrite `p_scan.state` in place instead of rebinding
    // the property and breaking existing aliases to `p_scan.state`.
    let v_reborrow = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(v_state),
            path: vec![Proj::Deref],
            mutable: true,
        },
        ref_tup,
        NO_ORIGIN,
    );
    b.effect(
        e,
        OpKind::StoreThrough {
            ptr: v_reborrow,
            v: v_new,
        },
        NO_ORIGIN,
    );
    let v_after = b.op(e, OpKind::Deref(v_state), tup_ty, NO_ORIGIN);
    let v_out = b.op(
        e,
        OpKind::Field {
            base: v_after,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(e, RTerm::Return(Some(v_out)));
    let f = b.finish();
    let pl = plan_of(&f, &[(0, "scan")]);
    let opts = crate::opts::Opts::default();
    let items = super::host::ItemIndex::new();
    let vtables = super::unsize::VtableIndex::new();
    let sum = summary(&[]);
    let body = body_of(fn_body_kind(), f.sig.clone());
    let js_name = JsName::new("bump_state".to_owned());
    let plans = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: super::host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &sum,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::default(),
        origin_object: None,
        plans: &plans,
        ascii: None,
    };
    let lowered = function::lower_raw(
        &input,
        &f,
        &pl,
        straight(&f),
        crate::lower::LoweringPhase::Final {
            abi: None,
            bigints: None,
        },
    )
    .expect("unfolded deref-field borrow StoreThrough must lower cleanly");
    let js = jsast::stmt_to_string(&lowered.decl);
    let shim = crate::runtime_shim::SHIM;
    let script = format!(
        r#"
const assert = require("assert");
{shim}
{js}
const scan = {{ state: {{ x: 10, y: 20 }} }};
const alias = scan.state;
const out = bump_state(scan);
assert.strictEqual(out, 11);
assert.strictEqual(scan.state, alias, "StoreThrough must preserve state object identity");
assert.strictEqual(alias.x, 11);
assert.strictEqual(alias.y, 77);
"#
    );
    use std::io::Write as _;
    let mut child = std::process::Command::new("node")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("node must spawn");
    child
        .stdin
        .take()
        .expect("stdin piped")
        .write_all(script.as_bytes())
        .expect("write script to node stdin");
    let run = child.wait_with_output().expect("node must run");
    assert!(
        run.status.success(),
        "Node.js execution failed:\nstdout:\n{}\nstderr:\n{}\njs:\n{js}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
}

mod invoke;
