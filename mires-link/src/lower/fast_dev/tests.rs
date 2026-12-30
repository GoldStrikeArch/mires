//! Differential Node execution, source-map, and fail-closed fallback tests for [`super`].

#![expect(
    clippy::too_many_lines,
    reason = "unit tests construct multi-block JIR fixtures inline"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::num::NonZeroU64;
use std::process::{Command, Stdio};

use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemKind, JsName, LinkItem, LinkJir, Linkage};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, Origin, OriginKind, OriginTable, SourceFact};
use mires_object::jir::semantic::{
    AbiSignature, AggregateKind, AssertMessage, BasicBlock, BinaryOp, Body, BodySemantic,
    BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree, Constant, DefinitionId,
    DirectItemRef, DropGlue, FnBody, GlobalReference, HostPayload, InlineHint, ItemId, Local,
    LocalId, LocalRole, Operand, OperandKind, Place, Projection, RawPointerKind, Rvalue, Signature,
    SpreadArgument, StandardOperation, Statement, StatementKind, StaticRef, TerminateReason,
    Terminator, UnaryOp, Unwind,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, FloatWidth, IntFacts,
    IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, SigAbi,
    SigDescriptor, StructMeta, TransparentField, TypeDescriptor, TypeId, TypeKind,
    VariantDescriptor, VariantIdx, WireEnumRepr,
};
use mires_object::opts::{EcmaTarget, MinifyMode, OptimizerConfig, Opts};

use crate::analysis::byte_views::ByteViewPlan;
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex, EMPTY_DROP_GLUE, EMPTY_ITEMS};
use crate::lower::js::unsize::EMPTY_VTABLES;
use crate::lower::{
    lower_item, LowerInput, LoweringPhase, StrWireRepr, WholeProgramPlans, EMPTY_CALL_RETARGETS,
};

use super::{try_lower_fn, FastDevInput, FastDevItem, FastDevOutcome};

const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const CHAR: TypeId = TypeId(3);
const I8: TypeId = TypeId(4);
const I16: TypeId = TypeId(5);
const I32: TypeId = TypeId(6);
const I64: TypeId = TypeId(7);
const ISIZE: TypeId = TypeId(8);
const U8: TypeId = TypeId(9);
const U16: TypeId = TypeId(10);
const U32: TypeId = TypeId(11);
const U64: TypeId = TypeId(12);
const USIZE: TypeId = TypeId(13);
const F32: TypeId = TypeId(14);
const F64: TypeId = TypeId(15);
const STR: TypeId = TypeId(16);
const REF_STR: TypeId = TypeId(17);
const ORDERING: TypeId = TypeId(18);
const OVF_I8: TypeId = TypeId(19);
const OVF_U8: TypeId = TypeId(20);
const OVF_I32: TypeId = TypeId(21);
const OVF_U32: TypeId = TypeId(22);
const OVF_I64: TypeId = TypeId(23);
const OVF_U64: TypeId = TypeId(24);
const POINT: TypeId = TypeId(25);
const PAIR_I32: TypeId = TypeId(26);
const WRAP_I32: TypeId = TypeId(27);
const ARR_I32_4: TypeId = TypeId(28);
const ARR_POINT_2: TypeId = TypeId(29);
const SLICE_I32: TypeId = TypeId(30);
const REF_SLICE_I32: TypeId = TypeId(31);
const REF_MUT_SLICE_I32: TypeId = TypeId(32);
const REF_ARR_I32_4: TypeId = TypeId(33);
const REF_MUT_I32: TypeId = TypeId(34);
const REF_MUT_POINT: TypeId = TypeId(35);
const REF_MUT_U8: TypeId = TypeId(36);
const REF_MUT_I8: TypeId = TypeId(37);
const SLICE_U8: TypeId = TypeId(38);
const REF_SLICE_U8: TypeId = TypeId(39);
const COLOR_TAG: TypeId = TypeId(40);
const SIGN_NUM: TypeId = TypeId(41);
const OPT_I32: TypeId = TypeId(42);
const RES_POINT_U8: TypeId = TypeId(43);
const SINGLE_VAR: TypeId = TypeId(44);
const NEVER: TypeId = TypeId(45);
const TUPLE_STRUCT: TypeId = TypeId(46);
const FNPTR_I32: TypeId = TypeId(47);
const FNDEF_INC: TypeId = TypeId(48);
const BOX_STRUCT: TypeId = TypeId(49);
const LOCATION: TypeId = TypeId(50);

fn dummy_def(id: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 1,
        local_hash: id,
    }
}

fn dummy_item(id: u64) -> ItemId {
    ItemId {
        definition: dummy_def(id),
        instantiation: u128::from(id),
    }
}

fn desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js: JsFacts::plain(id),
    }
}

fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
    let bytes = u64::from(width.bits() / 8);
    let mut d = desc(id, TypeKind::Integer { signed, width }, bytes);
    d.js.shape = JsShape::Int(IntFacts { signed, width });
    d.js.byte_element = width == IntWidth::W8;
    d
}

fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
    let mut d = desc(id, TypeKind::Reference { pointee, mutable }, 4);
    d.js.shape = JsShape::Pointer(form);
    d
}

fn fd(key: FieldKey, ty: TypeId) -> FieldDescriptor {
    FieldDescriptor { key, ty, offset: 0 }
}

fn vd(name: StrId, fields: Vec<FieldDescriptor>, logical_discr: i128) -> VariantDescriptor {
    VariantDescriptor {
        name,
        fields: IndexVec::from(fields),
        logical_discr,
    }
}

fn build_world() -> Interns {
    let mut interns = Interns::default();

    let mut u = desc(UNIT, TypeKind::Tuple(Vec::new()), 0);
    u.layout = LayoutFacts::sized(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(u);

    interns.types.insert(desc(BOOL, TypeKind::Bool, 1));
    interns.types.insert(desc(CHAR, TypeKind::Char, 4));
    interns.types.insert(int_desc(I8, true, IntWidth::W8));
    interns.types.insert(int_desc(I16, true, IntWidth::W16));
    interns.types.insert(int_desc(I32, true, IntWidth::W32));
    interns.types.insert(int_desc(I64, true, IntWidth::W64));
    interns.types.insert(int_desc(ISIZE, true, IntWidth::W32));
    interns.types.insert(int_desc(U8, false, IntWidth::W8));
    interns.types.insert(int_desc(U16, false, IntWidth::W16));
    interns.types.insert(int_desc(U32, false, IntWidth::W32));
    interns.types.insert(int_desc(U64, false, IntWidth::W64));
    interns.types.insert(int_desc(USIZE, false, IntWidth::W32));
    interns
        .types
        .insert(desc(F32, TypeKind::Float(FloatWidth::F32), 4));
    interns
        .types
        .insert(desc(F64, TypeKind::Float(FloatWidth::F64), 8));

    let mut nev = desc(NEVER, TypeKind::Never, 0);
    nev.layout = LayoutFacts::sized(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(nev);

    let mut str_d = desc(STR, TypeKind::Str, 0);
    str_d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(str_d);
    interns
        .types
        .insert(ref_desc(REF_STR, STR, false, PointerForm::Thin));

    // Ordering (Number repr i8: Less=-1, Equal=0, Greater=1)
    let s_less = interns.intern_str("Less");
    let s_eq = interns.intern_str("Equal");
    let s_gt = interns.intern_str("Greater");
    let s_ord = interns.intern_str("core::cmp::Ordering");
    let mut ord = desc(
        ORDERING,
        TypeKind::Adt {
            def: dummy_def(100),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_less, vec![], -1),
                    vd(s_eq, vec![], 0),
                    vd(s_gt, vec![], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    ord.name = Some(s_ord);
    ord.js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: true,
    });
    interns.types.insert(ord);

    // Overflow tuples (T, bool)
    for (id, elem) in [
        (OVF_I8, I8),
        (OVF_U8, U8),
        (OVF_I32, I32),
        (OVF_U32, U32),
        (OVF_I64, I64),
        (OVF_U64, U64),
    ] {
        let mut t = desc(id, TypeKind::Tuple(vec![elem, BOOL]), 8);
        t.js.is_indirect = true;
        t.js.needs_clone = true;
        t.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            fd(FieldKey::Index(0), elem),
            fd(FieldKey::Index(1), BOOL),
        ]));
        interns.types.insert(t);
    }

    // Struct Point { x: i32, y: i32 }
    let sx = interns.intern_str("x");
    let sy = interns.intern_str("y");
    let spoint = interns.intern_str("Point");
    let pfields = vec![fd(FieldKey::Name(sx), I32), fd(FieldKey::Name(sy), I32)];
    let mut point = desc(
        POINT,
        TypeKind::Adt {
            def: dummy_def(101),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: spoint,
                fields: IndexVec::from(pfields),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    point.name = Some(spoint);
    point.js.is_indirect = true;
    point.js.needs_clone = true;
    interns.types.insert(point);

    // Nested struct BoxStruct { p: Point, tag: u8 }
    let sp = interns.intern_str("p");
    let stag = interns.intern_str("tag");
    let sbox = interns.intern_str("BoxStruct");
    let bfields = vec![fd(FieldKey::Name(sp), POINT), fd(FieldKey::Name(stag), U8)];
    let mut bstruct = desc(
        BOX_STRUCT,
        TypeKind::Adt {
            def: dummy_def(102),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sbox,
                fields: IndexVec::from(bfields),
                meta: StructMeta::default(),
            },
        },
        12,
    );
    bstruct.name = Some(sbox);
    bstruct.js.is_indirect = true;
    bstruct.js.needs_clone = true;
    interns.types.insert(bstruct);

    // Tuple (i32, i32)
    let mut pair = desc(PAIR_I32, TypeKind::Tuple(vec![I32, I32]), 8);
    pair.js.is_indirect = true;
    pair.js.needs_clone = true;
    pair.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
        fd(FieldKey::Index(0), I32),
        fd(FieldKey::Index(1), I32),
    ]));
    interns.types.insert(pair);

    // Tuple struct TupleStruct(_0: i32, _1: bool)
    let s0 = interns.intern_str("_0");
    let s1 = interns.intern_str("_1");
    let sts = interns.intern_str("TupleStruct");
    let ts_fields = vec![fd(FieldKey::Name(s0), I32), fd(FieldKey::Name(s1), BOOL)];
    let mut tstruct = desc(
        TUPLE_STRUCT,
        TypeKind::Adt {
            def: dummy_def(103),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sts,
                fields: IndexVec::from(ts_fields),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    tstruct.name = Some(sts);
    tstruct.js.is_indirect = true;
    tstruct.js.needs_clone = true;
    interns.types.insert(tstruct);

    // Transparent newtype WrapI32(i32)
    let swrap = interns.intern_str("WrapI32");
    let wfields = vec![fd(FieldKey::Transparent, I32)];
    let mut wrap = desc(
        WRAP_I32,
        TypeKind::Adt {
            def: dummy_def(104),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: swrap,
                fields: IndexVec::from(wfields),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    wrap.name = Some(swrap);
    wrap.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: I32,
    });
    wrap.js.peeled = I32;
    wrap.js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.types.insert(wrap);

    // Arrays
    let mut arr4 = desc(
        ARR_I32_4,
        TypeKind::Array {
            element: I32,
            length: 4,
        },
        16,
    );
    arr4.js.is_indirect = true;
    arr4.js.needs_clone = true;
    interns.types.insert(arr4);

    let mut arr_p2 = desc(
        ARR_POINT_2,
        TypeKind::Array {
            element: POINT,
            length: 2,
        },
        16,
    );
    arr_p2.js.is_indirect = true;
    arr_p2.js.needs_clone = true;
    interns.types.insert(arr_p2);

    // Slices & Refs
    let mut sl_i32 = desc(SLICE_I32, TypeKind::Slice(I32), 0);
    sl_i32.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap());
    sl_i32.js.is_indirect = true;
    interns.types.insert(sl_i32);

    let mut sl_u8 = desc(SLICE_U8, TypeKind::Slice(U8), 0);
    sl_u8.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    sl_u8.js.is_indirect = true;
    interns.types.insert(sl_u8);

    interns.types.insert(ref_desc(
        REF_SLICE_I32,
        SLICE_I32,
        false,
        PointerForm::FatSlice,
    ));
    interns.types.insert(ref_desc(
        REF_MUT_SLICE_I32,
        SLICE_I32,
        true,
        PointerForm::FatSlice,
    ));
    interns.types.insert(ref_desc(
        REF_SLICE_U8,
        SLICE_U8,
        false,
        PointerForm::FatSlice,
    ));
    interns
        .types
        .insert(ref_desc(REF_ARR_I32_4, ARR_I32_4, false, PointerForm::Thin));
    interns
        .types
        .insert(ref_desc(REF_MUT_I32, I32, true, PointerForm::Slot));
    interns
        .types
        .insert(ref_desc(REF_MUT_POINT, POINT, true, PointerForm::Thin));
    interns
        .types
        .insert(ref_desc(REF_MUT_U8, U8, true, PointerForm::Slot));
    interns
        .types
        .insert(ref_desc(REF_MUT_I8, I8, true, PointerForm::Slot));

    // Fieldless Tag enum Color { Red, Green, Blue }
    let s_red = interns.intern_str("Red");
    let s_green = interns.intern_str("Green");
    let s_blue = interns.intern_str("Blue");
    let s_color = interns.intern_str("Color");
    let mut color = desc(
        COLOR_TAG,
        TypeKind::Adt {
            def: dummy_def(105),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_red, vec![], 0),
                    vd(s_green, vec![], 1),
                    vd(s_blue, vec![], 2),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    color.name = Some(s_color);
    color.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
    interns.types.insert(color);

    // Number enum Sign { Neg = -1, Zero = 0, Pos = 1 }
    let s_neg = interns.intern_str("Neg");
    let s_zero = interns.intern_str("Zero");
    let s_pos = interns.intern_str("Pos");
    let s_sign = interns.intern_str("Sign");
    let mut sign = desc(
        SIGN_NUM,
        TypeKind::Adt {
            def: dummy_def(106),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_neg, vec![], -1),
                    vd(s_zero, vec![], 0),
                    vd(s_pos, vec![], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    sign.name = Some(s_sign);
    sign.js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: true,
    });
    interns.types.insert(sign);

    // Payload Tag enum Option<i32> { None, Some(_0: i32) }
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_opt = interns.intern_str("Option");
    let mut opt = desc(
        OPT_I32,
        TypeKind::Adt {
            def: dummy_def(107),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_none, vec![], 0),
                    vd(s_some, vec![fd(FieldKey::Name(s0), I32)], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    opt.name = Some(s_opt);
    opt.js.is_indirect = true;
    opt.js.needs_clone = true;
    opt.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt);

    // Payload Tag enum Result<Point, u8> { Ok(_0: Point), Err(_0: u8) }
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_res = interns.intern_str("Result");
    let mut res = desc(
        RES_POINT_U8,
        TypeKind::Adt {
            def: dummy_def(108),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_ok, vec![fd(FieldKey::Name(s0), POINT)], 0),
                    vd(s_err, vec![fd(FieldKey::Name(s0), U8)], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        12,
    );
    res.name = Some(s_res);
    res.js.is_indirect = true;
    res.js.needs_clone = true;
    res.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res);

    // Single-inhabited-variant enum Result<i32, !>
    let s_single = interns.intern_str("SingleVar");
    let mut single = desc(
        SINGLE_VAR,
        TypeKind::Adt {
            def: dummy_def(109),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_ok, vec![fd(FieldKey::Name(s0), I32)], 0),
                    vd(s_err, vec![fd(FieldKey::Name(s0), NEVER)], 1),
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        4,
    );
    single.name = Some(s_single);
    single.js.is_indirect = true;
    single.js.needs_clone = true;
    single.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(single);

    // FnPtr fn(i32) -> i32 and FnDef inc
    let sig_id = interns.intern_sig(SigDescriptor {
        inputs: vec![I32],
        output: I32,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns
        .types
        .insert(desc(FNPTR_I32, TypeKind::FnPtr { sig: sig_id }, 4));
    let inc_name = interns.intern_str("helper_inc");
    let mut fndef = desc(
        FNDEF_INC,
        TypeKind::FnDef {
            def: dummy_def(110),
            sig: sig_id,
            instance: Some(DirectItemRef {
                item: dummy_item(110),
                link_name: inc_name,
            }),
        },
        0,
    );
    fndef.layout = LayoutFacts::sized(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(fndef);

    // Location { file: &str, line: u32, col: u32 }
    let s_loc = interns.intern_str("core::panic::Location");
    let s_loc_short = interns.intern_str("Location");
    let s_file = interns.intern_str("file");
    let s_line = interns.intern_str("line");
    let s_col = interns.intern_str("col");
    let loc_fields = vec![
        fd(FieldKey::Name(s_file), REF_STR),
        fd(FieldKey::Name(s_line), U32),
        fd(FieldKey::Name(s_col), U32),
    ];
    let mut loc = desc(
        LOCATION,
        TypeKind::Adt {
            def: dummy_def(111),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_loc_short,
                fields: IndexVec::from(loc_fields),
                meta: StructMeta::default(),
            },
        },
        16,
    );
    loc.name = Some(s_loc);
    loc.js.is_indirect = true;
    interns.types.insert(loc);

    interns
}

fn dev_opts() -> Opts {
    Opts::default()
}

fn pl(local: u32, ty: TypeId) -> Place {
    Place {
        local: LocalId(local),
        projection: Vec::new(),
        ty,
    }
}

fn pl_proj(local: u32, projection: Vec<Projection>, ty: TypeId) -> Place {
    Place {
        local: LocalId(local),
        projection,
        ty,
    }
}

fn op_copy(local: u32, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Copy(pl(local, ty)),
    }
}

fn op_move(local: u32, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Move(pl(local, ty)),
    }
}

fn op_scalar(bits: u128, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Constant(Constant::Scalar {
            bits,
            width: IntWidth::W64,
        }),
    }
}

fn op_zst(ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Constant(Constant::ZeroSized),
    }
}

fn stmt_assign(destination: Place, value: Rvalue) -> Statement {
    Statement {
        kind: StatementKind::Assign { destination, value },
    }
}

fn make_fn(
    args: Vec<TypeId>,
    result: TypeId,
    temps: Vec<TypeId>,
    blocks: Vec<BasicBlock>,
) -> FnBody {
    let mut locals = vec![Local {
        role: LocalRole::Return,
        ty: result,
    }];
    for &ty in &args {
        locals.push(Local {
            role: LocalRole::Argument,
            ty,
        });
    }
    for ty in temps {
        locals.push(Local {
            role: LocalRole::Temporary,
            ty,
        });
    }
    FnBody {
        item: dummy_item(1),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: args.clone(),
            result,
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(blocks),
    }
}

struct FastDevDiffOpts<'a> {
    origins: Option<&'a OriginTable>,
    str_repr: StrWireRepr,
    track_panic_unwind: bool,
    deps: Vec<JsName>,
    items: &'a ItemIndex,
    drop_glue: &'a DropGlueIndex,
}

impl Default for FastDevDiffOpts<'_> {
    fn default() -> Self {
        Self {
            origins: None,
            str_repr: StrWireRepr::Bytes,
            track_panic_unwind: false,
            deps: Vec::new(),
            items: EMPTY_ITEMS,
            drop_glue: EMPTY_DROP_GLUE,
        }
    }
}

fn run_both(
    name: &str,
    fn_body: &FnBody,
    interns: &Interns,
    origins: Option<&OriginTable>,
    opts: &Opts,
    fat_str: bool,
    deps: Vec<JsName>,
) -> (FastDevItem, String) {
    run_both_ex(
        name,
        fn_body,
        interns,
        opts,
        FastDevDiffOpts {
            origins,
            str_repr: StrWireRepr::from_fat(fat_str),
            deps,
            ..FastDevDiffOpts::default()
        },
    )
}

fn run_both_ex(
    name: &str,
    fn_body: &FnBody,
    interns: &Interns,
    opts: &Opts,
    diff: FastDevDiffOpts<'_>,
) -> (FastDevItem, String) {
    let FastDevDiffOpts {
        origins,
        str_repr,
        track_panic_unwind,
        deps,
        items,
        drop_glue,
    } = diff;
    let js_name = JsName::new(name.to_owned());
    let mut summary = ItemSummary::synthetic_available(js_name.clone(), Some(fn_body.item));
    summary.deps = deps;
    let mut link_table = BTreeMap::new();
    link_table.insert(
        js_name.clone(),
        LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::Internal,
            debug_path: format!("crate::{name}"),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::SummaryOnly {
                summary: std::sync::Arc::new(summary.clone()),
                linked_interns: None,
            },
        },
    );

    let fast = match try_lower_fn(&FastDevInput {
        name: &js_name,
        body: fn_body,
        interns,
        origins,
        table: &interns.types,
        items,
        drop_glue,
        opts,
        str_repr,
        track_panic_unwind,
        link_table: &link_table,
    }) {
        FastDevOutcome::Emitted(item) => item,
        FastDevOutcome::Fallback => panic!("expected fast_dev to emit `{name}`, got Fallback"),
    };
    assert!(fast.zombies.is_empty(), "fast_dev must not emit zombies");
    assert!(
        fast.bigints.is_empty(),
        "fast_dev must not emit ES2018 hoisted bigints"
    );
    assert!(
        !fast.refs.contains(name),
        "fast_dev refs must exclude self `{name}`"
    );
    for r in &fast.refs {
        assert!(
            fast.js.contains(r.as_str()),
            "fast_dev recorded spurious ref `{}` not present in JS:\n{}",
            r.as_str(),
            fast.js
        );
    }

    let body = Body::Function(fn_body.clone());
    let plans = WholeProgramPlans {
        items,
        drop_glue,
        vtables: &EMPTY_VTABLES,
        byte_views: ByteViewPlan::RawByteDerefs,
        track_panic_unwind,
        ..WholeProgramPlans::default()
    };
    let mut lowered = lower_item(
        &LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins,
            origin_object: None,
            interns,
            table: &interns.types,
            opts,
            plans: &plans,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr,
            ascii: None,
        },
        LoweringPhase::Final {
            abi: None,
            bigints: None,
        },
    )
    .expect("full lower_item must succeed");
    if str_repr.is_bytes() {
        let _ = crate::lower::bstr::rewrite(&mut lowered.decl, opts);
    }
    let mut ref_prefix = String::new();
    for (const_name, expr) in &lowered.hoisted_consts {
        let decl = jsast::const_(const_name.as_str(), expr.clone());
        let (cjs, _) = jsast::render_item_mapped(
            &decl,
            ItemKind::Const,
            const_name.as_str(),
            None,
            &[],
            false,
            opts,
        );
        ref_prefix.push_str(&cjs);
    }
    let (mut ref_js, _) = jsast::render_item_mapped(
        &lowered.decl,
        ItemKind::Fn,
        &format!("crate::{name}"),
        lowered.loc,
        &lowered.names,
        opts.comments(),
        opts,
    );
    if !ref_prefix.is_empty() {
        ref_prefix.push_str(&ref_js);
        ref_js = ref_prefix;
    }
    (fast, ref_js)
}

fn run_node_diff(name: &str, fast_js: &str, ref_js: &str, prelude: &str, harness: &str) {
    let i64_helpers = crate::lower::js::i64_pair::helper_preamble_js();
    let script = format!(
        r#"
{shim}
{i64_helpers}
{prelude}
const fast_fn = (() => {{
{fast_js}
return {name};
}})();
const ref_fn = (() => {{
{ref_js}
return {name};
}})();
function deepEq(a, b) {{
  if (Object.is(a, b)) return true;
  if (typeof a === 'number' && typeof b === 'number' && Number.isNaN(a) && Number.isNaN(b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const ka = Object.keys(a), kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (const k of ka) {{
    if (!Object.prototype.hasOwnProperty.call(b, k)) return false;
    if (!deepEq(a[k], b[k])) return false;
  }}
  return true;
}}
function check(...args) {{
  const fa = structuredClone(args);
  const ra = structuredClone(args);
  const fr = fast_fn(...fa);
  const rr = ref_fn(...ra);
  if (!deepEq(fr, rr)) {{
    throw new Error(`return mismatch for args=${{JSON.stringify(args, (_, v) => typeof v === 'bigint' ? v.toString() + 'n' : v)}}: fast=${{fr}} ref=${{rr}}`);
  }}
  if (!deepEq(fa, ra)) {{
    throw new Error(`mutated-arg mismatch: fast=${{JSON.stringify(fa)}} ref=${{JSON.stringify(ra)}}`);
  }}
}}
{harness}
"#,
        shim = crate::runtime_shim::SHIM,
    );
    let mut child = Command::new("node")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("node must spawn for differential test");
    child
        .stdin
        .take()
        .expect("piped stdin must exist")
        .write_all(script.as_bytes())
        .expect("must write differential test script to node stdin");
    let out = child
        .wait_with_output()
        .expect("node must execute differential test");
    assert!(
        out.status.success(),
        "Node differential test failed for `{name}`:\n--- FAST JS ---\n{fast_js}\n--- REF JS ---\n{ref_js}\n--- STDERR ---\n{}",
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn diff_single_block_scalars_and_wrapping_ops() {
    let interns = build_world();
    let opts = dev_opts();

    // Test every integer width with wrapping add/sub/mul/div/rem/bitops/shifts/neg/not/cmp/casts.
    let int_tys = [I8, I16, I32, ISIZE, U8, U16, U32, USIZE, I64, U64];
    for (idx, &ty) in int_tys.iter().enumerate() {
        let is_64 = matches!(ty, I64 | U64);
        let is_signed = matches!(ty, I8 | I16 | I32 | ISIZE | I64);
        let ops = [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Rem,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::Shl,
            BinaryOp::Shr,
        ];
        for (oi, &bop) in ops.iter().enumerate() {
            let rhs_ty = if matches!(bop, BinaryOp::Shl | BinaryOp::Shr) {
                U32
            } else {
                ty
            };
            let body = make_fn(
                vec![ty, rhs_ty],
                ty,
                vec![],
                vec![BasicBlock {
                    cleanup: false,
                    statements: vec![stmt_assign(
                        pl(0, ty),
                        Rvalue::Binary {
                            op: bop,
                            left: op_copy(1, ty),
                            right: op_copy(2, rhs_ty),
                        },
                    )],
                    terminator: Terminator::Return,
                }],
            );
            let fname = format!("int_op_{idx}_{oi}");
            let (fast, ref_js) = run_both(&fname, &body, &interns, None, &opts, false, vec![]);
            assert!(
                !fast.js.contains("while (true)") && !fast.js.contains("$bb"),
                "single-block `{fname}` must emit straight-line JS without trampoline:\n{}",
                fast.js
            );
            let harness = if matches!(bop, BinaryOp::Shl | BinaryOp::Shr) {
                if is_64 {
                    if is_signed {
                        "for (const a of [0n, 1n, -1n, 0x7fffffffffffffffn, -0x8000000000000000n, 123456789012345n]) for (const s of [0, 1, 7, 31, 63, 64, 65]) check(a, s);"
                    } else {
                        "for (const a of [0n, 1n, 0xffffffffffffffffn, 0x8000000000000000n, 123456789012345n]) for (const s of [0, 1, 7, 31, 63, 64, 65]) check(a, s);"
                    }
                } else if is_signed {
                    "for (const a of [0, 1, -1, 42, -42, 127, -128]) for (const s of [0, 1, 3, 7, 8, 15, 31, 33]) check(a, s);"
                } else {
                    "for (const a of [0, 1, 42, 127, 128, 255]) for (const s of [0, 1, 3, 7, 8, 15, 31, 33]) check(a, s);"
                }
            } else if is_64 {
                if is_signed {
                    "for (const a of [0n, 1n, -1n, 7n, -7n, 0x7fffffffffffffffn, -0x8000000000000000n]) for (const b of [1n, -1n, 2n, -3n, 0x100000000n]) { if (a === -0x8000000000000000n && b === -1n) continue; check(a, b); }"
                } else {
                    "for (const a of [0n, 1n, 7n, 0xffffffffffffffffn, 0x8000000000000000n]) for (const b of [1n, 2n, 3n, 0x100000001n]) check(a, b);"
                }
            } else if is_signed {
                "for (const a of [0, 1, -1, 7, -7, 127, -128]) for (const b of [1, -1, 2, -3, 127]) { if (a === -128 && b === -1) continue; check(a, b); }"
            } else {
                "for (const a of [0, 1, 7, 128, 255]) for (const b of [1, 2, 3, 255]) check(a, b);"
            };
            run_node_diff(&fname, &fast.js, &ref_js, "", harness);
        }
    }

    // 32-bit Math.imul wrapping edge cases (u32::MAX * u32::MAX, 0x10001 * 0x10001)
    let mul_u32 = make_fn(
        vec![U32, U32],
        U32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, U32),
                Rvalue::Binary {
                    op: BinaryOp::Mul,
                    left: op_copy(1, U32),
                    right: op_copy(2, U32),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("mul_u32", &mul_u32, &interns, None, &opts, false, vec![]);
    assert!(fast.refs.contains("Math"));
    run_node_diff(
        "mul_u32",
        &fast.js,
        &ref_js,
        "",
        "check(0xffffffff, 0xffffffff); check(0x10001, 0x10001); check(0x80000001, 3);",
    );

    // Three-way Cmp returning Ordering + IntToInt casts (bool -> i64, i64 -> u8, i8 -> u32)
    let cmp_body = make_fn(
        vec![I32, I32],
        ORDERING,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, ORDERING),
                Rvalue::Binary {
                    op: BinaryOp::Cmp,
                    left: op_copy(1, I32),
                    right: op_copy(2, I32),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("cmp_i32", &cmp_body, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "cmp_i32",
        &fast.js,
        &ref_js,
        "",
        "check(-5, 5); check(5, 5); check(10, -1);",
    );

    let cast_body = make_fn(
        vec![I64, BOOL],
        I32,
        vec![I64, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, I64),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(2, BOOL),
                        result: I64,
                    },
                ),
                stmt_assign(
                    pl(4, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(1, I64),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(4, I32),
                        right: op_copy(4, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("casts", &cast_body, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "casts",
        &fast.js,
        &ref_js,
        "",
        "check(0x1_0000_0001n, true); check(-1n, false); check(0x7fffffffn, true);",
    );
}

#[test]
fn diff_checked_overflow_ops() {
    let interns = build_world();
    let opts = dev_opts();

    for (ty, ovf_ty, tag, harness) in [
        (
            I8,
            OVF_I8,
            "i8",
            "for (const a of [-128, -1, 0, 1, 100, 127]) for (const b of [-128, -1, 0, 1, 2, 127]) check(a, b);",
        ),
        (
            U8,
            OVF_U8,
            "u8",
            "for (const a of [0, 1, 16, 200, 255]) for (const b of [0, 1, 2, 16, 255]) check(a, b);",
        ),
        (
            I32,
            OVF_I32,
            "i32",
            "for (const a of [-2147483648, -1, 0, 1, 65536, 2147483647]) for (const b of [-2147483648, -1, 0, 1, 2, 65536, 2147483647]) check(a, b);",
        ),
        (
            U32,
            OVF_U32,
            "u32",
            "for (const a of [0, 1, 65536, 0x80000000, 0xffffffff]) for (const b of [0, 1, 2, 65536, 0xffffffff]) check(a, b);",
        ),
        (
            I64,
            OVF_I64,
            "i64",
            "for (const a of [-0x8000000000000000n, -1n, 0n, 1n, 0x7fffffffffffffffn]) for (const b of [-1n, 0n, 1n, 2n, 0x100000000n]) check(a, b);",
        ),
        (
            U64,
            OVF_U64,
            "u64",
            "for (const a of [0n, 1n, 0x100000000n, 0xffffffffffffffffn]) for (const b of [0n, 1n, 2n, 0x100000000n, 0xffffffffffffffffn]) check(a, b);",
        ),
    ] {
        for (op, op_name) in [
            (BinaryOp::AddWithOverflow, "add"),
            (BinaryOp::SubWithOverflow, "sub"),
            (BinaryOp::MulWithOverflow, "mul"),
        ] {
            let body = make_fn(
                vec![ty, ty],
                ovf_ty,
                vec![],
                vec![BasicBlock {
                    cleanup: false,
                    statements: vec![stmt_assign(
                        pl(0, ovf_ty),
                        Rvalue::Binary {
                            op,
                            left: op_copy(1, ty),
                            right: op_copy(2, ty),
                        },
                    )],
                    terminator: Terminator::Return,
                }],
            );
            let fname = format!("ovf_{tag}_{op_name}");
            let (fast, ref_js) = run_both(&fname, &body, &interns, None, &opts, false, vec![]);
            run_node_diff(&fname, &fast.js, &ref_js, "", harness);
        }
    }
}

#[test]
fn diff_floats_and_casts() {
    let interns = build_world();
    let opts = dev_opts();

    // f32 Math.fround arithmetic + negation + float-to-int + int64-to-f32
    let f32_add = make_fn(
        vec![F32, F32],
        F32,
        vec![F32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, F32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(1, F32),
                        right: op_copy(2, F32),
                    },
                ),
                stmt_assign(
                    pl(0, F32),
                    Rvalue::Unary {
                        op: UnaryOp::Neg,
                        value: op_copy(3, F32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "f32_add_neg",
        &f32_add,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "f32_add_neg",
        &fast.js,
        &ref_js,
        "",
        "check(0.1, 0.2); check(0.0, 0.0); check(-0.0, -0.0); check(1e38, 1e38); check(NaN, 1.0);",
    );

    // Non-canonical NaN payload constant + FloatToInt + IntToFloat(i64 -> f32)
    let f_casts = make_fn(
        vec![F64, I64],
        F32,
        vec![I32, F32, F32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, I32),
                    Rvalue::Cast {
                        kind: CastKind::FloatToInt,
                        value: op_copy(1, F64),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(4, F32),
                    Rvalue::Cast {
                        kind: CastKind::IntToFloat,
                        value: op_copy(2, I64),
                        result: F32,
                    },
                ),
                stmt_assign(
                    pl(5, F32),
                    Rvalue::Cast {
                        kind: CastKind::IntToFloat,
                        value: op_copy(3, I32),
                        result: F32,
                    },
                ),
                stmt_assign(
                    pl(0, F32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(4, F32),
                        right: op_copy(5, F32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("f_casts", &f_casts, &interns, None, &opts, false, vec![]);
    assert!(fast.refs.contains("__rt"));
    run_node_diff(
        "f_casts",
        &fast.js,
        &ref_js,
        "",
        "check(42.9, 1000000000000n); check(1e20, -9007199254740993n); check(NaN, 0n); check(-Infinity, 5n);",
    );

    // Non-canonical f32 NaN payload preserved bit-for-bit
    let payload_nan: u32 = 0x7fc0_1234;
    let nan_fn = make_fn(
        vec![],
        F32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, F32),
                Rvalue::Use(op_scalar(u128::from(payload_nan), F32)),
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("nan_payload", &nan_fn, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "nan_payload",
        &fast.js,
        &ref_js,
        "",
        "const fb = new Uint32Array(Float32Array.of(fast_fn()).buffer)[0]; const rb = new Uint32Array(Float32Array.of(ref_fn()).buffer)[0]; if (fb !== rb || fb !== 0x7fc01234) throw new Error(`nan bits ${fb} vs ${rb}`);",
    );
}

#[test]
fn diff_bool_char_and_zst() {
    let interns = build_world();
    let opts = dev_opts();

    // Eager bool bitwise ops & | ^ !
    let bool_ops = make_fn(
        vec![BOOL, BOOL],
        BOOL,
        vec![BOOL, BOOL, BOOL],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::BitAnd,
                        left: op_copy(1, BOOL),
                        right: op_copy(2, BOOL),
                    },
                ),
                stmt_assign(
                    pl(4, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::BitOr,
                        left: op_copy(1, BOOL),
                        right: op_copy(2, BOOL),
                    },
                ),
                stmt_assign(
                    pl(5, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::BitXor,
                        left: op_copy(3, BOOL),
                        right: op_copy(4, BOOL),
                    },
                ),
                stmt_assign(
                    pl(0, BOOL),
                    Rvalue::Unary {
                        op: UnaryOp::Not,
                        value: op_copy(5, BOOL),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("bool_ops", &bool_ops, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "bool_ops",
        &fast.js,
        &ref_js,
        "",
        "for (const a of [false, true]) for (const b of [false, true]) check(a, b);",
    );

    // ZST argument and unit return
    let zst_fn = make_fn(
        vec![UNIT, I32],
        UNIT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(pl(0, UNIT), Rvalue::Use(op_zst(UNIT)))],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("zst_fn", &zst_fn, &interns, None, &opts, false, vec![]);
    run_node_diff("zst_fn", &fast.js, &ref_js, "", "check(undefined, 99);");
}

#[test]
fn diff_structs_tuples_transparent_arrays_and_copy_isolation() {
    let interns = build_world();
    let opts = dev_opts();

    // Build Point, Copy it, mutate copy.x, return (orig, copy) as tuple, plus transparent unwrap
    // and Repeat([Point; 2]) where mutating arr[0].x must NOT mutate arr[1].x!
    let body = make_fn(
        vec![I32, WRAP_I32],
        ARR_POINT_2,
        vec![POINT, POINT, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // Read inner i32 through transparent wrapper
                stmt_assign(
                    pl(5, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            2,
                            vec![Projection::Field {
                                field: FieldIdx(0),
                                ty: I32,
                            }],
                            I32,
                        )),
                    }),
                ),
                // p1 = Point { x: arg1, y: unwrap(arg2) }
                stmt_assign(
                    pl(3, POINT),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Adt {
                            definition: dummy_def(101),
                            variant: VariantIdx(0),
                            active_field: None,
                        },
                        result: POINT,
                        operands: vec![op_copy(1, I32), op_copy(5, I32)],
                    },
                ),
                // p2 = Copy(p1) (must clone!)
                stmt_assign(pl(4, POINT), Rvalue::Use(op_copy(3, POINT))),
                // Mutate p2.x = 999
                stmt_assign(
                    pl_proj(
                        4,
                        vec![Projection::Field {
                            field: FieldIdx(0),
                            ty: I32,
                        }],
                        I32,
                    ),
                    Rvalue::Use(op_scalar(999, I32)),
                ),
                // Repeat [p1; 2] (must clone each element independently!)
                stmt_assign(
                    pl(0, ARR_POINT_2),
                    Rvalue::Repeat {
                        value: op_copy(3, POINT),
                        count: 2,
                    },
                ),
                // Mutate _0[0].y = p2.x (should NOT affect _0[1].y)
                stmt_assign(
                    pl_proj(
                        0,
                        vec![
                            Projection::ConstantIndex {
                                offset: 0,
                                min_length: 2,
                                from_end: false,
                            },
                            Projection::Field {
                                field: FieldIdx(1),
                                ty: I32,
                            },
                        ],
                        I32,
                    ),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            4,
                            vec![Projection::Field {
                                field: FieldIdx(0),
                                ty: I32,
                            }],
                            I32,
                        )),
                    }),
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("agg_clone", &body, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "agg_clone",
        &fast.js,
        &ref_js,
        "",
        "check(10, 20); check(-5, 42);",
    );

    // Tuple (JS array) + TupleStruct ({ _0, _1 }) + Copy of nested Array<[Point; 2]> inside BoxStruct
    let arr_clone = make_fn(
        vec![ARR_POINT_2],
        ARR_POINT_2,
        vec![ARR_POINT_2],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(pl(2, ARR_POINT_2), Rvalue::Use(op_copy(1, ARR_POINT_2))),
                stmt_assign(
                    pl_proj(
                        2,
                        vec![
                            Projection::ConstantIndex {
                                offset: 0,
                                min_length: 2,
                                from_end: false,
                            },
                            Projection::Field {
                                field: FieldIdx(0),
                                ty: I32,
                            },
                        ],
                        I32,
                    ),
                    Rvalue::Use(op_scalar(777, I32)),
                ),
                stmt_assign(pl(0, ARR_POINT_2), Rvalue::Use(op_move(2, ARR_POINT_2))),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "arr_deep_clone",
        &arr_clone,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "arr_deep_clone",
        &fast.js,
        &ref_js,
        "",
        "check([{x: 1, y: 2}, {x: 3, y: 4}]);",
    );

    // Tuple and TupleStruct representation check
    let tup_fn = make_fn(
        vec![I32, BOOL],
        TUPLE_STRUCT,
        vec![PAIR_I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, PAIR_I32),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Tuple,
                        result: PAIR_I32,
                        operands: vec![op_copy(1, I32), op_scalar(7, I32)],
                    },
                ),
                stmt_assign(
                    pl(0, TUPLE_STRUCT),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Adt {
                            definition: dummy_def(103),
                            variant: VariantIdx(0),
                            active_field: None,
                        },
                        result: TUPLE_STRUCT,
                        operands: vec![
                            Operand {
                                ty: I32,
                                kind: OperandKind::Copy(pl_proj(
                                    3,
                                    vec![Projection::Field {
                                        field: FieldIdx(1),
                                        ty: I32,
                                    }],
                                    I32,
                                )),
                            },
                            op_copy(2, BOOL),
                        ],
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "tup_and_struct",
        &tup_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "tup_and_struct",
        &fast.js,
        &ref_js,
        "",
        "check(5, true); check(-2, false);",
    );
}

#[test]
fn diff_enums_option_result_discriminant_and_assembly() {
    let interns = build_world();
    let opts = dev_opts();

    // Option<i32> discriminant + SwitchInt + in-place assembly with Downcast + SetDiscriminant
    let opt_map = make_fn(
        vec![OPT_I32],
        OPT_I32,
        vec![U8, I32, I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(2, U8), Rvalue::Discriminant(pl(1, OPT_I32)))],
                terminator: Terminator::Switch {
                    discriminant: op_copy(2, U8),
                    targets: vec![(0, mires_object::jir::semantic::BlockId(1))],
                    otherwise: mires_object::jir::semantic::BlockId(2),
                },
            },
            // None -> SetDiscriminant(_0, 0)
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::SetDiscriminant {
                        place: pl(0, OPT_I32),
                        variant: VariantIdx(0),
                    },
                }],
                terminator: Terminator::Return,
            },
            // Some(v) -> (_0 as Some)._0 = v + 10; SetDiscriminant(_0, 1)
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(3, I32),
                        Rvalue::Use(Operand {
                            ty: I32,
                            kind: OperandKind::Copy(pl_proj(
                                1,
                                vec![
                                    Projection::Downcast {
                                        variant: VariantIdx(1),
                                    },
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: I32,
                                    },
                                ],
                                I32,
                            )),
                        }),
                    ),
                    stmt_assign(
                        pl(4, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(3, I32),
                            right: op_scalar(10, I32),
                        },
                    ),
                    stmt_assign(
                        pl_proj(
                            0,
                            vec![
                                Projection::Downcast {
                                    variant: VariantIdx(1),
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: I32,
                                },
                            ],
                            I32,
                        ),
                        Rvalue::Use(op_copy(4, I32)),
                    ),
                    Statement {
                        kind: StatementKind::SetDiscriminant {
                            place: pl(0, OPT_I32),
                            variant: VariantIdx(1),
                        },
                    },
                ],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("opt_map", &opt_map, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "opt_map",
        &fast.js,
        &ref_js,
        "",
        r#"check({ TAG: "None" }); check({ TAG: "Some", _0: 32 }); check({ TAG: "Some", _0: -10 });"#,
    );

    // Fieldless Tag enum (Color: bare string "Red"/"Green"/"Blue") + Number enum (Sign: -1/0/1)
    let color_to_sign = make_fn(
        vec![COLOR_TAG],
        SIGN_NUM,
        vec![U8],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(2, U8),
                    Rvalue::Discriminant(pl(1, COLOR_TAG)),
                )],
                terminator: Terminator::Switch {
                    discriminant: op_copy(2, U8),
                    targets: vec![
                        (0, mires_object::jir::semantic::BlockId(1)),
                        (1, mires_object::jir::semantic::BlockId(2)),
                    ],
                    otherwise: mires_object::jir::semantic::BlockId(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, SIGN_NUM),
                    Rvalue::Use(op_scalar((-1i8 as u8) as u128, SIGN_NUM)),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, SIGN_NUM),
                    Rvalue::Use(op_scalar(0, SIGN_NUM)),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, SIGN_NUM),
                    Rvalue::Use(op_scalar(1, SIGN_NUM)),
                )],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "color_to_sign",
        &color_to_sign,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "color_to_sign",
        &fast.js,
        &ref_js,
        "",
        r#"check("Red"); check("Green"); check("Blue");"#,
    );

    // Deep-cloning Copy on Result<Point, u8> (payload enum with indirect Point) + single-inhabited discriminant
    let res_copy = make_fn(
        vec![RES_POINT_U8, SINGLE_VAR],
        RES_POINT_U8,
        vec![RES_POINT_U8, U8],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(pl(4, U8), Rvalue::Discriminant(pl(2, SINGLE_VAR))),
                stmt_assign(pl(3, RES_POINT_U8), Rvalue::Use(op_copy(1, RES_POINT_U8))),
                stmt_assign(pl(0, RES_POINT_U8), Rvalue::Use(op_move(3, RES_POINT_U8))),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("res_copy", &res_copy, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "res_copy",
        &fast.js,
        &ref_js,
        "",
        r#"
        const orig = { TAG: "Ok", _0: { x: 1, y: 2 } };
        const single = { TAG: "Ok", _0: 5 };
        const copy = fast_fn(orig, single);
        copy._0.x = 999;
        if (orig._0.x !== 1) throw new Error("Result<Point, u8> copy aliased Point!");
        check({ TAG: "Ok", _0: { x: 3, y: 4 } }, single);
        check({ TAG: "Err", _0: 7 }, single);
        "#,
    );
}

#[test]
fn diff_control_flow_loops_switch_and_recursion() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    // Iterative sum loop: sum(n) = 1 + 2 + ... + n
    let sum_loop = make_fn(
        vec![I32],
        I32,
        vec![I32, I32, BOOL],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(pl(2, I32), Rvalue::Use(op_scalar(0, I32))),
                    stmt_assign(pl(3, I32), Rvalue::Use(op_copy(1, I32))),
                ],
                terminator: Terminator::Goto(bb(1)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(4, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::Gt,
                        left: op_copy(3, I32),
                        right: op_scalar(0, I32),
                    },
                )],
                terminator: Terminator::Switch {
                    discriminant: op_copy(4, BOOL),
                    targets: vec![(0, bb(3))],
                    otherwise: bb(2),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(2, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(2, I32),
                            right: op_copy(3, I32),
                        },
                    ),
                    stmt_assign(
                        pl(3, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Sub,
                            left: op_copy(3, I32),
                            right: op_scalar(1, I32),
                        },
                    ),
                ],
                terminator: Terminator::Goto(bb(1)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(2, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("sum_loop", &sum_loop, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "sum_loop",
        &fast.js,
        &ref_js,
        "",
        "for (const n of [-3, 0, 1, 5, 100]) check(n);",
    );

    // SwitchInt on signed negative i32 and on BigInt i64
    let switch_i32 = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![((-1i32 as u32) as u128, bb(1)), (0, bb(2)), (42, bb(2))],
                    otherwise: bb(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(100, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(200, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(300, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "switch_i32",
        &switch_i32,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "switch_i32",
        &fast.js,
        &ref_js,
        "",
        "for (const x of [-2, -1, 0, 1, 42, 43]) check(x);",
    );

    // Recursive factorial (self Direct call) + Indirect call via FnDef->FnPtr coercion + Nop call
    let fact_sym = interns.intern_str("fact_rec");
    let fact_rec = make_fn(
        vec![I32],
        I32,
        vec![BOOL, I32, I32, FNPTR_I32, UNIT],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(2, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::Le,
                        left: op_copy(1, I32),
                        right: op_scalar(1, I32),
                    },
                )],
                terminator: Terminator::Switch {
                    discriminant: op_copy(2, BOOL),
                    targets: vec![(0, bb(2))],
                    otherwise: bb(1),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(5, FNPTR_I32),
                    Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: op_zst(FNDEF_INC),
                        result: FNPTR_I32,
                    },
                )],
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(op_copy(5, FNPTR_I32)),
                        signature: FNPTR_I32,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_scalar(0, I32)],
                    destination: pl(0, I32),
                    target: Some(bb(4)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(3, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Sub,
                        left: op_copy(1, I32),
                        right: op_scalar(1, I32),
                    },
                )],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(1),
                        link_name: fact_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(3, I32)],
                    destination: pl(4, I32),
                    target: Some(bb(3)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Mul,
                        left: op_copy(1, I32),
                        right: op_copy(4, I32),
                    },
                )],
                terminator: Terminator::Call(Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(6, UNIT),
                    target: Some(bb(4)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("fact_rec", &fact_rec, &interns, None, &opts, false, vec![]);
    assert!(
        !fast.refs.contains("fact_rec"),
        "self name excluded from refs"
    );
    assert!(
        fast.refs.contains("helper_inc"),
        "FnDef target recorded in refs"
    );
    run_node_diff(
        "fact_rec",
        &fast.js,
        &ref_js,
        "function helper_inc(x) { return (x + 1) | 0; }",
        "for (const n of [0, 1, 2, 5, 10]) check(n);",
    );
}

#[test]
fn diff_refs_mut_refs_bytes_and_slices() {
    let interns = build_world();
    let opts = dev_opts();

    // Boxed direct local (&mut x) + indirect &mut Point (whole overwrite + field write)
    let mut_refs = make_fn(
        vec![I32, REF_MUT_POINT],
        I32,
        vec![REF_MUT_I32, POINT, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // r = &mut arg1 (forces arg1 to be boxed!)
                stmt_assign(
                    pl(3, REF_MUT_I32),
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable,
                        place: pl(1, I32),
                    },
                ),
                // *r = *r + 7
                stmt_assign(
                    pl(5, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: Operand {
                            ty: I32,
                            kind: OperandKind::Copy(pl_proj(3, vec![Projection::Deref], I32)),
                        },
                        right: op_scalar(7, I32),
                    },
                ),
                stmt_assign(
                    pl_proj(3, vec![Projection::Deref], I32),
                    Rvalue::Use(op_copy(5, I32)),
                ),
                // *arg2 = Point { x: arg1, y: 42 } (must use __rt.overwrite to preserve identity!)
                stmt_assign(
                    pl(4, POINT),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Adt {
                            definition: dummy_def(101),
                            variant: VariantIdx(0),
                            active_field: None,
                        },
                        result: POINT,
                        operands: vec![op_copy(1, I32), op_scalar(42, I32)],
                    },
                ),
                stmt_assign(
                    pl_proj(2, vec![Projection::Deref], POINT),
                    Rvalue::Use(op_move(4, POINT)),
                ),
                stmt_assign(pl(0, I32), Rvalue::Use(op_copy(1, I32))),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("mut_refs", &mut_refs, &interns, None, &opts, false, vec![]);
    assert!(fast.refs.contains("__rt"));
    run_node_diff(
        "mut_refs",
        &fast.js,
        &ref_js,
        "",
        "const p = { x: 0, y: 0 }; const alias = p; const r = fast_fn(10, p); if (r !== 17 || alias.x !== 17 || alias.y !== 42) throw new Error('identity lost'); check(10, { x: 1, y: 2 });",
    );

    // &mut u8 and &mut i8 slot derefs (must use __rt.read_byte / __rt.write_byte!)
    let byte_refs = make_fn(
        vec![REF_MUT_U8, REF_MUT_I8],
        I32,
        vec![U8, I8, I32, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, U8),
                    Rvalue::Use(Operand {
                        ty: U8,
                        kind: OperandKind::Copy(pl_proj(1, vec![Projection::Deref], U8)),
                    }),
                ),
                stmt_assign(
                    pl(4, I8),
                    Rvalue::Use(Operand {
                        ty: I8,
                        kind: OperandKind::Copy(pl_proj(2, vec![Projection::Deref], I8)),
                    }),
                ),
                stmt_assign(
                    pl_proj(1, vec![Projection::Deref], U8),
                    Rvalue::Use(op_scalar(0xAB, U8)),
                ),
                stmt_assign(
                    pl(5, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(3, U8),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(6, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(4, I8),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(5, I32),
                        right: op_copy(6, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "byte_refs",
        &byte_refs,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.js.contains("__rt.read_byte"));
    assert!(fast.js.contains("__rt.write_byte"));
    run_node_diff(
        "byte_refs",
        &fast.js,
        &ref_js,
        "",
        "check({ $b: [200], $o: 0 }, { $b: [-5], $o: 0 });",
    );

    // Array -> Slice coercion + Subslice (from_end) + Index + ConstantIndex(from_end) + PtrMetadata
    let slice_ops = make_fn(
        vec![ARR_I32_4, USIZE],
        I32,
        vec![REF_ARR_I32_4, REF_SLICE_I32, REF_SLICE_I32, USIZE, I32, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, REF_ARR_I32_4),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: pl(1, ARR_I32_4),
                    },
                ),
                stmt_assign(
                    pl(4, REF_SLICE_I32),
                    Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: op_copy(3, REF_ARR_I32_4),
                        result: REF_SLICE_I32,
                    },
                ),
                // sub = &(*slice)[1..len-1]
                stmt_assign(
                    pl(5, REF_SLICE_I32),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: pl_proj(
                            4,
                            vec![
                                Projection::Deref,
                                Projection::Subslice {
                                    from: 1,
                                    to: 1,
                                    from_end: true,
                                },
                            ],
                            SLICE_I32,
                        ),
                    },
                ),
                // len = PtrMetadata(sub)
                stmt_assign(
                    pl(6, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(5, REF_SLICE_I32),
                    },
                ),
                // a = (*sub)[arg2]
                stmt_assign(
                    pl(7, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            5,
                            vec![Projection::Deref, Projection::Index(LocalId(2))],
                            I32,
                        )),
                    }),
                ),
                // b = (*sub)[len - 1] (ConstantIndex from_end)
                stmt_assign(
                    pl(8, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            5,
                            vec![
                                Projection::Deref,
                                Projection::ConstantIndex {
                                    offset: 1,
                                    min_length: 1,
                                    from_end: true,
                                },
                            ],
                            I32,
                        )),
                    }),
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(7, I32),
                        right: op_copy(8, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "slice_ops",
        &slice_ops,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "slice_ops",
        &fast.js,
        &ref_js,
        "",
        "check([10, 20, 30, 40], 0); check([10, 20, 30, 40], 1);",
    );

    // Reborrowing &[u8] must emit __rt.byte_slice_ref in conservative dev!
    let byte_slice_reborrow = make_fn(
        vec![REF_SLICE_U8],
        REF_SLICE_U8,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, REF_SLICE_U8),
                Rvalue::Reborrow {
                    mutable: false,
                    place: pl_proj(1, vec![Projection::Deref], SLICE_U8),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "u8_slice_reborrow",
        &byte_slice_reborrow,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.js.contains("__rt.byte_slice_ref"));
    run_node_diff(
        "u8_slice_reborrow",
        &fast.js,
        &ref_js,
        "",
        "check({ $b: [1, 2, 3], $o: 0, $l: 3 });",
    );
}

#[test]
fn diff_strings_bytes_and_utf16_and_hoisting() {
    let mut interns = build_world();
    let short_utf8 = interns.intern_str("hi🦀");
    let long_ascii_str = "abcdefghijklmnopqrstuvwxyz0123456789";
    let long_utf8_str = "héllo_world_with_non_ascii_🦀_padding_12345";
    let long_ascii_id = interns.intern_str(long_ascii_str);
    let long_utf8_id = interns.intern_str(long_utf8_str);

    // Test ByteStr literal + PtrMetadata(len) + long strings.
    let opts = Opts::default();
    let str_len_fn = make_fn(
        vec![],
        USIZE,
        vec![REF_STR],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(1, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(short_utf8)),
                    }),
                ),
                stmt_assign(
                    pl(0, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(1, REF_STR),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "str_len_lit",
        &str_len_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        !fast.refs.contains("__rt"),
        "ByteStr must use .length, never a runtime helper"
    );
    assert!(!fast.js.contains("__rt.str_len"));
    run_node_diff("str_len_lit", &fast.js, &ref_js, "", "check();");

    // Long >= 32 byte ASCII and non-ASCII strings emit inline (hoisting runs later at link time)
    let hoisted_fn = make_fn(
        vec![BOOL],
        REF_STR,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, BOOL),
                    targets: vec![(0, mires_object::jir::semantic::BlockId(2))],
                    otherwise: mires_object::jir::semantic::BlockId(1),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(long_ascii_id)),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(long_utf8_id)),
                    }),
                )],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "hoisted_str",
        &hoisted_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.js.contains(long_ascii_str));
    assert!(!fast.js.contains("s$h") && !fast.js.contains("bs$h"));
    run_node_diff(
        "hoisted_str",
        &fast.js,
        &ref_js,
        "",
        "check(true); check(false);",
    );
}

#[test]
fn diff_drop_assert_and_unreachable() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;
    let drop_sym = interns.intern_str("drop_point$h0123456789abcdef");

    // DropGlue::Direct + Assert (no panic lang item -> __rt.js_abort) + Unreachable
    let drop_assert_fn = make_fn(
        vec![POINT, BOOL],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Assert {
                    condition: op_copy(2, BOOL),
                    expected: true,
                    message: AssertMessage::DivisionByZero(op_scalar(0, I32)),
                    target: bb(1),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(99, I32)))],
                terminator: Terminator::Drop {
                    place: pl(1, POINT),
                    target: bb(2),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(999),
                        link_name: drop_sym,
                    }),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "drop_and_assert",
        &drop_assert_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.refs.contains("drop_point$h0123456789abcdef"));
    assert!(fast.refs.contains("__rt"));
    run_node_diff(
        "drop_and_assert",
        &fast.js,
        &ref_js,
        "function drop_point$h0123456789abcdef(p) { p.x = -1; }",
        r#"
        check({ x: 5, y: 6 }, true);
        let f_threw = false, r_threw = false;
        try { fast_fn({ x: 1, y: 2 }, false); } catch (e) { f_threw = true; }
        try { ref_fn({ x: 1, y: 2 }, false); } catch (e) { r_threw = true; }
        if (!f_threw || !r_threw) throw new Error("expected assert abort");
        "#,
    );

    // Assert with resolved panic lang item (`panic_bounds_check`) + Location
    let file_id = interns.intern_str("src/lib.rs");
    let fact_id = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 42,
        col: 7,
    });
    let panic_dep = JsName::new("core$panicking$panic_bounds_check$h0123456789abcdef".to_owned());
    let bounds_fn = make_fn(
        vec![USIZE, USIZE],
        USIZE,
        vec![BOOL],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(3, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::Lt,
                        left: op_copy(1, USIZE),
                        right: op_copy(2, USIZE),
                    },
                )],
                terminator: Terminator::Assert {
                    condition: op_copy(3, BOOL),
                    expected: true,
                    message: AssertMessage::BoundsCheck {
                        length: op_copy(2, USIZE),
                        index: op_copy(1, USIZE),
                    },
                    target: bb(1),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(fact_id),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, USIZE), Rvalue::Use(op_copy(1, USIZE)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "bounds_assert",
        &bounds_fn,
        &interns,
        None,
        &opts,
        false,
        vec![panic_dep.clone()],
    );
    assert!(fast.refs.contains(&panic_dep));
    run_node_diff(
        "bounds_assert",
        &fast.js,
        &ref_js,
        "function core$panicking$panic_bounds_check$h0123456789abcdef(idx, len, loc) { throw new Error(`${idx}/${len}@${loc.file}:${loc.line}:${loc.col}`); }",
        r#"
        check(1, 5);
        let fe = null, re = null;
        try { fast_fn(7, 5); } catch (e) { fe = e.message; }
        try { ref_fn(7, 5); } catch (e) { re = e.message; }
        if (fe !== re || fe !== "7/5@src/lib.rs:42:8") throw new Error(`panic mismatch: ${fe} vs ${re}`);
        "#,
    );

    // Unreachable terminator
    let unreach_fn = make_fn(
        vec![],
        UNIT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![],
            terminator: Terminator::Unreachable,
        }],
    );
    let (fast, ref_js) = run_both("unreach", &unreach_fn, &interns, None, &opts, false, vec![]);
    assert!(fast.refs.contains("__rt"));
    run_node_diff(
        "unreach",
        &fast.js,
        &ref_js,
        "",
        r#"
        let ft = false, rt = false;
        try { fast_fn(); } catch (e) { ft = true; }
        try { ref_fn(); } catch (e) { rt = true; }
        if (!ft || !rt) throw new Error("expected unreachable throw");
        "#,
    );
}

#[test]
fn source_map_and_readable_local_names_and_collisions() {
    let mut interns = build_world();
    let file_id = interns.intern_str("src/demo.rs");
    let item_path = interns.intern_str("demo::collide");
    let root_fact = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 10,
        col: 0,
    });
    let stmt_fact = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 11,
        col: 4,
    });
    let term_fact = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 12,
        col: 4,
    });
    let n_ret = interns.intern_str("class"); // JS reserved word!
    let n_p1 = interns.intern_str("Math"); // JS builtin!
    let n_p2 = interns.intern_str("collide"); // Function's own name!
    let n_tmp = interns.intern_str("__rt"); // Runtime namespace!

    let mut origins = OriginTable::empty(item_path);
    origins.root = Some(root_fact);
    let o_stmt = origins.origins.push(Origin {
        kind: OriginKind::Statement,
        source: Some(stmt_fact),
        local_name: None,
        inline_stack: vec![],
    });
    let o_term = origins.origins.push(Origin {
        kind: OriginKind::Terminator,
        source: Some(term_fact),
        local_name: None,
        inline_stack: vec![],
    });
    let o_l0 = origins.origins.push(Origin {
        kind: OriginKind::Local,
        source: None,
        local_name: Some(n_ret),
        inline_stack: vec![],
    });
    let o_l1 = origins.origins.push(Origin {
        kind: OriginKind::Argument,
        source: None,
        local_name: Some(n_p1),
        inline_stack: vec![],
    });
    let o_l2 = origins.origins.push(Origin {
        kind: OriginKind::Argument,
        source: None,
        local_name: Some(n_p2),
        inline_stack: vec![],
    });
    let o_l3 = origins.origins.push(Origin {
        kind: OriginKind::Local,
        source: None,
        local_name: Some(n_tmp),
        inline_stack: vec![],
    });
    origins.statements = vec![o_stmt, o_stmt];
    origins.terminators = IndexVec::from(vec![o_term]);
    origins.locals = IndexVec::from(vec![o_l0, o_l1, o_l2, o_l3]);

    let body = make_fn(
        vec![I32, I32],
        I32,
        vec![I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Mul,
                        left: op_copy(1, I32),
                        right: op_copy(2, I32),
                    },
                ),
                stmt_assign(pl(0, I32), Rvalue::Use(op_copy(3, I32))),
            ],
            terminator: Terminator::Return,
        }],
    );

    let opts = Opts::default().with_source_map(true).with_comments(true);
    let (fast, ref_js) = run_both(
        "collide",
        &body,
        &interns,
        Some(&origins),
        &opts,
        false,
        vec![],
    );
    assert!(fast.js.starts_with("// crate::collide\n"));
    assert!(fast.map.sources.contains(&"src/demo.rs".to_owned()));
    assert!(!fast.map.segments.is_empty());
    // Root segment must map to 1-based line 10 and record the debug_path name.
    assert!(fast.map.segments.iter().any(|s| s.src_line == 10));
    assert!(fast.map.segments.iter().any(|s| s.src_line == 11));
    assert!(fast.map.segments.iter().any(|s| s.src_line == 12));
    // Must not shadow Math, __rt, class, or collide!
    run_node_diff(
        "collide",
        &fast.js,
        &ref_js,
        "",
        "check(6, 7); check(-100000, 100000);",
    );

    // Minify enabled omits readable local names and falls back to `_0`, `_1`, ...
    let min_opts = Opts::default().with_minify(MinifyMode::Locals);
    let (fast_min, _) = run_both(
        "collide",
        &body,
        &interns,
        Some(&origins),
        &min_opts,
        false,
        vec![],
    );
    assert!(fast_min.js.contains("function collide(_1, _2)"));
}

#[test]
fn fail_closed_fallbacks() {
    let mut interns = build_world();
    let items = ItemIndex::new();
    let drop_glue = DropGlueIndex::new();
    let link_table = BTreeMap::new();
    let name = JsName::new("fallback_fn".to_owned());
    let bb = mires_object::jir::semantic::BlockId;

    let assert_fallback =
        |interns: &Interns, body: &FnBody, opts: &Opts, fat_str: bool, label: &str| {
            let out = try_lower_fn(&FastDevInput {
                name: &name,
                body,
                interns,
                origins: None,
                table: &interns.types,
                items: &items,
                drop_glue: &drop_glue,
                opts,
                str_repr: StrWireRepr::from_fat(fat_str),
                track_panic_unwind: false,
                link_table: &link_table,
            });
            assert!(
                matches!(out, FastDevOutcome::Fallback),
                "expected Fallback for `{label}`"
            );
        };

    let simple_i32 = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(1, I32)))],
            terminator: Terminator::Return,
        }],
    );

    // 1. Optimized mode and js-fast-dev=off
    let opt_opts = dev_opts().with_optimizer(OptimizerConfig::on());
    assert_fallback(
        &interns,
        &simple_i32,
        &opt_opts,
        false,
        "opts.is_optimized()",
    );
    let off_opts = dev_opts().with_fast_dev(false);
    assert_fallback(
        &interns,
        &simple_i32,
        &off_opts,
        false,
        "opts.fast_dev == false",
    );

    // 2. Es2018 with i64
    let i64_fn = make_fn(
        vec![I64],
        I64,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(pl(0, I64), Rvalue::Use(op_copy(1, I64)))],
            terminator: Terminator::Return,
        }],
    );
    let es2018_opts = Opts::default().with_ecma_target(EcmaTarget::Es2018);
    assert_fallback(&interns, &i64_fn, &es2018_opts, false, "Es2018 + i64");

    // 3. i128
    let i128_ty = TypeId(500);
    interns
        .types
        .insert(int_desc(i128_ty, true, IntWidth::W128));
    let i128_fn = make_fn(
        vec![i128_ty],
        i128_ty,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, i128_ty),
                Rvalue::Use(op_copy(1, i128_ty)),
            )],
            terminator: Terminator::Return,
        }],
    );
    let opts = dev_opts();
    assert_fallback(&interns, &i128_fn, &opts, false, "i128");

    // 4. UnwindTerminate(InCleanup) (still fails closed)
    let drop_sym = interns.intern_str("drop_point_in_cleanup");
    let cleanup_abort_fn = make_fn(
        vec![POINT],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(1, POINT),
                    target: bb(1),
                    unwind: Unwind::Cleanup(bb(2)),
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(400),
                        link_name: drop_sym,
                    }),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::UnwindTerminate(TerminateReason::InCleanup),
            },
        ],
    );
    assert_fallback(
        &interns,
        &cleanup_abort_fn,
        &opts,
        false,
        "UnwindTerminate(InCleanup)",
    );

    // 5. BodySemantic::PanicImpl, JsExport, and special-handled Standard(SliceSort)
    let mut panic_impl = simple_i32.clone();
    panic_impl.semantic = BodySemantic::PanicImpl;
    assert_fallback(
        &interns,
        &panic_impl,
        &opts,
        false,
        "BodySemantic::PanicImpl",
    );
    let mut js_export = simple_i32.clone();
    js_export.semantic = BodySemantic::JsExport;
    assert_fallback(&interns, &js_export, &opts, false, "BodySemantic::JsExport");
    let mut slice_sort = simple_i32.clone();
    slice_sort.semantic = BodySemantic::Standard(StandardOperation::SliceSort);
    assert_fallback(
        &interns,
        &slice_sort,
        &opts,
        false,
        "BodySemantic::Standard(SliceSort)",
    );

    // 6. HostPayload call
    let sec_id = interns.intern_str("mires.host.eval");
    let host_call = make_fn(
        vec![],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: sec_id,
                        def: dummy_def(200),
                        helpers: vec![],
                    }),
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    assert_fallback(&interns, &host_call, &opts, false, "HostPayload");

    // 7. Unsupported CastKind::Transmute (float bitcast u32 -> f32 and indirect raw -> ref)
    let transmute_fn = make_fn(
        vec![U32],
        F32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, F32),
                Rvalue::Cast {
                    kind: CastKind::Transmute,
                    value: op_copy(1, U32),
                    result: F32,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &transmute_fn,
        &opts,
        false,
        "CastKind::Transmute u32 -> f32",
    );

    // 8. Unsupported RawPointer (homogeneous POD field needing pod_elem_view) and PtrToPtr erasure
    //    on struct with offset-0 strict prefix (needing __rt.note_prefix)
    let raw_i32 = TypeId(501);
    let mut raw_d = desc(
        raw_i32,
        TypeKind::RawPointer {
            pointee: I32,
            mutable: false,
        },
        4,
    );
    raw_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_d);
    let raw_point = TypeId(505);
    let mut raw_pt_d = desc(
        raw_point,
        TypeKind::RawPointer {
            pointee: POINT,
            mutable: false,
        },
        4,
    );
    raw_pt_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_pt_d);
    let raw_unit = TypeId(506);
    let mut raw_u_d = desc(
        raw_unit,
        TypeKind::RawPointer {
            pointee: UNIT,
            mutable: false,
        },
        4,
    );
    raw_u_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(raw_u_d);

    let pod_raw_fn = make_fn(
        vec![POINT],
        raw_i32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, raw_i32),
                Rvalue::RawPointer {
                    kind: RawPointerKind::Const,
                    place: pl_proj(
                        1,
                        vec![Projection::Field {
                            field: FieldIdx(0),
                            ty: I32,
                        }],
                        I32,
                    ),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &pod_raw_fn,
        &opts,
        false,
        "RawPointer on homogeneous POD struct field",
    );
    let prefix_erase_fn = make_fn(
        vec![raw_point],
        raw_unit,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, raw_unit),
                Rvalue::Cast {
                    kind: CastKind::PtrToPtr,
                    value: op_copy(1, raw_point),
                    result: raw_unit,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &prefix_erase_fn,
        &opts,
        false,
        "PtrToPtr erase on offset-0 strict prefix struct",
    );
    let raw_to_ref_ind = make_fn(
        vec![raw_point],
        REF_MUT_POINT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, REF_MUT_POINT),
                Rvalue::Cast {
                    kind: CastKind::Transmute,
                    value: op_copy(1, raw_point),
                    result: REF_MUT_POINT,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &raw_to_ref_ind,
        &opts,
        false,
        "Transmute raw indirect ptr -> ref",
    );

    // 9. Union
    let union_ty = TypeId(502);
    let s_u = interns.intern_str("MyUnion");
    let s_f = interns.intern_str("a");
    let mut u_d = desc(
        union_ty,
        TypeKind::Adt {
            def: dummy_def(502),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_u,
                fields: IndexVec::from(vec![fd(FieldKey::Name(s_f), I32)]),
                opaque: false,
            },
        },
        4,
    );
    u_d.name = Some(s_u);
    u_d.js.is_indirect = true;
    interns.types.insert(u_d);
    let union_fn = make_fn(
        vec![union_ty],
        UNIT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(&interns, &union_fn, &opts, false, "AdtKind::Union");

    // 10. "__proto__" struct field
    let proto_ty = TypeId(503);
    let s_proto = interns.intern_str("__proto__");
    let s_ps = interns.intern_str("ProtoStruct");
    let mut p_d = desc(
        proto_ty,
        TypeKind::Adt {
            def: dummy_def(503),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ps,
                fields: IndexVec::from(vec![fd(FieldKey::Name(s_proto), I32)]),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    p_d.name = Some(s_ps);
    p_d.js.is_indirect = true;
    interns.types.insert(p_d);
    let proto_fn = make_fn(
        vec![proto_ty],
        UNIT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(&interns, &proto_fn, &opts, false, "__proto__ field");

    // 11. Unsupported str constructs under fat_str = true (and *const str -> *mut str under both):
    //     &mut str, const->mut str casts (needing detach_str_memo), unsupported str pointer casts,
    //     fat-pointer BinaryOp::Eq, and Callee::Runtime receiving &str (needing host::crossing).
    let ref_mut_str = TypeId(504);
    let raw_const_str = TypeId(505);
    let raw_mut_str = TypeId(506);
    let ref_mut_slice_u8 = TypeId(507);
    let raw_u32 = TypeId(508);
    interns
        .types
        .insert(ref_desc(ref_mut_str, STR, true, PointerForm::FatSlice));
    let mut rcs = desc(
        raw_const_str,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: false,
        },
        8,
    );
    rcs.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rcs);
    let mut rms = desc(
        raw_mut_str,
        TypeKind::RawPointer {
            pointee: STR,
            mutable: true,
        },
        8,
    );
    rms.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rms);
    interns.types.insert(ref_desc(
        ref_mut_slice_u8,
        SLICE_U8,
        true,
        PointerForm::FatSlice,
    ));
    let mut ru32 = desc(
        raw_u32,
        TypeKind::RawPointer {
            pointee: U32,
            mutable: false,
        },
        4,
    );
    ru32.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ru32);

    let mut_str_fn = make_fn(
        vec![ref_mut_str],
        ref_mut_str,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, ref_mut_str),
                Rvalue::Use(op_copy(1, ref_mut_str)),
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(&interns, &mut_str_fn, &opts, true, "fat_str with &mut str");

    let str_to_mut_raw = make_fn(
        vec![raw_const_str],
        raw_mut_str,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, raw_mut_str),
                Rvalue::Cast {
                    kind: CastKind::PtrToPtr,
                    value: op_copy(1, raw_const_str),
                    result: raw_mut_str,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &str_to_mut_raw,
        &opts,
        true,
        "fat_str *const str -> *mut str PtrToPtr",
    );
    assert_fallback(
        &interns,
        &str_to_mut_raw,
        &opts,
        false,
        "bstr *const str -> *mut str PtrToPtr",
    );

    let str_to_mut_bytes = make_fn(
        vec![REF_STR],
        ref_mut_slice_u8,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, ref_mut_slice_u8),
                Rvalue::Cast {
                    kind: CastKind::Transmute,
                    value: op_copy(1, REF_STR),
                    result: ref_mut_slice_u8,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &str_to_mut_bytes,
        &opts,
        true,
        "fat_str &str -> &mut [u8] Transmute",
    );

    let str_to_u32_ptr = make_fn(
        vec![REF_STR],
        raw_u32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, raw_u32),
                Rvalue::Cast {
                    kind: CastKind::PtrToPtr,
                    value: op_copy(1, REF_STR),
                    result: raw_u32,
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &str_to_u32_ptr,
        &opts,
        true,
        "fat_str &str -> *const u32 PtrToPtr",
    );

    let str_ptr_eq = make_fn(
        vec![raw_const_str, raw_const_str],
        BOOL,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, BOOL),
                Rvalue::Binary {
                    op: BinaryOp::Eq,
                    left: op_copy(1, raw_const_str),
                    right: op_copy(2, raw_const_str),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &str_ptr_eq,
        &opts,
        true,
        "fat_str *const str BinaryOp::Eq",
    );

    let rt_log = interns.intern_str("js_abort");
    let rt_with_str = make_fn(
        vec![REF_STR],
        UNIT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![],
            terminator: Terminator::Call(Call {
                callee: Callee::Runtime {
                    member: rt_log,
                    sysroot: false,
                },
                semantic: CallSemantic::Ordinary,
                arguments: vec![op_copy(1, REF_STR)],
                destination: pl(0, UNIT),
                target: None,
                unwind: Unwind::Continue,
                track_caller: CallerLocation::NotTracked,
            }),
        }],
    );
    assert_fallback(
        &interns,
        &rt_with_str,
        &opts,
        true,
        "fat_str Callee::Runtime with &str",
    );

    // 12. Unsupported Callee::Intrinsic and non-dyn Callee::Virtual
    let intr_name = interns.intern_str("copy_nonoverlapping");
    let intr_fn = make_fn(
        vec![raw_i32, raw_i32, USIZE],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: intr_name,
                        types: vec![I32],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, raw_i32), op_copy(2, raw_i32), op_copy(3, USIZE)],
                    destination: pl(0, UNIT),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    assert_fallback(
        &interns,
        &intr_fn,
        &opts,
        false,
        "unsupported Callee::Intrinsic",
    );

    let virt_fn = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Virtual {
                        slot: 3,
                        receiver: I32,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, I32)],
                    destination: pl(0, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    assert_fallback(
        &interns,
        &virt_fn,
        &opts,
        false,
        "Callee::Virtual non-dyn receiver",
    );

    // 13. DropGlue::Dynamic
    let dyn_drop_fn = make_fn(
        vec![POINT],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(1, POINT),
                    target: bb(1),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Dynamic,
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    assert_fallback(&interns, &dyn_drop_fn, &opts, false, "DropGlue::Dynamic");

    // 14. CallerLocation::Forward without caller_location ABI, and malformed spread ABI
    let callee_sym = interns.intern_str("tc_callee");
    let bad_fwd_fn = make_fn(
        vec![],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(401),
                        link_name: callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Forward,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    assert_fallback(
        &interns,
        &bad_fwd_fn,
        &opts,
        false,
        "CallerLocation::Forward without caller_location ABI",
    );
    let mut sp_fn = simple_i32;
    sp_fn.signature.abi.spread = Some(SpreadArgument {
        local: LocalId(1),
        arity: 2,
    });
    assert_fallback(&interns, &sp_fn, &opts, false, "malformed spread ABI");

    // 15. Large deep-clone enum (> 8 variants)
    let big_enum = TypeId(504);
    let s_big = interns.intern_str("BigEnum");
    let s_v0 = interns.intern_str("_0");
    let mut variants = Vec::new();
    for i in 0..9 {
        let vn = interns.intern_str(&format!("V{i}"));
        variants.push(vd(vn, vec![fd(FieldKey::Name(s_v0), POINT)], i as i128));
    }
    let mut be_d = desc(
        big_enum,
        TypeKind::Adt {
            def: dummy_def(504),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(variants),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        12,
    );
    be_d.name = Some(s_big);
    be_d.js.is_indirect = true;
    be_d.js.needs_clone = true;
    be_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(be_d);
    let big_clone_fn = make_fn(
        vec![big_enum],
        big_enum,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, big_enum),
                Rvalue::Use(op_copy(1, big_enum)),
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &big_clone_fn,
        &opts,
        false,
        "large deep-clone enum (>8 variants)",
    );

    // 16. Identity-preserved indirect local (borrowed + overwritten whole twice)
    let id_pres_fn = make_fn(
        vec![POINT, POINT],
        UNIT,
        vec![POINT, REF_MUT_POINT],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(pl(3, POINT), Rvalue::Use(op_move(1, POINT))),
                stmt_assign(
                    pl(4, REF_MUT_POINT),
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable,
                        place: pl(3, POINT),
                    },
                ),
                stmt_assign(pl(3, POINT), Rvalue::Use(op_move(2, POINT))),
            ],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &id_pres_fn,
        &opts,
        false,
        "identity-preserved indirect local",
    );

    // 17. Nested uninitialized field-by-field assembly (_0.p.x = 1)
    let nested_asm_fn = make_fn(
        vec![I32],
        BOX_STRUCT,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl_proj(
                    0,
                    vec![
                        Projection::Field {
                            field: FieldIdx(0),
                            ty: POINT,
                        },
                        Projection::Field {
                            field: FieldIdx(0),
                            ty: I32,
                        },
                    ],
                    I32,
                ),
                Rvalue::Use(op_copy(1, I32)),
            )],
            terminator: Terminator::Return,
        }],
    );
    assert_fallback(
        &interns,
        &nested_asm_fn,
        &opts,
        false,
        "nested uninitialized assembly",
    );
}

#[test]
fn diff_switch_i64_char_static_consts_and_loop_storage_live() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    // SwitchInt on i64 BigInt (including negative value)
    let sw_i64 = make_fn(
        vec![I64],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I64),
                    targets: vec![((-1i64 as u64) as u128, bb(1)), (0x1_0000_0000u128, bb(2))],
                    otherwise: bb(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(10, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(20, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(30, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("sw_i64", &sw_i64, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "sw_i64",
        &fast.js,
        &ref_js,
        "",
        "for (const x of [-2n, -1n, 0n, 0x100000000n, 0x100000001n]) check(x);",
    );

    // SwitchInt on char
    let sw_char = make_fn(
        vec![CHAR],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, CHAR),
                    targets: vec![
                        (u128::from('a' as u32), bb(1)),
                        (u128::from('🦀' as u32), bb(2)),
                    ],
                    otherwise: bb(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(1, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(2, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(3, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("sw_char", &sw_char, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "sw_char",
        &fast.js,
        &ref_js,
        "",
        "for (const c of [97, 98, 0x1f980, 0]) check(c);",
    );

    // ConstTree::Global static refs (boxed scalar static & indirect struct static) + empty Slice
    let stat_i32_name = interns.intern_str("STAT_I32");
    let stat_pt_name = interns.intern_str("STAT_PT");
    let stat_fn = make_fn(
        vec![],
        I32,
        vec![REF_MUT_I32, REF_MUT_POINT, REF_SLICE_I32, I32, I32, USIZE],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(1, REF_MUT_I32),
                    Rvalue::Use(Operand {
                        ty: REF_MUT_I32,
                        kind: OperandKind::Constant(Constant::Pointer {
                            target: GlobalReference::Static(StaticRef {
                                definition: dummy_def(700),
                                link_name: stat_i32_name,
                            }),
                            offset: 0,
                        }),
                    }),
                ),
                stmt_assign(
                    pl(2, REF_MUT_POINT),
                    Rvalue::Use(Operand {
                        ty: REF_MUT_POINT,
                        kind: OperandKind::Constant(Constant::Pointer {
                            target: GlobalReference::Static(StaticRef {
                                definition: dummy_def(701),
                                link_name: stat_pt_name,
                            }),
                            offset: 0,
                        }),
                    }),
                ),
                stmt_assign(
                    pl(3, REF_SLICE_I32),
                    Rvalue::Use(Operand {
                        ty: REF_SLICE_I32,
                        kind: OperandKind::Constant(Constant::Memory(ConstTree::Slice(vec![]))),
                    }),
                ),
                stmt_assign(
                    pl(4, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(1, vec![Projection::Deref], I32)),
                    }),
                ),
                stmt_assign(
                    pl(5, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            2,
                            vec![
                                Projection::Deref,
                                Projection::Field {
                                    field: FieldIdx(1),
                                    ty: I32,
                                },
                            ],
                            I32,
                        )),
                    }),
                ),
                stmt_assign(
                    pl(6, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(3, REF_SLICE_I32),
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(4, I32),
                        right: op_copy(5, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "stat_consts",
        &stat_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.refs.contains("STAT_I32"));
    assert!(fast.refs.contains("STAT_PT"));
    run_node_diff(
        "stat_consts",
        &fast.js,
        &ref_js,
        "const STAT_I32 = [11]; const STAT_PT = { x: 22, y: 33 };",
        "check();",
    );

    // StorageLive in a loop re-initializes an in-place assembled Point so iterations never alias.
    let loop_asm = make_fn(
        vec![],
        ARR_POINT_2,
        vec![USIZE, BOOL, POINT],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(1, USIZE), Rvalue::Use(op_scalar(0, USIZE)))],
                terminator: Terminator::Goto(bb(1)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(2, BOOL),
                    Rvalue::Binary {
                        op: BinaryOp::Lt,
                        left: op_copy(1, USIZE),
                        right: op_scalar(2, USIZE),
                    },
                )],
                terminator: Terminator::Switch {
                    discriminant: op_copy(2, BOOL),
                    targets: vec![(0, bb(3))],
                    otherwise: bb(2),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::StorageLive(LocalId(3)),
                    },
                    stmt_assign(
                        pl_proj(
                            3,
                            vec![Projection::Field {
                                field: FieldIdx(0),
                                ty: I32,
                            }],
                            I32,
                        ),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(1, USIZE),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl_proj(
                            3,
                            vec![Projection::Field {
                                field: FieldIdx(1),
                                ty: I32,
                            }],
                            I32,
                        ),
                        Rvalue::Use(op_scalar(100, I32)),
                    ),
                    stmt_assign(
                        pl_proj(0, vec![Projection::Index(LocalId(1))], POINT),
                        Rvalue::Use(op_move(3, POINT)),
                    ),
                    Statement {
                        kind: StatementKind::StorageDead(LocalId(3)),
                    },
                    stmt_assign(
                        pl(1, USIZE),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(1, USIZE),
                            right: op_scalar(1, USIZE),
                        },
                    ),
                ],
                terminator: Terminator::Goto(bb(1)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("loop_asm", &loop_asm, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "loop_asm",
        &fast.js,
        &ref_js,
        "",
        "const r = fast_fn(); if (r[0] === r[1] || r[0].x !== 0 || r[1].x !== 1) throw new Error('loop StorageLive aliased!'); check();",
    );
}

#[test]
fn diff_unwind_cleanup_resume_and_terminate() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    let might_throw = interns.intern_str("might_throw");
    let drop_pt = interns.intern_str("drop_point");
    let drop_pt2 = interns.intern_str("drop_point_2");

    // 1. Call + Unwind::Cleanup -> Drop::Direct -> UnwindResume (both track_panic_unwind=false & true)
    let call_cleanup = make_fn(
        vec![POINT, I32],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(800),
                        link_name: might_throw,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(0, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Cleanup(bb(2)),
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(1, POINT),
                    target: bb(3),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(801),
                        link_name: drop_pt,
                    }),
                },
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::UnwindResume,
            },
        ],
    );

    for track_unwind in [false, true] {
        let name = if track_unwind {
            "unwind_call_tracked"
        } else {
            "unwind_call_plain"
        };
        let (fast, ref_js) = run_both_ex(
            name,
            &call_cleanup,
            &interns,
            &opts,
            FastDevDiffOpts {
                track_panic_unwind: track_unwind,
                ..FastDevDiffOpts::default()
            },
        );
        assert!(fast.refs.contains("might_throw"));
        assert!(fast.refs.contains("drop_point"));
        assert!(fast.refs.contains("__rt"));
        assert!(fast.refs.contains("Error"));
        run_node_diff(
            name,
            &fast.js,
            &ref_js,
            r#"
const symErr = Symbol("err");
const objErr = { kind: "custom" };
let trace = [];
const origEnter = __rt.unwind_enter;
const origExit = __rt.unwind_exit;
__rt.unwind_enter = (e) => { trace.push(["enter", e]); return origEnter(e); };
__rt.unwind_exit = (e) => { trace.push(["exit", e]); return origExit(e); };
function drop_point(p) { trace.push(["drop", p.x, p.y]); p.x += 100; }
function might_throw(mode) {
  if (mode === 0) return 42;
  if (mode === 1) throw new Error("boom");
  if (mode === 2) throw undefined;
  if (mode === 3) throw null;
  if (mode === 4) throw symErr;
  if (mode === 5) throw objErr;
  if (mode === 6) __rt.js_abort("fatal abort");
  return mode;
}
function runOne(fn, mode) {
  trace = [];
  const pt = { x: 7, y: 9 };
  let threw = false, err = null, ret = null;
  try { ret = fn(pt, mode); } catch (e) { threw = true; err = e; }
  return { threw, err, ret, pt, trace };
}
"#,
            r#"
for (const mode of [0, 1, 2, 3, 4, 5, 6]) {
  const fr = runOne(fast_fn, mode);
  const rr = runOne(ref_fn, mode);
  if (fr.threw !== rr.threw) throw new Error(`mode=${mode} threw mismatch`);
  if (!fr.threw) {
    if (!deepEq(fr.ret, rr.ret)) throw new Error(`mode=${mode} ret mismatch`);
  } else if (mode === 1 || mode === 6) {
    if (String(fr.err) !== String(rr.err)) throw new Error(`mode=${mode} err msg mismatch`);
  } else {
    if (!Object.is(fr.err, rr.err)) throw new Error(`mode=${mode} err identity mismatch`);
  }
  if (!deepEq(fr.pt, rr.pt)) throw new Error(`mode=${mode} pt mismatch`);
  if (fr.trace.length !== rr.trace.length) throw new Error(`mode=${mode} trace len mismatch: ${JSON.stringify(fr.trace)} vs ${JSON.stringify(rr.trace)}`);
  for (let i = 0; i < fr.trace.length; i++) {
    if (fr.trace[i][0] !== rr.trace[i][0]) throw new Error(`mode=${mode} trace[${i}] mismatch`);
  }
  if (mode === 6 && fr.pt.x !== 7) throw new Error("abort must bypass cleanup");
  if (mode >= 1 && mode <= 5 && fr.pt.x !== 107) throw new Error("catchable error must run cleanup");
}
"#,
        );
    }

    // 2. Drop::Direct with Unwind::Cleanup -> second Drop::Direct -> UnwindTerminate(Abi)
    let drop_abi_term = make_fn(
        vec![POINT, POINT],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(1, POINT),
                    target: bb(1),
                    unwind: Unwind::Cleanup(bb(2)),
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(802),
                        link_name: drop_pt,
                    }),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(2, POINT),
                    target: bb(3),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(803),
                        link_name: drop_pt2,
                    }),
                },
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::UnwindTerminate(TerminateReason::Abi),
            },
        ],
    );
    let (fast, ref_js) = run_both_ex(
        "drop_abi_term",
        &drop_abi_term,
        &interns,
        &opts,
        FastDevDiffOpts {
            track_panic_unwind: true,
            ..FastDevDiffOpts::default()
        },
    );
    run_node_diff(
        "drop_abi_term",
        &fast.js,
        &ref_js,
        r#"
const hostErr = { host: true };
function drop_point(p) { if (p.x < 0) throw hostErr; p.x += 1; }
function drop_point_2(p) { p.y += 50; }
"#,
        r#"
check({ x: 3, y: 4 }, { x: 1, y: 2 });
let fErr, rErr;
const fp1 = { x: -1, y: 0 }, fp2 = { x: 1, y: 2 };
const rp1 = { x: -1, y: 0 }, rp2 = { x: 1, y: 2 };
try { fast_fn(fp1, fp2); } catch (e) { fErr = e; }
try { ref_fn(rp1, rp2); } catch (e) { rErr = e; }
if (!Object.is(fErr, hostErr) || !Object.is(rErr, hostErr)) throw new Error("Abi terminate must preserve hostErr");
if (!deepEq(fp2, rp2) || fp2.y !== 52) throw new Error("cleanup drop_point_2 did not match");
"#,
    );

    // 3. Assert with Unwind::Cleanup (LangCall catchable panic runs cleanup; Abort bypasses cleanup)
    let file_id = interns.intern_str("src/unwind.rs");
    let fact_id = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 12,
        col: 3,
    });
    let item_path = interns.intern_str("crate::assert_cleanup");
    let mut origins = OriginTable::empty(item_path);
    let o_term = origins.origins.push(Origin {
        kind: OriginKind::Terminator,
        source: Some(fact_id),
        local_name: None,
        inline_stack: vec![],
    });
    origins.terminators = IndexVec::from(vec![o_term; 4]);
    let assert_cleanup = make_fn(
        vec![BOOL, POINT],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Assert {
                    condition: op_copy(1, BOOL),
                    expected: true,
                    message: AssertMessage::DivisionByZero(op_scalar(0, I32)),
                    target: bb(1),
                    unwind: Unwind::Cleanup(bb(2)),
                    track_caller: CallerLocation::Site(fact_id),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(99, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: pl(2, POINT),
                    target: bb(3),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(804),
                        link_name: drop_pt,
                    }),
                },
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::UnwindResume,
            },
        ],
    );
    let panic_div =
        JsName::new("core$panicking$panic_const_div_by_zero$h1111111111111111".to_owned());
    let (fast_lang, ref_lang) = run_both_ex(
        "assert_cleanup_lang",
        &assert_cleanup,
        &interns,
        &opts,
        FastDevDiffOpts {
            origins: Some(&origins),
            deps: vec![panic_div.clone()],
            ..FastDevDiffOpts::default()
        },
    );
    assert!(fast_lang.refs.contains(panic_div.as_str()));
    run_node_diff(
        "assert_cleanup_lang",
        &fast_lang.js,
        &ref_lang,
        r#"
function core$panicking$panic_const_div_by_zero$h1111111111111111(loc) { throw { kind: "div0", loc }; }
function drop_point(p) { p.x += 10; }
"#,
        r#"
check(true, { x: 1, y: 2 });
let fErr, rErr;
const fp = { x: 1, y: 2 }, rp = { x: 1, y: 2 };
try { fast_fn(false, fp); } catch (e) { fErr = e; }
try { ref_fn(false, rp); } catch (e) { rErr = e; }
if (!deepEq(fErr, rErr) || fp.x !== 11 || rp.x !== 11) throw new Error("Assert LangCall cleanup mismatch");
"#,
    );
    // Without panic lang fn in deps -> AssertPlan::Abort -> bypasses cleanup
    let (fast_abort, ref_abort) = run_both_ex(
        "assert_cleanup_abort",
        &assert_cleanup,
        &interns,
        &opts,
        FastDevDiffOpts {
            origins: Some(&origins),
            ..FastDevDiffOpts::default()
        },
    );
    run_node_diff(
        "assert_cleanup_abort",
        &fast_abort.js,
        &ref_abort,
        "function drop_point(p) { p.x += 10; }",
        r#"
check(true, { x: 1, y: 2 });
let fThrew = false, rThrew = false;
const fp = { x: 1, y: 2 }, rp = { x: 1, y: 2 };
try { fast_fn(false, fp); } catch (_) { fThrew = true; }
try { ref_fn(false, rp); } catch (_) { rThrew = true; }
if (!fThrew || !rThrew || fp.x !== 1 || rp.x !== 1) throw new Error("Assert Abort must bypass cleanup");
"#,
    );

    // 4. FalseUnwind ignores imaginary unwind edge
    let false_unwind = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(1, I32)))],
                terminator: Terminator::FalseUnwind {
                    real: bb(1),
                    unwind: Unwind::Cleanup(bb(2)),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: true,
                statements: vec![],
                terminator: Terminator::UnwindResume,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "false_unwind",
        &false_unwind,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "false_unwind",
        &fast.js,
        &ref_js,
        "",
        "check(123); check(-5);",
    );
}

#[test]
fn diff_track_caller_and_spread_abi() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    let ref_loc = TypeId(600);
    interns
        .types
        .insert(ref_desc(ref_loc, LOCATION, false, PointerForm::Thin));

    let short_file = interns.intern_str("src/tc.rs");
    let short_fact = interns.intern_source_fact(SourceFact {
        file: short_file,
        line: 42,
        col: 7,
    });
    let long_path = "crates/some_deeply_nested_package/src/module/submodule/track_caller_file.rs";
    let long_file = interns.intern_str(long_path);
    let long_fact = interns.intern_source_fact(SourceFact {
        file: long_file,
        line: 99,
        col: 13,
    });

    let tc_callee_sym = interns.intern_str("tc_callee");
    let plain_callee_sym = interns.intern_str("plain_callee");
    let intr_caller_loc = interns.intern_str("caller_location");

    let mut items = ItemIndex::new();
    let tc_item = dummy_item(810);
    let plain_item = dummy_item(811);
    items.insert(
        tc_item,
        ItemEntry {
            name: "tc_callee".to_owned(),
            params: Some(2),
            result: Some(I32),
            arguments: vec![I32],
            caller_location: true,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    items.insert(
        plain_item,
        ItemEntry {
            name: "plain_callee".to_owned(),
            params: Some(1),
            result: Some(I32),
            arguments: vec![I32],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );

    // 1. #[track_caller] fn forwarding $loc via Forward, None (ItemIndex), and reading via caller_location intrinsic
    let mut tc_body = make_fn(
        vec![I32],
        I32,
        vec![I32, I32, ref_loc, U32, U32, I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: tc_item,
                        link_name: tc_callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, I32)],
                    destination: pl(2, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Forward,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: plain_item,
                        link_name: plain_callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(3, I32),
                    target: Some(bb(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: intr_caller_loc,
                        types: vec![],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(4, ref_loc),
                    target: Some(bb(3)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(5, U32),
                        Rvalue::Use(Operand {
                            ty: U32,
                            kind: OperandKind::Copy(pl_proj(
                                4,
                                vec![
                                    Projection::Deref,
                                    Projection::Field {
                                        field: FieldIdx(1),
                                        ty: U32,
                                    },
                                ],
                                U32,
                            )),
                        }),
                    ),
                    stmt_assign(
                        pl(6, U32),
                        Rvalue::Use(Operand {
                            ty: U32,
                            kind: OperandKind::Copy(pl_proj(
                                4,
                                vec![
                                    Projection::Deref,
                                    Projection::Field {
                                        field: FieldIdx(2),
                                        ty: U32,
                                    },
                                ],
                                U32,
                            )),
                        }),
                    ),
                    stmt_assign(
                        pl(7, I32),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(5, U32),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(3, I32),
                            right: op_copy(7, I32),
                        },
                    ),
                ],
                terminator: Terminator::Return,
            },
        ],
    );
    tc_body.signature.abi.caller_location = true;
    tc_body.signature.abi.parameters = 2;

    let (fast, ref_js) = run_both_ex(
        "tc_forwarder",
        &tc_body,
        &interns,
        &opts,
        FastDevDiffOpts {
            items: &items,
            ..FastDevDiffOpts::default()
        },
    );
    assert!(fast.refs.contains("tc_callee"));
    assert!(fast.refs.contains("plain_callee"));
    run_node_diff(
        "tc_forwarder",
        &fast.js,
        &ref_js,
        r#"
function tc_callee(x, loc) { return x + loc.line * 100 + loc.col + loc.file.length; }
function plain_callee(x) { if (arguments.length !== 1) throw new Error("plain_callee must not get $loc"); return x + 1; }
"#,
        r#"check(5, { file: "src/app.rs", line: 12, col: 4 });"#,
    );

    // 2. Non-track_caller caller passing inline Site and hoisted loc$h* Site
    let site_caller = make_fn(
        vec![I32],
        I32,
        vec![I32, I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: tc_item,
                        link_name: tc_callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, I32)],
                    destination: pl(2, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(short_fact),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: tc_item,
                        link_name: tc_callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(3, I32),
                    target: Some(bb(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(long_fact),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(3, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both_ex(
        "tc_site_caller",
        &site_caller,
        &interns,
        &opts,
        FastDevDiffOpts {
            items: &items,
            ..FastDevDiffOpts::default()
        },
    );
    assert!(fast.js.contains(long_path));
    run_node_diff(
        "tc_site_caller",
        &fast.js,
        &ref_js,
        "function tc_callee(x, loc) { return x + loc.line * 10 + loc.col + loc.file.length; }",
        "check(1); check(-7);",
    );

    // 3. abi.spread (0-arg ZST tuple, 2-arg tuple, and combined spread + caller_location)
    let mut spread0 = make_fn(
        vec![I32, UNIT],
        I32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(1, I32)))],
            terminator: Terminator::Return,
        }],
    );
    spread0.signature.abi.spread = Some(SpreadArgument {
        local: LocalId(2),
        arity: 0,
    });
    spread0.signature.abi.parameters = 1;
    let (fast, ref_js) = run_both("spread0", &spread0, &interns, None, &opts, false, vec![]);
    run_node_diff("spread0", &fast.js, &ref_js, "", "check(77);");

    let mut spread2_tc = make_fn(
        vec![I32, PAIR_I32],
        I32,
        vec![I32, I32, I32, I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(3, I32),
                        Rvalue::Use(Operand {
                            ty: I32,
                            kind: OperandKind::Copy(pl_proj(
                                2,
                                vec![Projection::Field {
                                    field: FieldIdx(0),
                                    ty: I32,
                                }],
                                I32,
                            )),
                        }),
                    ),
                    stmt_assign(
                        pl(4, I32),
                        Rvalue::Use(Operand {
                            ty: I32,
                            kind: OperandKind::Copy(pl_proj(
                                2,
                                vec![Projection::Field {
                                    field: FieldIdx(1),
                                    ty: I32,
                                }],
                                I32,
                            )),
                        }),
                    ),
                    stmt_assign(
                        pl(5, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(1, I32),
                            right: op_copy(3, I32),
                        },
                    ),
                    stmt_assign(
                        pl(6, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(5, I32),
                            right: op_copy(4, I32),
                        },
                    ),
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: tc_item,
                        link_name: tc_callee_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(6, I32)],
                    destination: pl(0, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Forward,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    spread2_tc.signature.abi.spread = Some(SpreadArgument {
        local: LocalId(2),
        arity: 2,
    });
    spread2_tc.signature.abi.caller_location = true;
    spread2_tc.signature.abi.parameters = 4;
    let (fast, ref_js) = run_both_ex(
        "spread2_tc",
        &spread2_tc,
        &interns,
        &opts,
        FastDevDiffOpts {
            items: &items,
            ..FastDevDiffOpts::default()
        },
    );
    run_node_diff(
        "spread2_tc",
        &fast.js,
        &ref_js,
        "function tc_callee(x, loc) { return x * 100 + loc.line; }",
        r#"check(1, 2, 3, { file: "a.rs", line: 55, col: 1 });"#,
    );
}

#[test]
fn diff_raw_pointers_transmute_ptr2ptr_and_offset() {
    let mut interns = build_world();
    let opts = dev_opts();

    let raw_desc = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| {
        let mut d = desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = JsShape::Pointer(form);
        d
    };

    let raw_i32 = TypeId(610);
    let raw_mut_i32 = TypeId(611);
    let raw_u8 = TypeId(612);
    let raw_mut_i8 = TypeId(613);
    let raw_unit = TypeId(614);
    let raw_point = TypeId(615);
    let raw_mut_point = TypeId(616);
    let raw_slice_i32 = TypeId(617);
    let raw_slice_u8 = TypeId(618);
    let raw_arr_i32_4 = TypeId(619);
    let raw_str = TypeId(620);
    let raw_opt = TypeId(621);
    let header_ty = TypeId(622);
    let raw_header = TypeId(623);
    let arr_i32_0 = TypeId(624);
    let ref_arr_i32_0 = TypeId(625);
    let ptr_holder = TypeId(626);
    let ref_point = TypeId(627);

    interns
        .types
        .insert(raw_desc(raw_i32, I32, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_mut_i32, I32, true, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_u8, U8, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_mut_i8, I8, true, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_unit, UNIT, false, PointerForm::Thin));
    interns
        .types
        .insert(raw_desc(raw_point, POINT, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_mut_point, POINT, true, PointerForm::Slot));
    interns.types.insert(raw_desc(
        raw_slice_i32,
        SLICE_I32,
        false,
        PointerForm::FatSlice,
    ));
    interns.types.insert(raw_desc(
        raw_slice_u8,
        SLICE_U8,
        false,
        PointerForm::FatSlice,
    ));
    interns
        .types
        .insert(raw_desc(raw_arr_i32_4, ARR_I32_4, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_str, STR, false, PointerForm::FatSlice));
    interns
        .types
        .insert(raw_desc(raw_opt, OPT_I32, true, PointerForm::Slot));
    interns
        .types
        .insert(ref_desc(ref_point, POINT, false, PointerForm::Thin));

    // Non-homogeneous struct Header { tag: u8 (off 0), val: i32 (off 4) } for field_ptr tests
    let s_hdr = interns.intern_str("Header");
    let s_tag = interns.intern_str("tag");
    let s_val = interns.intern_str("val");
    let hdr_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_tag),
            ty: U8,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: I32,
            offset: 4,
        },
    ];
    let mut hdr = desc(
        header_ty,
        TypeKind::Adt {
            def: dummy_def(622),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hdr,
                fields: IndexVec::from(hdr_fields),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    hdr.name = Some(s_hdr);
    hdr.js.is_indirect = true;
    hdr.js.needs_clone = true;
    interns.types.insert(hdr);
    interns
        .types
        .insert(raw_desc(raw_header, header_ty, false, PointerForm::Slot));

    // Empty array [i32; 0] and &[i32; 0]
    let mut arr0 = desc(
        arr_i32_0,
        TypeKind::Array {
            element: I32,
            length: 0,
        },
        0,
    );
    arr0.layout = LayoutFacts::sized(0, NonZeroU64::new(4).unwrap());
    interns.types.insert(arr0);
    interns
        .types
        .insert(ref_desc(ref_arr_i32_0, arr_i32_0, false, PointerForm::Thin));

    // Struct holding a RawPointer field (like Vec/String/NonNull)
    let s_holder = interns.intern_str("PtrHolder");
    let s_ptr = interns.intern_str("ptr");
    let s_len = interns.intern_str("len");
    let hfields = vec![
        fd(FieldKey::Name(s_ptr), raw_u8),
        fd(FieldKey::Name(s_len), USIZE),
    ];
    let mut holder = desc(
        ptr_holder,
        TypeKind::Adt {
            def: dummy_def(626),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(hfields),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    holder.name = Some(s_holder);
    holder.js.is_indirect = true;
    holder.js.needs_clone = true;
    interns.types.insert(holder);

    // 1. Struct containing RawPointer field passed and returned cleanly
    let holder_fn = make_fn(
        vec![ptr_holder],
        USIZE,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, USIZE),
                Rvalue::Use(Operand {
                    ty: USIZE,
                    kind: OperandKind::Copy(pl_proj(
                        1,
                        vec![Projection::Field {
                            field: FieldIdx(1),
                            ty: USIZE,
                        }],
                        USIZE,
                    )),
                }),
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "holder_len",
        &holder_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "holder_len",
        &fast.js,
        &ref_js,
        "",
        "check({ ptr: { $b: [1, 2], $o: 0 }, len: 2 });",
    );

    // 2. Rvalue::RawPointer (boxed local, indirect __rt.box, field_ptr, owned $f:1, slice, str, unit)
    let raw_ops_fn = make_fn(
        vec![I32, POINT, BOX_STRUCT, raw_header, REF_SLICE_I32, REF_STR],
        I32,
        vec![
            raw_mut_i32,
            raw_point,
            raw_point,
            raw_i32,
            raw_slice_i32,
            raw_str,
            UNIT,
            raw_unit,
            I32,
            I32,
            I32,
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // &raw mut local_i32; *p = 11
                stmt_assign(
                    pl(7, raw_mut_i32),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Mutable,
                        place: pl(1, I32),
                    },
                ),
                stmt_assign(
                    pl_proj(7, vec![Projection::Deref], I32),
                    Rvalue::Use(op_scalar(11, I32)),
                ),
                // &raw const local_point (__rt.box)
                stmt_assign(
                    pl(8, raw_point),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl(2, POINT),
                    },
                ),
                // &raw const box_struct.p ({ $b, $o: "p", $f: 1 })
                stmt_assign(
                    pl(9, raw_point),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(
                            3,
                            vec![Projection::Field {
                                field: FieldIdx(0),
                                ty: POINT,
                            }],
                            POINT,
                        ),
                    },
                ),
                // &raw const (*raw_header).val (__rt.field_ptr with offset 4)
                stmt_assign(
                    pl(10, raw_i32),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(
                            4,
                            vec![
                                Projection::Deref,
                                Projection::Field {
                                    field: FieldIdx(1),
                                    ty: I32,
                                },
                            ],
                            I32,
                        ),
                    },
                ),
                // &raw const *slice_i32 and &raw const *str_ref and &raw const unit
                stmt_assign(
                    pl(11, raw_slice_i32),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(5, vec![Projection::Deref], SLICE_I32),
                    },
                ),
                stmt_assign(
                    pl(12, raw_str),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(6, vec![Projection::Deref], STR),
                    },
                ),
                stmt_assign(
                    pl(14, raw_unit),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl(13, UNIT),
                    },
                ),
                // Read back through raw pointers: local_i32 + (*p8).x + (*p9).y + (*p10)
                stmt_assign(
                    pl(15, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            8,
                            vec![
                                Projection::Deref,
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: I32,
                                },
                            ],
                            I32,
                        )),
                    }),
                ),
                stmt_assign(
                    pl(16, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            9,
                            vec![
                                Projection::Deref,
                                Projection::Field {
                                    field: FieldIdx(1),
                                    ty: I32,
                                },
                            ],
                            I32,
                        )),
                    }),
                ),
                stmt_assign(
                    pl(17, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(10, vec![Projection::Deref], I32)),
                    }),
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(1, I32),
                        right: op_copy(15, I32),
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(0, I32),
                        right: op_copy(16, I32),
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(0, I32),
                        right: op_copy(17, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both("raw_ops", &raw_ops_fn, &interns, None, &opts, false, vec![]);
    assert!(fast.refs.contains("__rt"));
    run_node_diff(
        "raw_ops",
        &fast.js,
        &ref_js,
        "",
        r#"
check(
  1,
  { x: 20, y: 30 },
  { p: { x: 4, y: 50 }, tag: 9 },
  { $b: [{ tag: 7, val: 100 }], $o: 0 },
  { $b: [1, 2, 3], $o: 0, $l: 3 },
  "hello"
);
"#,
    );

    // 3. Raw Deref writes (IndirectSlot __rt.put, ByteSlot __rt.write_byte) & enum downcast
    let raw_deref_fn = make_fn(
        vec![raw_mut_point, raw_mut_i8, raw_opt, POINT],
        I32,
        vec![I8, I32, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // *raw_mut_point = pt (__rt.put)
                stmt_assign(
                    pl_proj(1, vec![Projection::Deref], POINT),
                    Rvalue::Use(op_move(4, POINT)),
                ),
                // *raw_mut_i8 = -7 (__rt.write_byte)
                stmt_assign(
                    pl_proj(2, vec![Projection::Deref], I8),
                    Rvalue::Use(op_scalar((-7i8 as u8) as u128, I8)),
                ),
                // Read back *raw_mut_i8
                stmt_assign(
                    pl(5, I8),
                    Rvalue::Use(Operand {
                        ty: I8,
                        kind: OperandKind::Copy(pl_proj(2, vec![Projection::Deref], I8)),
                    }),
                ),
                // Read enum downcast field through *mut Option<i32>
                stmt_assign(
                    pl(6, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(
                            3,
                            vec![
                                Projection::Deref,
                                Projection::Downcast {
                                    variant: VariantIdx(1),
                                },
                                Projection::Field {
                                    field: FieldIdx(0),
                                    ty: I32,
                                },
                            ],
                            I32,
                        )),
                    }),
                ),
                stmt_assign(
                    pl(7, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(5, I8),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(6, I32),
                        right: op_copy(7, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "raw_deref",
        &raw_deref_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "raw_deref",
        &fast.js,
        &ref_js,
        "",
        r#"
check(
  { $b: [{ x: 0, y: 0 }], $o: 0 },
  { $b: [0], $o: 0 },
  { $b: [{ $t: "Some", _0: 50 }], $o: 0 },
  { x: 9, y: 8 }
);
"#,
    );

    // 4. BinaryOp::Offset (ZST size==0, byte size==1 preserving $s, i32 size==4 + count==0 guard)
    let offset_fn = make_fn(
        vec![raw_unit, raw_u8, raw_i32, ISIZE],
        I32,
        vec![raw_unit, raw_u8, raw_i32, U8, I32, I32],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(5, raw_unit),
                    Rvalue::Binary {
                        op: BinaryOp::Offset,
                        left: op_copy(1, raw_unit),
                        right: op_copy(4, ISIZE),
                    },
                ),
                stmt_assign(
                    pl(6, raw_u8),
                    Rvalue::Binary {
                        op: BinaryOp::Offset,
                        left: op_copy(2, raw_u8),
                        right: op_copy(4, ISIZE),
                    },
                ),
                stmt_assign(
                    pl(7, raw_i32),
                    Rvalue::Binary {
                        op: BinaryOp::Offset,
                        left: op_copy(3, raw_i32),
                        right: op_copy(4, ISIZE),
                    },
                ),
                stmt_assign(
                    pl(8, U8),
                    Rvalue::Use(Operand {
                        ty: U8,
                        kind: OperandKind::Copy(pl_proj(6, vec![Projection::Deref], U8)),
                    }),
                ),
                stmt_assign(
                    pl(9, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(7, vec![Projection::Deref], I32)),
                    }),
                ),
                stmt_assign(
                    pl(10, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(8, U8),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(9, I32),
                        right: op_copy(10, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "ptr_offset",
        &offset_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "ptr_offset",
        &fast.js,
        &ref_js,
        "",
        r#"
for (const off of [0, 1, 2]) {
  check(1, { $b: [10, 20, 30], $o: 0 }, { $b: [100, 200, 300], $o: 0 }, off);
}
"#,
    );

    // 5. CastKind::PtrToPtr + PointerCoercion (as_ptr, empty array, ArrayToPointer, erase/thin)
    let ptr_casts_fn = make_fn(
        vec![raw_slice_i32, raw_arr_i32_4, raw_opt, ref_arr_i32_0],
        I32,
        vec![
            raw_i32,
            raw_i32,
            raw_unit,
            raw_i32,
            raw_unit,
            raw_mut_i8,
            REF_SLICE_I32,
            I32,
            I32,
            I32,
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // *const [i32] -> *const i32
                stmt_assign(
                    pl(5, raw_i32),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(1, raw_slice_i32),
                        result: raw_i32,
                    },
                ),
                // *const [i32; 4] -> *const i32 (ArrayToPointer)
                stmt_assign(
                    pl(6, raw_i32),
                    Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: op_copy(2, raw_arr_i32_4),
                        result: raw_i32,
                    },
                ),
                // *const i32 -> *const () (__rt.erase) -> *const i32 (__rt.thin)
                stmt_assign(
                    pl(7, raw_unit),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(5, raw_i32),
                        result: raw_unit,
                    },
                ),
                stmt_assign(
                    pl(8, raw_i32),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(7, raw_unit),
                        result: raw_i32,
                    },
                ),
                // *mut Option<i32> -> *const () (__rt.erase_indirect) -> *mut i8 (__rt.thin signed_byte)
                stmt_assign(
                    pl(9, raw_unit),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(3, raw_opt),
                        result: raw_unit,
                    },
                ),
                stmt_assign(
                    pl(10, raw_mut_i8),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(9, raw_unit),
                        result: raw_mut_i8,
                    },
                ),
                // &[i32; 0] -> &[i32]
                stmt_assign(
                    pl(11, REF_SLICE_I32),
                    Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: op_copy(4, ref_arr_i32_0),
                        result: REF_SLICE_I32,
                    },
                ),
                stmt_assign(
                    pl(12, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(8, vec![Projection::Deref], I32)),
                    }),
                ),
                stmt_assign(
                    pl(13, I32),
                    Rvalue::Use(Operand {
                        ty: I32,
                        kind: OperandKind::Copy(pl_proj(6, vec![Projection::Deref], I32)),
                    }),
                ),
                stmt_assign(
                    pl(14, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(12, I32),
                        right: op_copy(13, I32),
                    },
                ),
                stmt_assign(pl(0, I32), Rvalue::Use(op_copy(14, I32))),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "ptr_casts",
        &ptr_casts_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "ptr_casts",
        &fast.js,
        &ref_js,
        "",
        r#"
check(
  { $b: [42, 43], $o: 0, $l: 2 },
  { $b: [[7, 8, 9, 10]], $o: 0 },
  { $b: [{ $t: "None" }], $o: 0 },
  undefined
);
"#,
    );

    // 6. CastKind::Transmute (peeled, int<->int, bool<->u8, char<->u32, Number enum<->i8,
    //    FnPtr->FnPtr, int<->ptr __rt.addr, preserve_ref &Point->*const (), *const [u8]->&[u8])
    let transmute_ok = make_fn(
        vec![
            WRAP_I32,
            BOOL,
            CHAR,
            SIGN_NUM,
            FNPTR_I32,
            ref_point,
            raw_slice_u8,
            ISIZE,
        ],
        I32,
        vec![
            I32,
            U32,
            U8,
            BOOL,
            U32,
            CHAR,
            I8,
            SIGN_NUM,
            FNPTR_I32,
            raw_unit,
            USIZE,
            raw_i32,
            REF_SLICE_U8,
            UNIT,
            USIZE,
            I32,
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                // WrapI32 -> i32 -> u32
                stmt_assign(
                    pl(9, I32),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(1, WRAP_I32),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(10, U32),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(9, I32),
                        result: U32,
                    },
                ),
                // bool -> u8 -> bool
                stmt_assign(
                    pl(11, U8),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(2, BOOL),
                        result: U8,
                    },
                ),
                stmt_assign(
                    pl(12, BOOL),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(11, U8),
                        result: BOOL,
                    },
                ),
                // char -> u32 -> char
                stmt_assign(
                    pl(13, U32),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(3, CHAR),
                        result: U32,
                    },
                ),
                stmt_assign(
                    pl(14, CHAR),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(13, U32),
                        result: CHAR,
                    },
                ),
                // Sign <-> i8
                stmt_assign(
                    pl(15, I8),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(4, SIGN_NUM),
                        result: I8,
                    },
                ),
                stmt_assign(
                    pl(16, SIGN_NUM),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(15, I8),
                        result: SIGN_NUM,
                    },
                ),
                // FnPtr -> FnPtr
                stmt_assign(
                    pl(17, FNPTR_I32),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(5, FNPTR_I32),
                        result: FNPTR_I32,
                    },
                ),
                // &Point -> *const () (preserve_ref)
                stmt_assign(
                    pl(18, raw_unit),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(6, ref_point),
                        result: raw_unit,
                    },
                ),
                // *const () -> usize (__rt.addr)
                stmt_assign(
                    pl(19, USIZE),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(18, raw_unit),
                        result: USIZE,
                    },
                ),
                // *const [u8] -> &[u8] (__rt.byte_slice_ref)
                stmt_assign(
                    pl(21, REF_SLICE_U8),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(7, raw_slice_u8),
                        result: REF_SLICE_U8,
                    },
                ),
                // i32 -> () (ZST target)
                stmt_assign(
                    pl(22, UNIT),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(9, I32),
                        result: UNIT,
                    },
                ),
                // len of &[u8]
                stmt_assign(
                    pl(23, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(21, REF_SLICE_U8),
                    },
                ),
                stmt_assign(
                    pl(24, I32),
                    Rvalue::Cast {
                        kind: CastKind::IntToInt,
                        value: op_copy(23, USIZE),
                        result: I32,
                    },
                ),
                stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(9, I32),
                        right: op_copy(24, I32),
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "transmute_ok",
        &transmute_ok,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "transmute_ok",
        &fast.js,
        &ref_js,
        "function fn_dummy(x) { return x; }",
        r#"
const pt = { x: 1, y: 2 };
const sl = { $b: [65, 66, 67], $o: 0, $l: 3 };
const fr = fast_fn(-5, true, 97, -1, fn_dummy, pt, sl, -4);
const rr = ref_fn(-5, true, 97, -1, fn_dummy, pt, sl, -4);
if (fr !== rr || fr !== -2) throw new Error(`transmute_ok mismatch: ${fr} vs ${rr}`);
"#,
    );

    // 7. `isize -> *const i32` transmute MUST fall back to SSA so `__rt.resolve_addr` restores
    //    live pointer provenance instead of returning a bare integer.
    let transmute_int_to_raw = make_fn(
        vec![ISIZE],
        raw_i32,
        vec![],
        vec![BasicBlock {
            statements: vec![stmt_assign(
                pl(0, raw_i32),
                Rvalue::Cast {
                    kind: CastKind::Transmute,
                    value: op_copy(1, ISIZE),
                    result: raw_i32,
                },
            )],
            terminator: Terminator::Return,
            cleanup: false,
        }],
    );
    let empty_items = ItemIndex::default();
    let empty_drops = DropGlueIndex::default();
    let empty_links = BTreeMap::new();
    let fb_name = JsName::new("transmute_int_to_raw".to_owned());
    let fb_outcome = try_lower_fn(&FastDevInput {
        name: &fb_name,
        body: &transmute_int_to_raw,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &empty_items,
        drop_glue: &empty_drops,
        opts: &opts,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &empty_links,
    });
    assert!(
        matches!(fb_outcome, FastDevOutcome::Fallback),
        "isize -> *const i32 transmute must decline fast_dev and fall back to SSA ResolveAddr"
    );
}

#[test]
fn diff_virtual_intrinsics_runtime_and_standard_semantic() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    let dyn_trait = TypeId(640);
    let mut dyn_d = desc(
        dyn_trait,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                dummy_def(640),
            )),
            auto: vec![],
        },
        0,
    );
    dyn_d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(dyn_d);

    let ref_dyn = TypeId(641);
    interns
        .types
        .insert(ref_desc(ref_dyn, dyn_trait, false, PointerForm::FatDyn));
    let raw_dyn = TypeId(642);
    let mut rd_d = desc(
        raw_dyn,
        TypeKind::RawPointer {
            pointee: dyn_trait,
            mutable: false,
        },
        8,
    );
    rd_d.js.shape = JsShape::Pointer(PointerForm::FatDyn);
    interns.types.insert(rd_d);

    let file_id = interns.intern_str("src/virt.rs");
    let fact_id = interns.intern_source_fact(SourceFact {
        file: file_id,
        line: 88,
        col: 5,
    });

    // 1. Callee::Virtual (including &*dyn reborrow, &raw const *dyn, and #[track_caller] Site)
    let virt_fn = make_fn(
        vec![ref_dyn, I32],
        I32,
        vec![ref_dyn, raw_dyn, I32, I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(3, ref_dyn),
                        Rvalue::Reference {
                            kind: BorrowKind::Shared,
                            place: pl_proj(1, vec![Projection::Deref], dyn_trait),
                        },
                    ),
                    stmt_assign(
                        pl(4, raw_dyn),
                        Rvalue::RawPointer {
                            kind: RawPointerKind::Const,
                            place: pl_proj(1, vec![Projection::Deref], dyn_trait),
                        },
                    ),
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Virtual {
                        slot: 3,
                        receiver: ref_dyn,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(3, ref_dyn), op_copy(2, I32)],
                    destination: pl(5, I32),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Virtual {
                        slot: 4,
                        receiver: ref_dyn,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, ref_dyn), op_copy(5, I32)],
                    destination: pl(6, I32),
                    target: Some(bb(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(fact_id),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(6, I32)))],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "virt_dispatch",
        &virt_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "virt_dispatch",
        &fast.js,
        &ref_js,
        r#"
const vt = [null, 4, 4, (self, x) => self.base + x, (self, x, loc) => self.base + x + loc.line];
const dynObj = { $p: { base: 10 }, $m: vt };
"#,
        r#"
const fr = fast_fn(dynObj, 5);
const rr = ref_fn(dynObj, 5);
if (fr !== rr || fr !== 113) throw new Error(`virt_dispatch mismatch: ${fr} vs ${rr}`);
"#,
    );

    // 2. Safe Callee::Intrinsic battery
    let intr = |interns: &mut Interns, s: &str, types: Vec<TypeId>| Callee::Intrinsic {
        name: interns.intern_str(s),
        types,
        fallback: None,
    };
    let c_cold = intr(&mut interns, "cold_path", vec![]);
    let c_assume = intr(&mut interns, "assume", vec![]);
    let c_forget = intr(&mut interns, "forget", vec![I32]);
    let c_inhab = intr(&mut interns, "assert_inhabited", vec![I32]);
    let c_likely = intr(&mut interns, "likely", vec![]);
    let c_bb = intr(&mut interns, "black_box", vec![I32]);
    let c_sel = intr(&mut interns, "select_unpredictable", vec![I32]);
    let c_known = intr(&mut interns, "is_val_statically_known", vec![I32]);
    let c_ub = intr(&mut interns, "ub_checks", vec![]);
    let c_ovf = intr(&mut interns, "overflow_checks", vec![]);
    let c_ovf_on = intr(&mut interns, "overflow_checks_on", vec![]);
    let c_sz = intr(&mut interns, "size_of", vec![POINT]);
    let c_al = intr(&mut interns, "align_of", vec![POINT]);
    let c_vc = intr(&mut interns, "variant_count", vec![COLOR_TAG]);
    let c_nd = intr(&mut interns, "needs_drop", vec![POINT]);

    let intr_battery = make_fn(
        vec![BOOL, I32, I32],
        I32,
        vec![
            UNIT, BOOL, I32, I32, BOOL, BOOL, BOOL, BOOL, USIZE, USIZE, USIZE, BOOL, I32,
        ],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_cold,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(4, UNIT),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_assume,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, BOOL)],
                    destination: pl(4, UNIT),
                    target: Some(bb(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_forget,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(4, UNIT),
                    target: Some(bb(3)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_inhab,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(4, UNIT),
                    target: Some(bb(4)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_likely,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, BOOL)],
                    destination: pl(5, BOOL),
                    target: Some(bb(5)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_bb,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(6, I32),
                    target: Some(bb(6)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_sel,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(5, BOOL), op_copy(6, I32), op_copy(3, I32)],
                    destination: pl(7, I32),
                    target: Some(bb(7)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_known,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(8, BOOL),
                    target: Some(bb(8)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_ub,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(9, BOOL),
                    target: Some(bb(9)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_ovf,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(10, BOOL),
                    target: Some(bb(10)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_ovf_on,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(11, BOOL),
                    target: Some(bb(11)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_sz,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(12, USIZE),
                    target: Some(bb(12)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_al,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(13, USIZE),
                    target: Some(bb(13)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_vc,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(14, USIZE),
                    target: Some(bb(14)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_nd,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(15, BOOL),
                    target: Some(bb(15)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(16, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(7, I32),
                            right: op_scalar(0, I32),
                        },
                    ),
                    // Combine sz + al + vc + ovf_on - ub - known - ovf - nd
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(12, USIZE),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(0, I32),
                            right: op_copy(16, I32),
                        },
                    ),
                    stmt_assign(
                        pl(16, I32),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(13, USIZE),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(0, I32),
                            right: op_copy(16, I32),
                        },
                    ),
                    stmt_assign(
                        pl(16, I32),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(14, USIZE),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(0, I32),
                            right: op_copy(16, I32),
                        },
                    ),
                    stmt_assign(
                        pl(16, I32),
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: op_copy(11, BOOL),
                            result: I32,
                        },
                    ),
                    stmt_assign(
                        pl(0, I32),
                        Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: op_copy(0, I32),
                            right: op_copy(16, I32),
                        },
                    ),
                ],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "intr_battery",
        &intr_battery,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "intr_battery",
        &fast.js,
        &ref_js,
        "",
        "check(true, 100, 200); check(false, 100, 200);",
    );

    // 3. Diverging intrinsics (assert_inhabited::<Never>, abort, unreachable) + Callee::Runtime
    let c_uninhab = intr(&mut interns, "assert_inhabited", vec![NEVER]);
    let c_abort = intr(&mut interns, "abort", vec![]);
    let c_unreach = intr(&mut interns, "unreachable", vec![]);
    let rt_abort = interns.intern_str("js_abort");
    let diverge_fn = make_fn(
        vec![I32],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![(0, bb(1)), (1, bb(2)), (2, bb(3))],
                    otherwise: bb(4),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_uninhab.clone(),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_abort.clone(),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_unreach.clone(),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Runtime {
                        member: rt_abort,
                        sysroot: false,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(file_id)),
                    }],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
        ],
    );
    // Under ByteStr, Callee::Runtime receiving &str must fail closed.
    let empty_items = ItemIndex::new();
    let empty_dg = DropGlueIndex::new();
    let empty_lt = BTreeMap::new();
    let bstr_diverge = try_lower_fn(&FastDevInput {
        name: &JsName::new("diverge_ops_bstr".to_owned()),
        body: &diverge_fn,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &empty_items,
        drop_glue: &empty_dg,
        opts: &opts,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &empty_lt,
    });
    assert!(matches!(bstr_diverge, FastDevOutcome::Fallback));

    // Modes 0..=2 (uninhabited / abort / unreachable) lower cleanly in fast_dev under ByteStr.
    let diverge_no_str = make_fn(
        vec![I32],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![(0, bb(1)), (1, bb(2))],
                    otherwise: bb(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_uninhab,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_abort,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: c_unreach,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, UNIT),
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "diverge_ops",
        &diverge_no_str,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.refs.contains("__rt"));
    assert!(fast.refs.contains("Error"));
    run_node_diff(
        "diverge_ops",
        &fast.js,
        &ref_js,
        "",
        r#"
for (const mode of [0, 1, 2]) {
  let fe, re;
  try { fast_fn(mode); } catch (e) { fe = e; }
  try { ref_fn(mode); } catch (e) { re = e; }
  if (!fe || !re || !__rt.is_abort(fe) || !__rt.is_abort(re)) {
    throw new Error(`mode=${mode} must throw abort error`);
  }
}
"#,
    );

    // 4. BodySemantic::Standard(VecNew) lowers cleanly in dev
    let mut std_fn = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: op_copy(1, I32),
                    right: op_scalar(1, I32),
                },
            )],
            terminator: Terminator::Return,
        }],
    );
    std_fn.semantic = BodySemantic::Standard(StandardOperation::VecNew);
    let (fast, ref_js) = run_both("std_vec_new", &std_fn, &interns, None, &opts, false, vec![]);
    run_node_diff("std_vec_new", &fast.js, &ref_js, "", "check(0); check(41);");
}

#[test]
fn diff_nested_enum_clone_does_not_hoist_out_of_variant_guard() {
    let mut interns = build_world();
    let opts = dev_opts();

    // Outer tagged enum `Outer::None | Outer::Some(ResPointU8)` where `ResPointU8` is a
    // tagged enum needing deep clone (`Ok(Point) | Err(u8)`). Copying `Outer` must NOT hoist
    // `_1._0._0` outside `_1.TAG === "Some"`, or `Outer::None` throws
    // `TypeError: Cannot read properties of undefined (reading '_0')`.
    let outer_name = interns.intern_str("Outer");
    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let outer_ty = TypeId(701);
    let mut outer_desc = desc(
        outer_ty,
        TypeKind::Adt {
            def: dummy_def(701),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(v_none, vec![], 0),
                    vd(v_some, vec![fd(FieldKey::Name(f0), RES_POINT_U8)], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
    );
    outer_desc.name = Some(outer_name);
    outer_desc.js.needs_clone = true;
    outer_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(outer_desc);

    let clone_nested = make_fn(
        vec![outer_ty],
        outer_ty,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, outer_ty),
                Rvalue::Use(op_copy(1, outer_ty)),
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "clone_nested_enum",
        &clone_nested,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "clone_nested_enum",
        &fast.js,
        &ref_js,
        "",
        r#"
check({ TAG: "None" });
check({ TAG: "Some", _0: { TAG: "Err", _0: 7 } });
const orig = { TAG: "Some", _0: { TAG: "Ok", _0: { x: 10, y: 20 } } };
check(orig);
const cloned = fast_fn(orig);
orig._0._0.x = 999;
if (cloned._0._0.x !== 10) {
  throw new Error("deep clone aliased inner struct field");
}
"#,
    );
}

#[test]
fn diff_fat_str_parity() {
    let mut interns = build_world();
    let opts = dev_opts();
    let bb = mires_object::jir::semantic::BlockId;

    let raw_desc = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| {
        let size = if form == PointerForm::FatSlice { 8 } else { 4 };
        let mut d = desc(id, TypeKind::RawPointer { pointee, mutable }, size);
        d.js.shape = JsShape::Pointer(form);
        d
    };

    let ref_ref_str = TypeId(710);
    let raw_str = TypeId(711);
    let raw_mut_str = TypeId(712);
    let raw_slice_u8 = TypeId(713);
    let raw_u8 = TypeId(714);
    let raw_unit = TypeId(715);
    let str_holder = TypeId(716);
    let opt_str = TypeId(717);
    let res_str_i32 = TypeId(718);
    let tuple_pair_str = TypeId(719);

    interns
        .types
        .insert(ref_desc(ref_ref_str, REF_STR, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_str, STR, false, PointerForm::FatSlice));
    interns
        .types
        .insert(raw_desc(raw_mut_str, STR, true, PointerForm::FatSlice));
    interns.types.insert(raw_desc(
        raw_slice_u8,
        SLICE_U8,
        false,
        PointerForm::FatSlice,
    ));
    interns
        .types
        .insert(raw_desc(raw_u8, U8, false, PointerForm::Slot));
    interns
        .types
        .insert(raw_desc(raw_unit, UNIT, false, PointerForm::Thin));

    // Struct StrHolder { text: &str, count: u32 }
    let s_holder = interns.intern_str("StrHolder");
    let s_text = interns.intern_str("text");
    let s_count = interns.intern_str("count");
    let holder_fields = vec![
        fd(FieldKey::Name(s_text), REF_STR),
        FieldDescriptor {
            key: FieldKey::Name(s_count),
            ty: U32,
            offset: 4,
        },
    ];
    let mut holder_desc = desc(
        str_holder,
        TypeKind::Adt {
            def: dummy_def(716),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(holder_fields),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    holder_desc.name = Some(s_holder);
    holder_desc.js.is_indirect = true;
    holder_desc.js.needs_clone = true;
    interns.types.insert(holder_desc);

    // Option<&str> (Tag { fieldless: false } in dev)
    let s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let mut opt_str_desc = desc(
        opt_str,
        TypeKind::Adt {
            def: dummy_def(717),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_none, vec![], 0),
                    vd(s_some, vec![fd(FieldKey::Name(s_f0), REF_STR)], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    opt_str_desc.name = Some(s_opt);
    opt_str_desc.js.is_indirect = true;
    opt_str_desc.js.needs_clone = true;
    opt_str_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_str_desc);

    // Result<&str, i32>
    let s_res = interns.intern_str("Result");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let mut res_str_desc = desc(
        res_str_i32,
        TypeKind::Adt {
            def: dummy_def(718),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    vd(s_ok, vec![fd(FieldKey::Name(s_f0), REF_STR)], 0),
                    vd(s_err, vec![fd(FieldKey::Name(s_f0), I32)], 1),
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    res_str_desc.name = Some(s_res);
    res_str_desc.js.is_indirect = true;
    res_str_desc.js.needs_clone = true;
    res_str_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_str_desc);

    let mut tup_desc = desc(tuple_pair_str, TypeKind::Tuple(vec![REF_STR, USIZE]), 8);
    tup_desc.js.is_indirect = true;
    tup_desc.js.needs_clone = true;
    interns.types.insert(tup_desc);

    // 1. &str param/return, bare-borrowed &&str boxing, CopyForDeref, PtrMetadata (.$l)
    let param_box_len = make_fn(
        vec![REF_STR],
        tuple_pair_str,
        vec![ref_ref_str, REF_STR, USIZE],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(2, ref_ref_str),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: pl(1, REF_STR),
                    },
                ),
                stmt_assign(
                    pl(3, REF_STR),
                    Rvalue::CopyForDeref(pl_proj(2, vec![Projection::Deref], REF_STR)),
                ),
                stmt_assign(
                    pl(4, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(3, REF_STR),
                    },
                ),
                stmt_assign(
                    pl(0, tuple_pair_str),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Tuple,
                        result: tuple_pair_str,
                        operands: vec![op_copy(3, REF_STR), op_copy(4, USIZE)],
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "fat_param_box_len",
        &param_box_len,
        &interns,
        None,
        &opts,
        true,
        vec![],
    );
    assert!(
        fast.js.contains(".$l") && !fast.js.contains(".length"),
        "fat_str PtrMetadata must read .$l, not .length:\n{}",
        fast.js
    );
    run_node_diff(
        "fat_param_box_len",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_bytes("hello"));
check({ $b: new Uint8Array([97, 98, 99, 100, 101]), $o: 1, $l: 3 });
const out = fast_fn({ $b: new Uint8Array([104, 105, 33]), $o: 1, $l: 2 });
if (out[1] !== 2) throw new Error("expected slice len 2, got " + out[1]);
"#,
    );

    // 2. String literals (empty, ASCII, non-ASCII UTF-8, long >= 32 bytes with s$h* in deps,
    //    ConstTree::Reference(ConstTree::Str) at &str and *const str)
    let empty_id = interns.intern_str("");
    let utf8_id = interns.intern_str("hi🦀");
    let long_ascii = "abcdefghijklmnopqrstuvwxyz0123456789";
    let long_utf8 = "héllo_world_with_non_ascii_🦀_padding_12345";
    let long_ascii_id = interns.intern_str(long_ascii);
    let long_utf8_id = interns.intern_str(long_utf8);
    let s_ascii_hoist = JsName::new(crate::lower::js::constant::hoisted_name("s", long_ascii));
    let s_utf8_hoist = JsName::new(crate::lower::js::constant::hoisted_name("s", long_utf8));

    let lit_fn = make_fn(
        vec![I32],
        REF_STR,
        vec![raw_str],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![(0, bb(1)), (1, bb(2)), (2, bb(3)), (3, bb(4))],
                    otherwise: bb(5),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(empty_id)),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::Memory(ConstTree::Reference(
                            Box::new(ConstTree::Str(utf8_id)),
                        ))),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(long_ascii_id)),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, REF_STR),
                    Rvalue::Use(Operand {
                        ty: REF_STR,
                        kind: OperandKind::Constant(Constant::String(long_utf8_id)),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(2, raw_str),
                        Rvalue::Use(Operand {
                            ty: raw_str,
                            kind: OperandKind::Constant(Constant::Memory(ConstTree::Reference(
                                Box::new(ConstTree::Str(utf8_id)),
                            ))),
                        }),
                    ),
                    stmt_assign(
                        pl(0, REF_STR),
                        Rvalue::Cast {
                            kind: CastKind::Transmute,
                            value: op_copy(2, raw_str),
                            result: REF_STR,
                        },
                    ),
                ],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "fat_str_literals",
        &lit_fn,
        &interns,
        None,
        &opts,
        true,
        vec![s_ascii_hoist.clone(), s_utf8_hoist.clone()],
    );
    assert!(fast.refs.contains("__rt"));
    assert!(
        !fast.refs.contains(s_ascii_hoist.as_str()) && !fast.refs.contains(s_utf8_hoist.as_str()),
        "fat_str must never reference s$h* string constants:\n{}",
        fast.js
    );
    run_node_diff(
        "fat_str_literals",
        &fast.js,
        &ref_js,
        "",
        r#"
for (const m of [0, 1, 2, 3, 4]) {
  check(m);
}
const crab = fast_fn(1);
if (!(crab.$b instanceof Uint8Array) || crab.$o !== 0 || crab.$l !== 6) {
  throw new Error("expected 6-byte UTF-8 Uint8Array fat slice for hi🦀");
}
if (crab.$b[2] !== 0xf0 || crab.$b[3] !== 0x9f || crab.$b[4] !== 0xa6 || crab.$b[5] !== 0x80) {
  throw new Error("wrong UTF-8 bytes for 🦀");
}
"#,
    );

    // 3. Reborrows (&*s, &raw const *s, &*raw_str, &raw const *raw_str) + PtrMetadata on *const str
    let reborrow_fn = make_fn(
        vec![REF_STR, raw_str],
        tuple_pair_str,
        vec![REF_STR, raw_str, REF_STR, raw_str, USIZE, USIZE, USIZE],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(3, REF_STR),
                    Rvalue::Reborrow {
                        mutable: false,
                        place: pl_proj(1, vec![Projection::Deref], STR),
                    },
                ),
                stmt_assign(
                    pl(4, raw_str),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(3, vec![Projection::Deref], STR),
                    },
                ),
                stmt_assign(
                    pl(5, REF_STR),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: pl_proj(2, vec![Projection::Deref], STR),
                    },
                ),
                stmt_assign(
                    pl(6, raw_str),
                    Rvalue::RawPointer {
                        kind: RawPointerKind::Const,
                        place: pl_proj(2, vec![Projection::Deref], STR),
                    },
                ),
                stmt_assign(
                    pl(7, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(4, raw_str),
                    },
                ),
                stmt_assign(
                    pl(8, USIZE),
                    Rvalue::Unary {
                        op: UnaryOp::PtrMetadata,
                        value: op_copy(6, raw_str),
                    },
                ),
                stmt_assign(
                    pl(9, USIZE),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(7, USIZE),
                        right: op_copy(8, USIZE),
                    },
                ),
                stmt_assign(
                    pl(0, tuple_pair_str),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Tuple,
                        result: tuple_pair_str,
                        operands: vec![op_copy(5, REF_STR), op_copy(9, USIZE)],
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "fat_str_reborrows",
        &reborrow_fn,
        &interns,
        None,
        &opts,
        true,
        vec![],
    );
    assert!(
        !fast.js.contains("__rt.bstr_bytes("),
        "&raw const *s under fat_str must be identity, not __rt.bstr_bytes:\n{}",
        fast.js
    );
    assert!(
        fast.js.contains("__rt.byte_slice_ref("),
        "&*s under fat_str must call __rt.byte_slice_ref in conservative dev:\n{}",
        fast.js
    );
    run_node_diff(
        "fat_str_reborrows",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_bytes("abc"), __rt.bstr_bytes("hello"));
check({ $b: [65, 66, 67, 68], $o: 1, $l: 2 }, { $b: [88, 89], $o: 0, $l: 2 });
"#,
    );

    // 4. Struct containing &str, Option<&str> (None scalar, Some(s), Some("lit") const variant,
    //    copy/clone), and Result<&str, i32>
    let adt_fn = make_fn(
        vec![I32, REF_STR],
        opt_str,
        vec![str_holder, str_holder, opt_str, res_str_i32, U8],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(
                        pl(3, str_holder),
                        Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: dummy_def(716),
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: str_holder,
                            operands: vec![op_copy(2, REF_STR), op_scalar(7, U32)],
                        },
                    ),
                    stmt_assign(pl(4, str_holder), Rvalue::Use(op_copy(3, str_holder))),
                    stmt_assign(
                        pl(5, opt_str),
                        Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: dummy_def(717),
                                variant: VariantIdx(1),
                                active_field: None,
                            },
                            result: opt_str,
                            operands: vec![Operand {
                                ty: REF_STR,
                                kind: OperandKind::Copy(pl_proj(
                                    4,
                                    vec![Projection::Field {
                                        field: FieldIdx(0),
                                        ty: REF_STR,
                                    }],
                                    REF_STR,
                                )),
                            }],
                        },
                    ),
                    stmt_assign(
                        pl(6, res_str_i32),
                        Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: dummy_def(718),
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: res_str_i32,
                            operands: vec![Operand {
                                ty: REF_STR,
                                kind: OperandKind::Copy(pl_proj(
                                    5,
                                    vec![
                                        Projection::Downcast {
                                            variant: VariantIdx(1),
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: REF_STR,
                                        },
                                    ],
                                    REF_STR,
                                )),
                            }],
                        },
                    ),
                    stmt_assign(pl(7, U8), Rvalue::Discriminant(pl(6, res_str_i32))),
                ],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![(0, bb(1)), (1, bb(2))],
                    otherwise: bb(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, opt_str),
                    Rvalue::Use(Operand {
                        ty: opt_str,
                        kind: OperandKind::Constant(Constant::Scalar {
                            bits: 0,
                            width: IntWidth::W8,
                        }),
                    }),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, opt_str),
                    Rvalue::Use(op_copy(5, opt_str)),
                )],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, opt_str),
                    Rvalue::Use(Operand {
                        ty: opt_str,
                        kind: OperandKind::Constant(Constant::Memory(ConstTree::Variant {
                            variant: VariantIdx(1),
                            fields: vec![ConstTree::Str(utf8_id)],
                        })),
                    }),
                )],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both("fat_str_adts", &adt_fn, &interns, None, &opts, true, vec![]);
    run_node_diff(
        "fat_str_adts",
        &fast.js,
        &ref_js,
        "",
        r#"
check(0, __rt.bstr_bytes("abc"));
check(1, __rt.bstr_bytes("hi\xf0\x9f\xa6\x80"));
check(2, __rt.bstr_bytes("ignored"));
"#,
    );

    // 5. Casts & Transmutes under fat_str = true:
    //    &str -> &[u8] -> &str, &str -> *const str -> *const [u8], *const str -> *const u8
    //    (both simple ident and non-ident field access), &str -> *const (), Subtype &str -> &str,
    //    PointerCoercion *mut str -> *const str.
    let casts_ret = TypeId(720);
    let mut casts_ret_desc = desc(
        casts_ret,
        TypeKind::Tuple(vec![REF_STR, raw_u8, raw_u8, raw_unit, raw_str]),
        28,
    );
    casts_ret_desc.js.is_indirect = true;
    casts_ret_desc.js.needs_clone = true;
    interns.types.insert(casts_ret_desc);

    let casts_fn = make_fn(
        vec![REF_STR, raw_mut_str, str_holder],
        casts_ret,
        vec![
            REF_SLICE_U8,
            REF_STR,
            raw_str,
            raw_slice_u8,
            raw_u8,
            raw_u8,
            raw_unit,
            raw_str,
            REF_STR,
        ],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(4, REF_SLICE_U8),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(1, REF_STR),
                        result: REF_SLICE_U8,
                    },
                ),
                stmt_assign(
                    pl(5, REF_STR),
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op_copy(4, REF_SLICE_U8),
                        result: REF_STR,
                    },
                ),
                stmt_assign(
                    pl(12, REF_STR),
                    Rvalue::Cast {
                        kind: CastKind::Subtype,
                        value: op_copy(5, REF_STR),
                        result: REF_STR,
                    },
                ),
                stmt_assign(
                    pl(6, raw_str),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(12, REF_STR),
                        result: raw_str,
                    },
                ),
                stmt_assign(
                    pl(7, raw_slice_u8),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(6, raw_str),
                        result: raw_slice_u8,
                    },
                ),
                stmt_assign(
                    pl(8, raw_u8),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(6, raw_str),
                        result: raw_u8,
                    },
                ),
                stmt_assign(
                    pl(9, raw_u8),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: Operand {
                            ty: REF_STR,
                            kind: OperandKind::Copy(pl_proj(
                                3,
                                vec![Projection::Field {
                                    field: FieldIdx(0),
                                    ty: REF_STR,
                                }],
                                REF_STR,
                            )),
                        },
                        result: raw_u8,
                    },
                ),
                stmt_assign(
                    pl(10, raw_unit),
                    Rvalue::Cast {
                        kind: CastKind::PtrToPtr,
                        value: op_copy(12, REF_STR),
                        result: raw_unit,
                    },
                ),
                stmt_assign(
                    pl(11, raw_str),
                    Rvalue::Cast {
                        kind: CastKind::PointerCoercion,
                        value: op_copy(2, raw_mut_str),
                        result: raw_str,
                    },
                ),
                stmt_assign(
                    pl(0, casts_ret),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Tuple,
                        result: casts_ret,
                        operands: vec![
                            op_copy(12, REF_STR),
                            op_copy(8, raw_u8),
                            op_copy(9, raw_u8),
                            op_copy(10, raw_unit),
                            op_copy(11, raw_str),
                        ],
                    },
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "fat_str_casts",
        &casts_fn,
        &interns,
        None,
        &opts,
        true,
        vec![],
    );
    run_node_diff(
        "fat_str_casts",
        &fast.js,
        &ref_js,
        "",
        r#"
const s1 = { $b: new Uint8Array([104, 105, 33]), $o: 1, $l: 2 };
const s2 = __rt.bstr_bytes("world");
const h = { text: { $b: new Uint8Array([65, 66, 67]), $o: 2, $l: 1 }, count: 3 };
check(s1, s2, h);
"#,
    );

    // 6a. Location { file: &str, line, col } in Assert + caller_location under fat_str = true
    //     (ASCII & non-ASCII; even with loc$h* in summary.deps, must NOT reference loc$h*!).
    let ascii_file = interns.intern_str("src/fat.rs");
    let utf8_file = interns.intern_str("src/🦀.rs");
    let f_ascii = interns.intern_source_fact(SourceFact {
        file: ascii_file,
        line: 42,
        col: 6,
    });
    let f_utf8 = interns.intern_source_fact(SourceFact {
        file: utf8_file,
        line: 7,
        col: 0,
    });
    let loc_hoisted = JsName::new(crate::lower::js::constant::hoisted_name(
        "loc",
        "loc\u{1}src/fat.rs\u{1}42\u{1}7",
    ));
    let panic_div =
        JsName::new("core$panicking$panic_const_div_by_zero$h2222222222222222".to_owned());
    let intr_caller_loc = interns.intern_str("caller_location");

    let loc_assert_fn = make_fn(
        vec![BOOL],
        LOCATION,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Assert {
                    condition: op_copy(1, BOOL),
                    expected: true,
                    message: AssertMessage::DivisionByZero(op_scalar(0, I32)),
                    target: bb(1),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(f_ascii),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: intr_caller_loc,
                        types: vec![],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, LOCATION),
                    target: Some(bb(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(f_utf8),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "fat_str_location",
        &loc_assert_fn,
        &interns,
        None,
        &opts,
        true,
        vec![panic_div.clone(), loc_hoisted.clone()],
    );
    assert!(
        !fast.refs.contains(loc_hoisted.as_str()),
        "fat_str with &str Location must NOT reference loc$h*:\n{}",
        fast.js
    );
    assert!(fast.refs.contains("__rt"));
    assert!(fast.refs.contains(panic_div.as_str()));
    run_node_diff(
        "fat_str_location",
        &fast.js,
        &ref_js,
        r#"
function core$panicking$panic_const_div_by_zero$h2222222222222222(loc) { throw { kind: "div0", loc }; }
"#,
        r#"
check(true);
let fe, re;
try { fast_fn(false); } catch (e) { fe = e; }
try { ref_fn(false); } catch (e) { re = e; }
if (!deepEq(fe, re)) {
  throw new Error(`fat_str Location panic mismatch: ${JSON.stringify(fe)} vs ${JSON.stringify(re)}`);
}
const okLoc = fast_fn(true);
if (!(okLoc.file.$b instanceof Uint8Array) || okLoc.line !== 7 || okLoc.col !== 1) {
  throw new Error("expected fat slice file in Location");
}
"#,
    );

    // 6b. Location { filename: *const str, line, col } (`file_is_mut_str = true`, real core shape):
    //     always emits inline __rt.bstr_bytes (hoisting runs later at link time).
    let mut loc_mut_interns = Interns::default();
    let mut str_d2 = desc(STR, TypeKind::Str, 0);
    str_d2.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    loc_mut_interns.types.insert(str_d2);
    loc_mut_interns.types.insert(desc(BOOL, TypeKind::Bool, 1));
    loc_mut_interns
        .types
        .insert(int_desc(U32, false, IntWidth::W32));
    loc_mut_interns
        .types
        .insert(raw_desc(raw_str, STR, false, PointerForm::FatSlice));
    let s_loc2 = loc_mut_interns.intern_str("core::panic::Location");
    let s_loc2_short = loc_mut_interns.intern_str("Location");
    let s_filename = loc_mut_interns.intern_str("filename");
    let s_line2 = loc_mut_interns.intern_str("line");
    let s_col2 = loc_mut_interns.intern_str("col");
    let loc2_fields = vec![
        fd(FieldKey::Name(s_filename), raw_str),
        FieldDescriptor {
            key: FieldKey::Name(s_line2),
            ty: U32,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_col2),
            ty: U32,
            offset: 12,
        },
    ];
    let mut loc2 = desc(
        LOCATION,
        TypeKind::Adt {
            def: dummy_def(730),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_loc2_short,
                fields: IndexVec::from(loc2_fields),
                meta: StructMeta::default(),
            },
        },
        16,
    );
    loc2.name = Some(s_loc2);
    loc2.js.is_indirect = true;
    loc_mut_interns.types.insert(loc2);
    let f2_file = loc_mut_interns.intern_str("src/core_loc.rs");
    let f2_fact = loc_mut_interns.intern_source_fact(SourceFact {
        file: f2_file,
        line: 99,
        col: 4,
    });
    let intr_cl2 = loc_mut_interns.intern_str("caller_location");
    let loc2_fn = make_fn(
        vec![],
        LOCATION,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: intr_cl2,
                        types: vec![],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: pl(0, LOCATION),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(f2_fact),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_inline, ref_inline) = run_both(
        "fat_loc_mut_inline",
        &loc2_fn,
        &loc_mut_interns,
        None,
        &opts,
        true,
        vec![],
    );
    assert!(fast_inline.refs.contains("__rt"));
    run_node_diff(
        "fat_loc_mut_inline",
        &fast_inline.js,
        &ref_inline,
        "",
        "check();",
    );

    // 7. Direct call with CallSemantic::Standard(StandardOperation::StrLen) lowers directly under
    //    fat_str = true (matching lower/js when !bstr_enabled), while falling back under fat_str = false.
    let str_len_sym = interns.intern_str("core$str$len_fat");
    let call_std_str = make_fn(
        vec![REF_STR],
        USIZE,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(725),
                        link_name: str_len_sym,
                    }),
                    semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    arguments: vec![op_copy(1, REF_STR)],
                    destination: pl(0, USIZE),
                    target: Some(bb(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "fat_str_std_call",
        &call_std_str,
        &interns,
        None,
        &opts,
        true,
        vec![],
    );
    assert!(fast.refs.contains("core$str$len_fat"));
    run_node_diff(
        "fat_str_std_call",
        &fast.js,
        &ref_js,
        "function core$str$len_fat(s) { return s.$l; }",
        r#"
check(__rt.bstr_bytes("abcdef"));
check({ $b: new Uint8Array([1, 2, 3]), $o: 1, $l: 2 });
"#,
    );

    let (fast_bstr, ref_bstr) = run_both(
        "bstr_std_str_len",
        &call_std_str,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        !fast_bstr.refs.contains("core$str$len_fat"),
        "bstr StrLen lowering should emit `.length` without referencing core::str::len"
    );
    run_node_diff(
        "bstr_std_str_len",
        &fast_bstr.js,
        &ref_bstr,
        "",
        r#"
check("");
check("abcdef");
check(__rt.bstr_in("héllo 🦀"));
"#,
    );
}

#[test]
fn float_boxed_cells_and_arrays_preserve_nan_bits_in_v8() {
    use mires_object::jir::semantic::BlockId;

    let mut interns = build_world();
    let opts = dev_opts();
    let ref_f64 = TypeId(200);
    interns
        .types
        .insert(ref_desc(ref_f64, F64, false, PointerForm::Thin));
    let arr4_f64 = TypeId(201);
    let mut d4 = desc(
        arr4_f64,
        TypeKind::Array {
            element: F64,
            length: 4,
        },
        32,
    );
    d4.js.is_indirect = true;
    interns.types.insert(d4);
    let arr2_f64 = TypeId(202);
    let mut d2 = desc(
        arr2_f64,
        TypeKind::Array {
            element: F64,
            length: 2,
        },
        16,
    );
    d2.js.is_indirect = true;
    interns.types.insert(d2);
    let read_ref_sym = interns.intern_str("helper_read_f64_ref");

    // 1. Address-taken f64 local (`let v = x; read(&v)`): both fast_dev and lower/js must use
    //    `[undefined]` so cold V8 `PACKED_SMI -> PACKED_DOUBLE` does not canonicalize `-NaN`.
    let boxed_local_fn = make_fn(
        vec![F64],
        F64,
        vec![F64, ref_f64],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    stmt_assign(pl(2, F64), Rvalue::Use(op_copy(1, F64))),
                    stmt_assign(
                        pl(3, ref_f64),
                        Rvalue::Reference {
                            kind: BorrowKind::Shared,
                            place: pl(2, F64),
                        },
                    ),
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(901),
                        link_name: read_ref_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(3, ref_f64)],
                    destination: pl(0, F64),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_local, ref_local) = run_both(
        "f64_boxed_local",
        &boxed_local_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        fast_local.js.contains("[undefined]") && ref_local.contains("[undefined]"),
        "expected [undefined] float boxed cell:\nfast:\n{}\nref:\n{}",
        fast_local.js,
        ref_local
    );
    let bit_check_prelude = r#"
function helper_read_f64_ref(p) { return p.$b[p.$o]; }
const _dv = new DataView(new ArrayBuffer(8));
function mkF64(hi, lo) { _dv.setUint32(0, hi, false); _dv.setUint32(4, lo, false); return _dv.getFloat64(0, false); }
function f64Hex(v) { _dv.setFloat64(0, v, false); return _dv.getUint32(0, false).toString(16).padStart(8,"0") + "_" + _dv.getUint32(4, false).toString(16).padStart(8,"0"); }
"#;
    let nan_harness = r#"
for (const [hi, lo] of [[0xfff80000, 0], [0x7ff81234, 0x56789abc], [0xfff7ffff, 0xffffffff]]) {
  const x = mkF64(hi, lo);
  const exp = f64Hex(x);
  const fg = f64Hex(fast_fn(x));
  const rg = f64Hex(ref_fn(x));
  if (fg !== exp || rg !== exp) throw new Error(`NaN bits lost: exp=${exp} fast=${fg} ref=${rg}`);
}
"#;
    run_node_diff(
        "f64_boxed_local",
        &fast_local.js,
        &ref_local,
        bit_check_prelude,
        nan_harness,
    );

    // 2. Boxed f64 parameter (`&param` taken directly).
    let boxed_param_fn = make_fn(
        vec![F64],
        F64,
        vec![ref_f64],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(2, ref_f64),
                    Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: pl(1, F64),
                    },
                )],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(902),
                        link_name: read_ref_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, ref_f64)],
                    destination: pl(0, F64),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_param, ref_param) = run_both(
        "f64_boxed_param",
        &boxed_param_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "f64_boxed_param",
        &fast_param.js,
        &ref_param,
        bit_check_prelude,
        nan_harness,
    );

    // 3. Float repeat `[x; 4]` and float array literal `[x, x]` must preserve `-NaN` / `kHoleNan`.
    let repeat_fn = make_fn(
        vec![F64],
        F64,
        vec![arr4_f64],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(2, arr4_f64),
                    Rvalue::Repeat {
                        value: op_copy(1, F64),
                        count: 4,
                    },
                ),
                stmt_assign(
                    pl(0, F64),
                    Rvalue::Use(Operand {
                        ty: F64,
                        kind: OperandKind::Copy(pl_proj(
                            2,
                            vec![Projection::ConstantIndex {
                                offset: 2,
                                min_length: 4,
                                from_end: false,
                            }],
                            F64,
                        )),
                    }),
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast_rep, ref_rep) = run_both(
        "f64_repeat",
        &repeat_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        fast_rep.js.contains("Float64Array") && ref_rep.contains("Float64Array"),
        "expected Float64Array for float repeat:\nfast:\n{}\nref:\n{}",
        fast_rep.js,
        ref_rep
    );
    run_node_diff(
        "f64_repeat",
        &fast_rep.js,
        &ref_rep,
        bit_check_prelude,
        nan_harness,
    );

    let lit_fn = make_fn(
        vec![F64],
        F64,
        vec![arr2_f64],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                stmt_assign(
                    pl(2, arr2_f64),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Array(F64),
                        result: arr2_f64,
                        operands: vec![op_copy(1, F64), op_copy(1, F64)],
                    },
                ),
                stmt_assign(
                    pl(0, F64),
                    Rvalue::Use(Operand {
                        ty: F64,
                        kind: OperandKind::Copy(pl_proj(
                            2,
                            vec![Projection::ConstantIndex {
                                offset: 1,
                                min_length: 2,
                                from_end: false,
                            }],
                            F64,
                        )),
                    }),
                ),
            ],
            terminator: Terminator::Return,
        }],
    );
    let (fast_lit, ref_lit) =
        run_both("f64_arr_lit", &lit_fn, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "f64_arr_lit",
        &fast_lit.js,
        &ref_lit,
        bit_check_prelude,
        nan_harness,
    );
}

#[test]
fn acyclic_cfg_detrampolines_linear_chains_and_single_switches() {
    use mires_object::jir::semantic::BlockId;

    let mut interns = build_world();
    let opts = dev_opts();
    let bump_sym = interns.intern_str("helper_bump_i32");

    // 1. Linear 3-block call chain (`bb0 -> call -> bb1 -> call -> bb2 -> return`).
    let linear_fn = make_fn(
        vec![I32],
        I32,
        vec![I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(910),
                        link_name: bump_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, I32)],
                    destination: pl(2, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: dummy_item(910),
                        link_name: bump_sym,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(0, I32),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_lin, ref_lin) = run_both(
        "acyclic_linear_chain",
        &linear_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        !fast_lin.js.contains("while (true)") && !fast_lin.js.contains("$bb"),
        "linear chain must omit $bb trampoline:\n{}",
        fast_lin.js
    );
    run_node_diff(
        "acyclic_linear_chain",
        &fast_lin.js,
        &ref_lin,
        "function helper_bump_i32(x) { return (x + 1) | 0; }",
        "for (const x of [-5, 0, 41]) check(x);",
    );

    // 2. Single bool if-else diamond with shared join (`bb0 -> if -> bb1/bb2 -> bb3(join)`).
    let bool_diamond_fn = make_fn(
        vec![BOOL, I32],
        I32,
        vec![I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, BOOL),
                    targets: vec![(0, BlockId(2))],
                    otherwise: BlockId(1),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(3, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(2, I32),
                        right: op_scalar(10, I32),
                    },
                )],
                terminator: Terminator::Goto(BlockId(3)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(3, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Sub,
                        left: op_copy(2, I32),
                        right: op_scalar(10, I32),
                    },
                )],
                terminator: Terminator::Goto(BlockId(3)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Mul,
                        left: op_copy(3, I32),
                        right: op_scalar(2, I32),
                    },
                )],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_if, ref_if) = run_both(
        "acyclic_bool_diamond",
        &bool_diamond_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        !fast_if.js.contains("while (true)") && !fast_if.js.contains("$bb"),
        "bool diamond must omit $bb trampoline:\n{}",
        fast_if.js
    );
    run_node_diff(
        "acyclic_bool_diamond",
        &fast_if.js,
        &ref_if,
        "",
        "for (const c of [false, true]) for (const x of [-3, 0, 7]) check(c, x);",
    );

    // 3. Single integer switch diamond (`bb0 -> switch(i32) -> bb1/bb2/join -> join`).
    let int_switch_fn = make_fn(
        vec![I32],
        I32,
        vec![I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(2, I32), Rvalue::Use(op_scalar(100, I32)))],
                terminator: Terminator::Switch {
                    discriminant: op_copy(1, I32),
                    targets: vec![(0, BlockId(1)), (1, BlockId(1)), (2, BlockId(2))],
                    otherwise: BlockId(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(2, I32), Rvalue::Use(op_scalar(10, I32)))],
                terminator: Terminator::Goto(BlockId(3)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_scalar(999, I32)))],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, I32),
                    Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: op_copy(2, I32),
                        right: op_copy(1, I32),
                    },
                )],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast_sw, ref_sw) = run_both(
        "acyclic_int_switch",
        &int_switch_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        !fast_sw.js.contains("while (true)") && !fast_sw.js.contains("$bb"),
        "single int switch must omit $bb trampoline:\n{}",
        fast_sw.js
    );
    run_node_diff(
        "acyclic_int_switch",
        &fast_sw.js,
        &ref_sw,
        "",
        "for (const x of [-1, 0, 1, 2, 3, 50]) check(x);",
    );
}

#[test]
fn fast_dev_falls_back_on_int_to_fnptr_or_raw_transmute_and_same_width_mismatched_ptr_to_ptr() {
    let mut interns = build_world();
    let opts = dev_opts();
    let items = ItemIndex::new();
    let drop_glue = DropGlueIndex::new();
    let link_table = BTreeMap::new();

    let raw_u32 = TypeId(700);
    let raw_i32 = TypeId(701);
    let raw_u8 = TypeId(702);
    let raw_bool = TypeId(703);
    let raw_fnptr = TypeId(704);
    let raw_usize = TypeId(705);
    let ref_i32 = TypeId(706);

    for (id, pt, raw) in [
        (raw_u32, U32, true),
        (raw_i32, I32, true),
        (raw_u8, U8, true),
        (raw_bool, BOOL, true),
        (raw_fnptr, FNPTR_I32, true),
        (raw_usize, USIZE, true),
        (ref_i32, I32, false),
    ] {
        let mut d = desc(
            id,
            if raw {
                TypeKind::RawPointer {
                    pointee: pt,
                    mutable: false,
                }
            } else {
                TypeKind::Reference {
                    pointee: pt,
                    mutable: false,
                }
            },
            4,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    for (label, kind, from_ty, to_ty) in [
        (
            "Transmute usize -> FnPtr",
            CastKind::Transmute,
            USIZE,
            FNPTR_I32,
        ),
        (
            "Transmute isize -> FnPtr",
            CastKind::Transmute,
            ISIZE,
            FNPTR_I32,
        ),
        (
            "Transmute usize -> *const i32",
            CastKind::Transmute,
            USIZE,
            raw_i32,
        ),
        (
            "Transmute usize -> &i32",
            CastKind::Transmute,
            USIZE,
            ref_i32,
        ),
        (
            "PtrToPtr *const u32 -> *const i32",
            CastKind::PtrToPtr,
            raw_u32,
            raw_i32,
        ),
        (
            "PtrToPtr *const bool -> *const u8",
            CastKind::PtrToPtr,
            raw_bool,
            raw_u8,
        ),
        (
            "PtrToPtr *const u8 -> *const bool",
            CastKind::PtrToPtr,
            raw_u8,
            raw_bool,
        ),
        (
            "PtrToPtr *const FnPtr -> *const usize",
            CastKind::PtrToPtr,
            raw_fnptr,
            raw_usize,
        ),
        (
            "PtrToPtr *const usize -> *const FnPtr",
            CastKind::PtrToPtr,
            raw_usize,
            raw_fnptr,
        ),
    ] {
        let func = make_fn(
            vec![from_ty],
            to_ty,
            vec![],
            vec![BasicBlock {
                cleanup: false,
                statements: vec![stmt_assign(
                    pl(0, to_ty),
                    Rvalue::Cast {
                        kind,
                        value: op_copy(1, from_ty),
                        result: to_ty,
                    },
                )],
                terminator: Terminator::Return,
            }],
        );
        let js_name = JsName::new("fast_dev_fallback_case".to_owned());
        let outcome = try_lower_fn(&FastDevInput {
            name: &js_name,
            body: &func,
            interns: &interns,
            origins: None,
            table: &interns.types,
            items: &items,
            drop_glue: &drop_glue,
            opts: &opts,
            str_repr: StrWireRepr::Bytes,
            track_panic_unwind: false,
            link_table: &link_table,
        });
        assert!(
            matches!(outcome, FastDevOutcome::Fallback),
            "{label}: expected fast_dev to fall back to SSA"
        );
    }
}

#[test]
fn fast_dev_declines_ref_to_closure_transmute_and_closure_prefix_or_pod_elem_views() {
    let mut interns = build_world();
    let clos_point = TypeId(9900);
    let clos_pair = TypeId(9901);
    let coro_pair = TypeId(9902);
    let ref_point = TypeId(9903);
    let ref_clos_point = TypeId(9904);
    let raw_clos_pair = TypeId(9905);
    let raw_unit = TypeId(9906);

    let mut d_cp = desc(
        clos_point,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            upvars: vec![POINT],
            fn_pointer_shim: None,
        },
        8,
    );
    d_cp.js.is_indirect = true;
    d_cp.js.shape = JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: POINT,
        offset: 0,
    }]));
    interns.intern_type(d_cp);

    let pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: I32,
            offset: 4,
        },
    ];
    let mut d_c2 = desc(
        clos_pair,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            upvars: vec![I32, I32],
            fn_pointer_shim: None,
        },
        8,
    );
    d_c2.js.is_indirect = true;
    d_c2.js.shape = JsShape::PositionalFields(IndexVec::from(pair_fields.clone()));
    interns.intern_type(d_c2);

    let mut d_coro2 = desc(
        coro_pair,
        TypeKind::CoroutineClosure {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 3,
            },
            upvars: vec![I32, I32],
        },
        8,
    );
    d_coro2.js.is_indirect = true;
    d_coro2.js.shape = JsShape::PositionalFields(IndexVec::from(pair_fields));
    interns.intern_type(d_coro2);

    let mut d_rp = desc(
        ref_point,
        TypeKind::Reference {
            pointee: POINT,
            mutable: false,
        },
        4,
    );
    d_rp.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(d_rp);

    let mut d_rcp = desc(
        ref_clos_point,
        TypeKind::Reference {
            pointee: clos_point,
            mutable: false,
        },
        4,
    );
    d_rcp.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(d_rcp);

    let mut d_raw_c2 = desc(
        raw_clos_pair,
        TypeKind::RawPointer {
            pointee: clos_pair,
            mutable: false,
        },
        4,
    );
    d_raw_c2.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(d_raw_c2);

    let mut d_raw_unit = desc(
        raw_unit,
        TypeKind::RawPointer {
            pointee: UNIT,
            mutable: false,
        },
        4,
    );
    d_raw_unit.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(d_raw_unit);

    // 1. `&Point -> &Closure([Point])` transmute MUST decline in fast_dev so full lowering runs.
    assert!(super::screen_transmute(
        &interns.types,
        StrWireRepr::Bytes,
        ref_point,
        ref_clos_point
    )
    .is_none());
    // 2. Closure / CoroutineClosure with offset-0 strict prefix MUST decline `*const Closure -> *const ()`.
    assert!(super::has_offset0_strict_prefix(&interns.types, clos_pair));
    assert!(super::has_offset0_strict_prefix(&interns.types, coro_pair));
    assert!(
        super::screen_ptr_to_ptr(&interns.types, StrWireRepr::Bytes, raw_clos_pair, raw_unit)
            .is_none()
    );
}

#[test]
fn fast_dev_indirect_call_resolves_exposed_numeric_fn_addr_in_node() {
    use mires_object::jir::semantic::BlockId;
    let interns = build_world();
    let opts = dev_opts();
    let items = ItemIndex::new();
    let drop_glue = DropGlueIndex::new();
    let link_table = BTreeMap::new();

    let func = make_fn(
        vec![FNPTR_I32, I32],
        I32,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(op_copy(1, FNPTR_I32)),
                        signature: FNPTR_I32,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(2, I32)],
                    destination: pl(0, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let js_name = JsName::new("invoke_fn_fast_dev".to_owned());
    let FastDevOutcome::Emitted(emitted) = try_lower_fn(&FastDevInput {
        name: &js_name,
        body: &func,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &items,
        drop_glue: &drop_glue,
        opts: &opts,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &link_table,
    }) else {
        panic!("expected fast_dev to emit indirect call directly");
    };
    assert!(
        emitted.js.contains("__rt.resolve_fn_addr("),
        "fast_dev indirect call must wrap callee in __rt.resolve_fn_addr:\n{}",
        emitted.js
    );
    assert!(
        emitted.refs.contains(&JsName::new("__rt".to_owned())),
        "fast_dev indirect call must record __rt ref"
    );

    let script = format!(
        "{shim}\n{js}\n\
         function addOne(x) {{ return (x + 1) | 0; }}\n\
         if (invoke_fn_fast_dev(addOne, 41) !== 42) throw new Error('direct fn failed');\n\
         const addr = __rt.addr(addOne, 1) >>> 0;\n\
         if (invoke_fn_fast_dev(addr, 41) !== 42) throw new Error('numeric fn addr failed');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
        js = emitted.js,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
}

#[test]
fn fast_dev_typing_tokens_and_display_wrappers() {
    use super::{
        format_fat_slice, format_int_lit, format_slot, BigIntLits, PtrMember, PtrSlotElem, RtFn,
        ScreenedBody,
    };
    use crate::ptr::PtrProp;
    use crate::rt_helper::ShimHelper;
    use mires_object::jir::types::IntRepr;

    assert_eq!(
        BigIntLits::from_target(EcmaTarget::Es2018),
        BigIntLits::HelperCall
    );
    assert_eq!(
        BigIntLits::from_target(EcmaTarget::Es2020),
        BigIntLits::Native
    );
    assert_eq!(
        BigIntLits::from_target(EcmaTarget::Latest),
        BigIntLits::Native
    );
    assert!(BigIntLits::Native.is_native());
    assert!(!BigIntLits::HelperCall.is_native());

    assert_eq!(
        BigIntLits::Native.format_signed(-42).as_deref(),
        Some("-42n")
    );
    assert_eq!(BigIntLits::HelperCall.format_signed(1), None);
    assert_eq!(
        BigIntLits::Native.format_bits(false, 64, 99).as_deref(),
        Some("99n")
    );
    assert_eq!(BigIntLits::HelperCall.format_bits(false, 64, 99), None);
    assert_eq!(
        format_int_lit(BigIntLits::HelperCall, IntRepr::Number, 7).as_deref(),
        Some("7")
    );
    assert_eq!(
        format_int_lit(BigIntLits::HelperCall, IntRepr::BigInt, 7),
        None
    );

    assert_eq!(RtFn(ShimHelper::ReadByte).to_string(), "__rt.read_byte");
    assert_eq!(
        RtFn(ShimHelper::ResolveAddr).to_string(),
        "__rt.resolve_addr"
    );
    assert_eq!(RtFn(ShimHelper::Put).to_string(), "__rt._put");
    assert_eq!(PtrMember("p", PtrProp::Buf).to_string(), "p.$b");
    assert_eq!(PtrMember("r", PtrProp::Meta).to_string(), "r.$m");
    assert_eq!(PtrSlotElem("p").to_string(), "p.$b[p.$o]");
    assert_eq!(format_slot("arr", 0), "{ $b: arr, $o: 0 }");
    assert_eq!(format_fat_slice("[]", 0, 0), "{ $b: [], $o: 0, $l: 0 }");

    let interns = build_world();
    let simple = make_fn(
        vec![I32],
        I32,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(pl(0, I32), Rvalue::Use(op_copy(1, I32)))],
            terminator: Terminator::Return,
        }],
    );
    let items = ItemIndex::new();
    let drop_glue = DropGlueIndex::new();
    let link_table = BTreeMap::new();
    let name = JsName::new("id_i32".to_owned());

    let disabled = dev_opts().with_fast_dev(false);
    assert!(ScreenedBody::screen(&FastDevInput {
        name: &name,
        body: &simple,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &items,
        drop_glue: &drop_glue,
        opts: &disabled,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &link_table,
    })
    .is_none());

    let opts = dev_opts();
    let input = FastDevInput {
        name: &name,
        body: &simple,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &items,
        drop_glue: &drop_glue,
        opts: &opts,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &link_table,
    };
    let screened =
        ScreenedBody::screen(&input).expect("eligible dev function must produce ScreenedBody");
    assert_eq!(screened.bigint_lits(), BigIntLits::Native);
}

#[test]
fn bstr_standard_ops_match_ssa_under_bytes_repr() {
    use mires_object::jir::semantic::BlockId;

    let mut interns = build_world();
    let opts = dev_opts();

    // Build Option<usize>, Option<&str>, Option<Ordering>, Option<(&str, &str)>, and Range types.
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0_key = FieldKey::Name(interns.intern_str("$0"));
    let start_key = FieldKey::Name(interns.intern_str("start"));
    let end_key = FieldKey::Name(interns.intern_str("end"));

    let make_opt = |interns: &mut Interns, id: TypeId, payload: TypeId, enum_name: &str| {
        let ename = interns.intern_str(enum_name);
        let mut d = desc(
            id,
            TypeKind::Adt {
                def: dummy_def(id.0 as u64),
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        vd(none_name, Vec::new(), 0),
                        vd(some_name, vec![fd(f0_key, payload)], 1),
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            16,
        );
        d.name = Some(ename);
        d.js.is_indirect = true;
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(d);
    };

    let opt_usize = TypeId(400);
    make_opt(&mut interns, opt_usize, USIZE, "OptionUsize");
    let opt_str = TypeId(401);
    make_opt(&mut interns, opt_str, REF_STR, "OptionStr");
    let opt_ord = TypeId(402);
    make_opt(&mut interns, opt_ord, ORDERING, "OptionOrdering");
    let str_pair = TypeId(403);
    let mut sp_d = desc(str_pair, TypeKind::Tuple(vec![REF_STR, REF_STR]), 16);
    sp_d.js.is_indirect = true;
    interns.types.insert(sp_d);
    let opt_str_pair = TypeId(404);
    make_opt(&mut interns, opt_str_pair, str_pair, "OptionStrPair");

    let range_full = TypeId(405);
    let rf_name = interns.intern_str("RangeFull");
    let mut rf_d = desc(
        range_full,
        TypeKind::Adt {
            def: dummy_def(405),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rf_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
    );
    rf_d.layout = LayoutFacts::sized(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(rf_d);

    let range_bounds = TypeId(406);
    let rb_name = interns.intern_str("Range");
    let mut rb_d = desc(
        range_bounds,
        TypeKind::Adt {
            def: dummy_def(406),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rb_name,
                fields: IndexVec::from(vec![fd(start_key, USIZE), fd(end_key, USIZE)]),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    rb_d.js.is_indirect = true;
    interns.types.insert(rb_d);

    let range_from = TypeId(407);
    let rfr_name = interns.intern_str("RangeFrom");
    let mut rfr_d = desc(
        range_from,
        TypeKind::Adt {
            def: dummy_def(407),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rfr_name,
                fields: IndexVec::from(vec![fd(start_key, USIZE)]),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    rfr_d.js.is_indirect = true;
    interns.types.insert(rfr_d);

    let range_to = TypeId(408);
    let rto_name = interns.intern_str("RangeTo");
    let mut rto_d = desc(
        range_to,
        TypeKind::Adt {
            def: dummy_def(408),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rto_name,
                fields: IndexVec::from(vec![fd(end_key, USIZE)]),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    rto_d.js.is_indirect = true;
    interns.types.insert(rto_d);

    let make_bstr_fn = |interns: &mut Interns,
                        sym_name: &str,
                        op: StandardOperation,
                        params: Vec<TypeId>,
                        ret: TypeId|
     -> FnBody {
        let sym = interns.intern_str(sym_name);
        let args = params
            .iter()
            .enumerate()
            .map(|(i, &ty)| op_copy((i + 1) as u32, ty))
            .collect();
        make_fn(
            params,
            ret,
            vec![],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: dummy_item(4000 + op as u64),
                            link_name: sym,
                        }),
                        semantic: CallSemantic::Standard(op),
                        arguments: args,
                        destination: pl(0, ret),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Return,
                },
            ],
        )
    };

    // 1. StrStartsWith / StrEndsWith / StrContains / StrFind / StrRFind (both &str and char)
    let f_starts_char = make_bstr_fn(
        &mut interns,
        "core$str$starts_with_char",
        StandardOperation::StrStartsWith,
        vec![REF_STR, CHAR],
        BOOL,
    );
    let (fast, ref_js) = run_both(
        "bstr_starts_char",
        &f_starts_char,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_starts_char",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_in("héllo"), "h".codePointAt(0));
check(__rt.bstr_in("éllo"), "é".codePointAt(0));
check(__rt.bstr_in("🦀abc"), "🦀".codePointAt(0));
check(__rt.bstr_in("abc"), "🦀".codePointAt(0));
"#,
    );

    let f_find_str = make_bstr_fn(
        &mut interns,
        "core$str$find_str",
        StandardOperation::StrFind,
        vec![REF_STR, REF_STR],
        opt_usize,
    );
    let (fast, ref_js) = run_both(
        "bstr_find_str",
        &f_find_str,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_find_str",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_in("héllo é"), __rt.bstr_in("é"));
check(__rt.bstr_in("abc"), __rt.bstr_in("z"));
check(__rt.bstr_in("abc"), "");
"#,
    );

    let f_rfind_char = make_bstr_fn(
        &mut interns,
        "core$str$rfind_char",
        StandardOperation::StrRFind,
        vec![REF_STR, CHAR],
        opt_usize,
    );
    let (fast, ref_js) = run_both(
        "bstr_rfind_char",
        &f_rfind_char,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_rfind_char",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_in("a🦀b🦀c"), "🦀".codePointAt(0));
check(__rt.bstr_in("abc"), "🦀".codePointAt(0));
"#,
    );

    // 2. StrTrim / StrTrimAscii / StrIsAscii / SliceIsAscii / StrIsCharBoundary / StrEqIgnoreAsciiCase
    let f_trim = make_bstr_fn(
        &mut interns,
        "core$str$trim",
        StandardOperation::StrTrim,
        vec![REF_STR],
        REF_STR,
    );
    let (fast, ref_js) = run_both("bstr_trim", &f_trim, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "bstr_trim",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_in("  \t hello \u{3000} "));
check("");
"#,
    );

    let f_slice_ascii = make_bstr_fn(
        &mut interns,
        "core$slice$is_ascii",
        StandardOperation::SliceIsAscii,
        vec![REF_SLICE_U8],
        BOOL,
    );
    let (fast, ref_js) = run_both(
        "slice_is_ascii",
        &f_slice_ascii,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "slice_is_ascii",
        &fast.js,
        &ref_js,
        "",
        r#"
check({ $b: new Uint8Array([65, 66, 67]), $o: 0, $l: 3 });
check({ $b: new Uint8Array([65, 200, 67]), $o: 0, $l: 3 });
"#,
    );

    let f_boundary = make_bstr_fn(
        &mut interns,
        "core$str$is_char_boundary",
        StandardOperation::StrIsCharBoundary,
        vec![REF_STR, USIZE],
        BOOL,
    );
    let (fast, ref_js) = run_both(
        "bstr_boundary",
        &f_boundary,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_boundary",
        &fast.js,
        &ref_js,
        "",
        r#"
const s = __rt.bstr_in("aé🦀");
for (let i = 0; i <= 8; i++) check(s, i);
"#,
    );

    // 3. StrCmp / StrPartialCmp / StrStripPrefix / StrStripSuffix / StrSplitOnce / StrRsplitOnce
    let f_pcmp = make_bstr_fn(
        &mut interns,
        "core$str$partial_cmp",
        StandardOperation::StrPartialCmp,
        vec![REF_STR, REF_STR],
        opt_ord,
    );
    let (fast, ref_js) = run_both("bstr_pcmp", &f_pcmp, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "bstr_pcmp",
        &fast.js,
        &ref_js,
        "",
        r#"
check("abc", "abd");
check("abc", "abc");
check(__rt.bstr_in("🦀"), __rt.bstr_in("é"));
"#,
    );

    let f_strip_sfx = make_bstr_fn(
        &mut interns,
        "core$str$strip_suffix",
        StandardOperation::StrStripSuffix,
        vec![REF_STR, CHAR],
        opt_str,
    );
    let (fast, ref_js) = run_both(
        "bstr_strip_sfx",
        &f_strip_sfx,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_strip_sfx",
        &fast.js,
        &ref_js,
        "",
        r#"
check(__rt.bstr_in("hi🦀"), "🦀".codePointAt(0));
check(__rt.bstr_in("hi!"), "🦀".codePointAt(0));
"#,
    );

    let f_split_once = make_bstr_fn(
        &mut interns,
        "core$str$split_once",
        StandardOperation::StrSplitOnce,
        vec![REF_STR, REF_STR],
        opt_str_pair,
    );
    let (fast, ref_js) = run_both(
        "bstr_split_once",
        &f_split_once,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_split_once",
        &fast.js,
        &ref_js,
        "",
        r#"
check("a::b::c", "::");
check("abc", "::");
check("abc", "");
"#,
    );

    // 4. StrGet (Bounds/From/To/Full) and StrIndex (Bounds + panic fallback)
    let f_get_bounds = make_bstr_fn(
        &mut interns,
        "core$str$get_bounds",
        StandardOperation::StrGet,
        vec![REF_STR, range_bounds],
        opt_str,
    );
    let (fast, ref_js) = run_both(
        "bstr_get_bounds",
        &f_get_bounds,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_get_bounds",
        &fast.js,
        &ref_js,
        "",
        r#"
const s = __rt.bstr_in("aé🦀");
check(s, { start: 0, end: 3 });
check(s, { start: 1, end: 2 }); // mid-UTF-8 char -> None
check(s, { start: 3, end: 7 });
check(s, { start: 4, end: 2 }); // inverted -> None
check(s, { start: 0, end: 99 }); // OOB -> None
"#,
    );

    let f_get_full = make_bstr_fn(
        &mut interns,
        "core$str$get_full",
        StandardOperation::StrGet,
        vec![REF_STR, range_full],
        opt_str,
    );
    let (fast, ref_js) = run_both(
        "bstr_get_full",
        &f_get_full,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "bstr_get_full",
        &fast.js,
        &ref_js,
        "",
        r#"check("hello", undefined);"#,
    );

    let f_index_from = make_bstr_fn(
        &mut interns,
        "core$str$index_from_fallback",
        StandardOperation::StrIndex,
        vec![REF_STR, range_from],
        REF_STR,
    );
    let (fast, ref_js) = run_both(
        "bstr_index_from",
        &f_index_from,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.refs.contains("core$str$index_from_fallback"));
    run_node_diff(
        "bstr_index_from",
        &fast.js,
        &ref_js,
        "function core$str$index_from_fallback(s, r) { return 'FALLBACK:' + r.start; }",
        r#"
const s = __rt.bstr_in("aé🦀");
check(s, { start: 1 });
check(s, { start: 2 }); // invalid UTF-8 boundary invokes fallback!
check(s, { start: 99 }); // out of bounds invokes fallback!
"#,
    );
}

#[test]
fn drop_glue_dynamic_and_ptr_metadata_match_ssa() {
    use mires_object::jir::semantic::BlockId;

    let mut interns = build_world();
    let opts = dev_opts();

    let dyn_ty = TypeId(420);
    let mut dyn_d = desc(
        dyn_ty,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                dummy_def(420),
            )),
            auto: Vec::new(),
        },
        0,
    );
    dyn_d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(dyn_d);

    let ref_mut_dyn = TypeId(421);
    interns
        .types
        .insert(ref_desc(ref_mut_dyn, dyn_ty, true, PointerForm::FatDyn));

    // DropGlue::Dynamic on `*mut_dyn` with null and non-null drop slot 0.
    let drop_dyn_fn = make_fn(
        vec![ref_mut_dyn],
        UNIT,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Drop {
                    place: Place {
                        local: LocalId(1),
                        projection: vec![Projection::Deref],
                        ty: dyn_ty,
                    },
                    target: BlockId(1),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::Dynamic,
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "drop_dyn_val",
        &drop_dyn_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "drop_dyn_val",
        &fast.js,
        &ref_js,
        "",
        r#"
let log1 = [], log2 = [];
const mk = (log, withDrop) => ({
    $p: { id: 7 },
    $m: [withDrop ? (p => log.push(p.id)) : null],
});
fast_fn(mk(log1, true)); ref_fn(mk(log2, true));
if (JSON.stringify(log1) !== JSON.stringify(log2)) throw new Error("non-null drop mismatch");
fast_fn(mk(log1, false)); ref_fn(mk(log2, false));
if (JSON.stringify(log1) !== JSON.stringify(log2)) throw new Error("null drop mismatch");
"#,
    );

    // `ptr_metadata` intrinsic on `&mut dyn Trait` returns `.$m`.
    let pm_sym = interns.intern_str("ptr_metadata");
    let vtable_ptr = TypeId(422);
    let mut vp_d = desc(
        vtable_ptr,
        TypeKind::RawPointer {
            pointee: UNIT,
            mutable: false,
        },
        4,
    );
    vp_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(vp_d);

    let ptr_meta_fn = make_fn(
        vec![ref_mut_dyn],
        vtable_ptr,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: pm_sym,
                        types: vec![dyn_ty],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, ref_mut_dyn)],
                    destination: pl(0, vtable_ptr),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "ptr_meta_dyn",
        &ptr_meta_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "ptr_meta_dyn",
        &fast.js,
        &ref_js,
        "",
        r#"check({ $p: {}, $m: [null, 42] });"#,
    );
}

#[test]
fn shallow_large_enum_clone_handles_over_eight_variants_and_deep_still_bails() {
    let mut interns = build_world();
    let opts = dev_opts();

    let key_v = FieldKey::Name(interns.intern_str("v"));
    let make_big_enum = |interns: &mut Interns, id: TypeId, payload: TypeId, name: &str| {
        let ename = interns.intern_str(name);
        let variants: Vec<_> = (0..10u32)
            .map(|i| {
                let vname = interns.intern_str(&format!("V{i}"));
                let fields = if i == 0 {
                    Vec::new()
                } else {
                    vec![fd(key_v, payload)]
                };
                vd(vname, fields, i128::from(i))
            })
            .collect();
        let mut d = desc(
            id,
            TypeKind::Adt {
                def: dummy_def(id.0 as u64),
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(variants),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            16,
        );
        d.name = Some(ename);
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(d);
    };

    let shallow_big = TypeId(430);
    make_big_enum(&mut interns, shallow_big, I32, "ShallowBig");
    let deep_big = TypeId(431);
    make_big_enum(&mut interns, deep_big, POINT, "DeepBig");

    let shallow_fn = make_fn(
        vec![shallow_big],
        shallow_big,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, shallow_big),
                Rvalue::Use(op_copy(1, shallow_big)),
            )],
            terminator: Terminator::Return,
        }],
    );
    let (fast, ref_js) = run_both(
        "clone_shallow_big_enum",
        &shallow_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(
        fast.js.contains("Object.assign({}, "),
        "expected shallow Object.assign clone, got:\n{}",
        fast.js
    );
    run_node_diff(
        "clone_shallow_big_enum",
        &fast.js,
        &ref_js,
        "",
        r#"
const orig = { $tag: "V9", v: 123 };
const a = fast_fn(orig), b = ref_fn(orig);
if (a === orig || JSON.stringify(a) !== JSON.stringify(b)) {
    throw new Error("shallow enum clone mismatch");
}
"#,
    );

    let deep_fn = make_fn(
        vec![deep_big],
        deep_big,
        vec![],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![stmt_assign(
                pl(0, deep_big),
                Rvalue::Use(op_copy(1, deep_big)),
            )],
            terminator: Terminator::Return,
        }],
    );
    let empty_items = ItemIndex::new();
    let empty_dg = DropGlueIndex::new();
    let empty_lt = BTreeMap::new();
    let deep_outcome = try_lower_fn(&FastDevInput {
        name: &JsName::new("clone_deep_big_enum".to_owned()),
        body: &deep_fn,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &empty_items,
        drop_glue: &empty_dg,
        opts: &opts,
        str_repr: StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &empty_lt,
    });
    assert!(
        matches!(deep_outcome, FastDevOutcome::Fallback),
        "deep >8-variant enum clone must still fall back to synthesized helper"
    );
}

#[test]
fn pure_integer_bit_float_math_and_pointer_intrinsics_match_ssa() {
    use mires_object::jir::semantic::BlockId;

    let mut interns = build_world();
    let opts = dev_opts();

    // Give `POINT` a `TypeDescriptor::name` so `type_name::<Point>()` can lower.
    let point_type_name = interns.intern_str("demo::Point");
    if let Some(d) = interns.types.get_mut(POINT) {
        d.name = Some(point_type_name);
    }

    let raw_i32 = TypeId(440);
    let mut ri_d = desc(
        raw_i32,
        TypeKind::RawPointer {
            pointee: I32,
            mutable: false,
        },
        4,
    );
    ri_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ri_d);

    let make_intrin_fn = |interns: &mut Interns,
                          iname: &str,
                          types: Vec<TypeId>,
                          params: Vec<TypeId>,
                          ret: TypeId|
     -> FnBody {
        let sym = interns.intern_str(iname);
        let args = params
            .iter()
            .enumerate()
            .map(|(i, &ty)| op_copy((i + 1) as u32, ty))
            .collect();
        make_fn(
            params,
            ret,
            vec![],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Intrinsic {
                            name: sym,
                            types,
                            fallback: None,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: args,
                        destination: pl(0, ret),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::NotTracked,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![],
                    terminator: Terminator::Return,
                },
            ],
        )
    };

    // 1. __mires_math_atan2 runtime call
    let atan2_sym = interns.intern_str("__mires_math_atan2");
    let math_rt_fn = make_fn(
        vec![F64, F64],
        F64,
        vec![],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Runtime {
                        member: atan2_sym,
                        sysroot: true,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![op_copy(1, F64), op_copy(2, F64)],
                    destination: pl(0, F64),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let (fast, ref_js) = run_both(
        "rt_math_atan2",
        &math_rt_fn,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    assert!(fast.refs.contains("Math"));
    run_node_diff(
        "rt_math_atan2",
        &fast.js,
        &ref_js,
        "",
        r#"check(1.0, 1.0); check(-0.5, 2.0);"#,
    );

    // 2. Bit intrinsics on signed i8 & unsigned u32 (ctlz, cttz, ctpop, bswap, bitreverse)
    for (iname, ty, ret, cases) in [
        (
            "ctlz",
            I8,
            U32,
            "check(0); check(1); check(127); check(-1); check(-128);",
        ),
        (
            "cttz",
            I8,
            U32,
            "check(0); check(1); check(4); check(-128); check(-1);",
        ),
        (
            "ctpop",
            I8,
            U32,
            "check(0); check(1); check(85); check(-1); check(-128);",
        ),
        (
            "bswap",
            U32,
            U32,
            "check(0); check(0x12345678); check(0xdeadbeef);",
        ),
        (
            "bswap",
            I16,
            I16,
            "check(0); check(0x1234); check(-256); check(-1);",
        ),
        (
            "bitreverse",
            I8,
            I8,
            "check(0); check(1); check(-128); check(-1); check(0x55);",
        ),
        (
            "bitreverse",
            U32,
            U32,
            "check(0); check(1); check(0x80000000); check(0x12345678);",
        ),
    ] {
        let f = make_intrin_fn(&mut interns, iname, vec![ty], vec![ty], ret);
        let label = format!("bit_{iname}_{}", ty.0);
        let (fast, ref_js) = run_both(&label, &f, &interns, None, &opts, false, vec![]);
        run_node_diff(&label, &fast.js, &ref_js, "", cases);
    }

    // 3. Rotate left/right on i8, u32, and i64 (including 0 and >= bits)
    for (iname, ty, cases) in [
        (
            "rotate_left",
            I8,
            "for (const x of [-128, -5, 0, 1, 127]) for (const k of [0, 1, 3, 7, 8, 11]) check(x, k);",
        ),
        (
            "rotate_right",
            U32,
            "for (const x of [0, 1, 0x80000001, 0x12345678]) for (const k of [0, 1, 7, 31, 32, 35]) check(x, k);",
        ),
        (
            "rotate_left",
            I64,
            "for (const x of [-1n, -9223372036854775808n, 0n, 1n, 0x0123456789abcdefn]) for (const k of [0, 1, 13, 63, 64, 67]) check(x, k);",
        ),
        (
            "rotate_right",
            I64,
            "for (const x of [-1n, -9223372036854775808n, 0n, 1n, 0x0123456789abcdefn]) for (const k of [0, 1, 13, 63, 64, 67]) check(x, k);",
        ),
    ] {
        let f = make_intrin_fn(&mut interns, iname, vec![ty], vec![ty, U32], ty);
        let label = format!("rot_{iname}_{}", ty.0);
        let (fast, ref_js) = run_both(&label, &f, &interns, None, &opts, false, vec![]);
        run_node_diff(&label, &fast.js, &ref_js, "", cases);
    }

    // 4. Saturating, overflow, three_way_compare, disjoint_bitor
    let f_sat_i8 = make_intrin_fn(&mut interns, "saturating_add", vec![I8], vec![I8, I8], I8);
    let (fast, ref_js) = run_both(
        "sat_add_i8",
        &f_sat_i8,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "sat_add_i8",
        &fast.js,
        &ref_js,
        "",
        "check(100, 50); check(-100, -50); check(10, -20);",
    );

    let f_sat_u64 = make_intrin_fn(
        &mut interns,
        "saturating_sub",
        vec![U64],
        vec![U64, U64],
        U64,
    );
    let (fast, ref_js) = run_both(
        "sat_sub_u64",
        &f_sat_u64,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "sat_sub_u64",
        &fast.js,
        &ref_js,
        "",
        "check(5n, 10n); check(10n, 3n); check(0n, 0n);",
    );

    // 64-bit signed/unsigned saturating ops (BigInt bounds) and 128-bit fail-closed fallback.
    let f_sat_i64 = make_intrin_fn(
        &mut interns,
        "saturating_add",
        vec![I64],
        vec![I64, I64],
        I64,
    );
    let (fast, ref_js) = run_both(
        "sat_add_i64",
        &f_sat_i64,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "sat_add_i64",
        &fast.js,
        &ref_js,
        "",
        "check(9223372036854775800n, 100n); check(-9223372036854775800n, -100n); check(10n, -3n);",
    );

    let f_sat_u64_add = make_intrin_fn(
        &mut interns,
        "saturating_add",
        vec![U64],
        vec![U64, U64],
        U64,
    );
    let (fast, ref_js) = run_both(
        "sat_add_u64",
        &f_sat_u64_add,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "sat_add_u64",
        &fast.js,
        &ref_js,
        "",
        "check(18446744073709551610n, 100n); check(10n, 20n); check(0n, 0n);",
    );

    let u128_ty = TypeId(900);
    let i128_ty = TypeId(901);
    interns
        .types
        .insert(int_desc(u128_ty, false, IntWidth::W128));
    interns
        .types
        .insert(int_desc(i128_ty, true, IntWidth::W128));
    let f_sat_u128 = make_intrin_fn(
        &mut interns,
        "saturating_add",
        vec![u128_ty],
        vec![u128_ty, u128_ty],
        u128_ty,
    );
    let f_sat_i128 = make_intrin_fn(
        &mut interns,
        "saturating_sub",
        vec![i128_ty],
        vec![i128_ty, i128_ty],
        i128_ty,
    );
    let items = ItemIndex::new();
    let drop_glue = DropGlueIndex::new();
    let link_table = BTreeMap::new();
    for (label, body) in [("sat_add_u128", &f_sat_u128), ("sat_sub_i128", &f_sat_i128)] {
        let out = try_lower_fn(&FastDevInput {
            name: &JsName::new(label.to_owned()),
            body,
            interns: &interns,
            origins: None,
            table: &interns.types,
            items: &items,
            drop_glue: &drop_glue,
            opts: &opts,
            str_repr: StrWireRepr::from_fat(false),
            track_panic_unwind: false,
            link_table: &link_table,
        });
        assert!(
            matches!(out, FastDevOutcome::Fallback),
            "expected Fallback for `{label}`"
        );
    }

    let f_mul_ovf = make_intrin_fn(
        &mut interns,
        "mul_with_overflow",
        vec![I32],
        vec![I32, I32],
        OVF_I32,
    );
    let (fast, ref_js) = run_both(
        "mul_ovf_i32",
        &f_mul_ovf,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "mul_ovf_i32",
        &fast.js,
        &ref_js,
        "",
        "check(100000, 100000); check(-2147483648, -1); check(7, -6);",
    );

    let f_3way = make_intrin_fn(
        &mut interns,
        "three_way_compare",
        vec![I32],
        vec![I32, I32],
        ORDERING,
    );
    let (fast, ref_js) = run_both(
        "three_way_i32",
        &f_3way,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "three_way_i32",
        &fast.js,
        &ref_js,
        "",
        "check(-1, 2); check(5, 5); check(9, 3);",
    );

    let f_dbor = make_intrin_fn(
        &mut interns,
        "disjoint_bitor",
        vec![BOOL],
        vec![BOOL, BOOL],
        BOOL,
    );
    let (fast, ref_js) = run_both(
        "disjoint_bitor_bool",
        &f_dbor,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "disjoint_bitor_bool",
        &fast.js,
        &ref_js,
        "",
        "check(false, false); check(false, true); check(true, false);",
    );

    // 5. Float intrinsics (`roundf64`, `sqrtf32`, `minimum_number_nsz_f64`, `fmaf64`, `fadd_fast`)
    let f_round = make_intrin_fn(&mut interns, "roundf64", vec![], vec![F64], F64);
    let (fast, ref_js) = run_both("roundf64", &f_round, &interns, None, &opts, false, vec![]);
    run_node_diff(
        "roundf64",
        &fast.js,
        &ref_js,
        "",
        "check(0.5); check(-0.5); check(1.5); check(-1.5); check(2.3); check(-2.7);",
    );

    let f_sqrt32 = make_intrin_fn(&mut interns, "sqrtf32", vec![], vec![F32], F32);
    let (fast, ref_js) = run_both("sqrtf32", &f_sqrt32, &interns, None, &opts, false, vec![]);
    run_node_diff("sqrtf32", &fast.js, &ref_js, "", "check(2.0); check(9.0);");

    let f_min_nsz = make_intrin_fn(
        &mut interns,
        "minimum_number_nsz_f64",
        vec![],
        vec![F64, F64],
        F64,
    );
    let (fast, ref_js) = run_both(
        "min_nsz_f64",
        &f_min_nsz,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "min_nsz_f64",
        &fast.js,
        &ref_js,
        "",
        "check(NaN, 3.0); check(3.0, NaN); check(2.0, 5.0); check(5.0, 2.0);",
    );

    let f_fma = make_intrin_fn(&mut interns, "fmaf64", vec![], vec![F64, F64, F64], F64);
    let (fast, ref_js) = run_both("fmaf64", &f_fma, &interns, None, &opts, false, vec![]);
    run_node_diff("fmaf64", &fast.js, &ref_js, "", "check(1.5, 2.5, 3.25);");

    // 6. `type_name` and `arith_offset`
    let f_tname = make_intrin_fn(&mut interns, "type_name", vec![POINT], vec![], REF_STR);
    let (fast, ref_js) = run_both(
        "type_name_point",
        &f_tname,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff("type_name_point", &fast.js, &ref_js, "", "check();");

    let f_aoff = make_intrin_fn(
        &mut interns,
        "arith_offset",
        vec![I32],
        vec![raw_i32, ISIZE],
        raw_i32,
    );
    let (fast, ref_js) = run_both(
        "arith_offset_i32",
        &f_aoff,
        &interns,
        None,
        &opts,
        false,
        vec![],
    );
    run_node_diff(
        "arith_offset_i32",
        &fast.js,
        &ref_js,
        "",
        "check({ $b: [10, 20, 30], $o: 0 }, 2); check({ $b: [10, 20, 30], $o: 2 }, -1);",
    );
}
