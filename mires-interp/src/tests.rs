//! Interpreter and JIR-R tests: hand-built JIR-S bodies evaluated by the semantic interpreter
//! against pinned values, the same programs as JIR-R functions evaluated by the representation
//! interpreter with equal outcomes, and the JIR-R verifier's accept/reject cases.

use std::num::NonZeroU64;

use mires_jir_ssa::repr::*;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::*;
use mires_object::jir::types::*;

use super::*;

const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const I32: TypeId = TypeId(3);
const U8: TypeId = TypeId(4);
const USIZE: TypeId = TypeId(5);
const F32: TypeId = TypeId(6);
const OPTION: TypeId = TypeId(7);
const POINT: TypeId = TypeId(8);
const ARRAY: TypeId = TypeId(9);
const SLICE: TypeId = TypeId(10);
const REF_POINT: TypeId = TypeId(11);
const REF_I32: TypeId = TypeId(12);
const REF_SLICE: TypeId = TypeId(13);
const REF_ARRAY: TypeId = TypeId(14);
const OVERFLOW: TypeId = TypeId(15);
const ORDERING: TypeId = TypeId(16);
const I64: TypeId = TypeId(17);

fn descriptor(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    let mut js = JsFacts::plain(id);
    js.is_indirect = size == 0;
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(
            size,
            NonZeroU64::new(size.clamp(1, 4)).expect("non-zero align"),
        ),
        js,
    }
}

fn int(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
    let mut descriptor = descriptor(
        id,
        TypeKind::Integer { signed, width },
        u64::from(width.bytes()),
    );
    descriptor.js.shape = JsShape::Int(IntFacts { signed, width });
    descriptor.js.byte_element = width == IntWidth::W8;
    descriptor
}

fn variant(name: StrId, fields: Vec<(FieldKey, TypeId)>, discr: i128) -> VariantDescriptor {
    VariantDescriptor {
        name,
        fields: fields
            .into_iter()
            .map(|(key, ty)| FieldDescriptor { key, ty, offset: 0 })
            .collect(),
        logical_discr: discr,
    }
}

fn reference(id: TypeId, pointee: TypeId, form: PointerForm) -> TypeDescriptor {
    let mut descriptor = descriptor(
        id,
        TypeKind::Reference {
            pointee,
            mutable: true,
        },
        4,
    );
    descriptor.js.shape = JsShape::Pointer(form);
    descriptor
}

/// `()`, `bool`, `i32`, `u8`, `usize`, `f32`, `Option<i32>`, `Point { x, y }`, `[i32; 4]`,
/// `[i32]`, `&mut Point`, `&mut i32`, `&[i32]`, `&[i32; 4]`, `(i32, bool)`, `Ordering`, `i64`.
fn world() -> Interns {
    let mut interns = Interns::new();
    let def = |n: u64| DefinitionId {
        crate_id: 1,
        local_hash: n,
    };
    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let field_0 = interns.intern_str("_0");
    let x = interns.intern_str("x");
    let y = interns.intern_str("y");
    let point = interns.intern_str("Point");
    let less = interns.intern_str("Less");
    let equal = interns.intern_str("Equal");
    let greater = interns.intern_str("Greater");

    interns.intern_type(descriptor(UNIT, TypeKind::Tuple(Vec::new()), 0));
    interns.intern_type(descriptor(BOOL, TypeKind::Bool, 1));
    interns.intern_type(int(I32, true, IntWidth::W32));
    interns.intern_type(int(U8, false, IntWidth::W8));
    interns.intern_type(int(USIZE, false, IntWidth::W32));
    interns.intern_type(int(I64, true, IntWidth::W64));
    interns.intern_type(descriptor(F32, TypeKind::Float(FloatWidth::F32), 4));

    let mut option = descriptor(
        OPTION,
        TypeKind::Adt {
            def: def(10),
            args: vec![I32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    variant(none, Vec::new(), 0),
                    variant(some, vec![(FieldKey::Name(field_0), I32)], 1),
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    option.js.is_indirect = true;
    option.js.needs_clone = true;
    option.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(option);

    let mut point_ty = descriptor(
        POINT,
        TypeKind::Adt {
            def: def(11),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: point,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(x),
                        ty: I32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(y),
                        ty: I32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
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
    array.js.shape = JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: I32,
        offset: 0,
    }]));
    interns.intern_type(array);

    let mut slice = descriptor(SLICE, TypeKind::Slice(I32), 0);
    slice.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap());
    slice.js.is_indirect = true;
    interns.intern_type(slice);

    interns.intern_type(reference(REF_POINT, POINT, PointerForm::Thin));
    interns.intern_type(reference(REF_I32, I32, PointerForm::Slot));
    interns.intern_type(reference(REF_SLICE, SLICE, PointerForm::FatSlice));
    interns.intern_type(reference(REF_ARRAY, ARRAY, PointerForm::Thin));

    let mut overflow = descriptor(OVERFLOW, TypeKind::Tuple(vec![I32, BOOL]), 8);
    overflow.js.is_indirect = true;
    overflow.js.needs_clone = true;
    overflow.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: BOOL,
            offset: 4,
        },
    ]));
    interns.intern_type(overflow);

    let mut ordering = descriptor(
        ORDERING,
        TypeKind::Adt {
            def: def(12),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    variant(less, Vec::new(), -1),
                    variant(equal, Vec::new(), 0),
                    variant(greater, Vec::new(), 1),
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    ordering.js.shape = JsShape::Enum(WireEnumRepr::Number {
        width: IntWidth::W8,
        signed: true,
    });
    interns.intern_type(ordering);
    interns
}

fn item(n: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: n,
        },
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

// JIR-S builders.

fn local(_id: u32, role: LocalRole, ty: TypeId) -> Local {
    Local { role, ty }
}

fn place(local: u32, projection: Vec<Projection>, ty: TypeId) -> Place {
    Place {
        local: LocalId(local),
        projection,
        ty,
    }
}

fn copy(local: u32, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Copy(place(local, Vec::new(), ty)),
    }
}

fn copy_place(place: Place) -> Operand {
    Operand {
        ty: place.ty,
        kind: OperandKind::Copy(place),
    }
}

fn scalar_operand(bits: u128, width: IntWidth, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Constant(Constant::Scalar { bits, width }),
    }
}

fn i32_const(value: i32) -> Operand {
    scalar_operand(value as u32 as u128, IntWidth::W32, I32)
}

fn assign(destination: Place, value: Rvalue) -> Statement {
    Statement {
        kind: StatementKind::Assign { destination, value },
    }
}

fn block(statements: Vec<Statement>, terminator: Terminator) -> BasicBlock {
    BasicBlock {
        cleanup: false,
        statements,
        terminator,
    }
}

fn body(signature_of: Signature, locals: Vec<Local>, blocks: Vec<BasicBlock>) -> Body {
    Body::Function(FnBody {
        item: item(1),
        semantic: BodySemantic::Ordinary,
        signature: signature_of,
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(blocks),
    })
}

fn i32_value(value: i32) -> Value {
    Value::from_int(value as u32 as u128, IntWidth::W32, true)
}

fn no_calls(interns: &Interns, body_: &Body, args: Vec<Value>) -> Outcome {
    let hook = |callee: &DirectItemRef, _: Vec<Value>| -> Result<Value, Trap> {
        Err(Trap::Hook(format!(
            "unexpected call to {}",
            callee.link_name.0
        )))
    };
    let hooks = Hooks::new(&hook);
    run_body(body_, &interns.types, interns, args, &hooks)
}

fn no_calls_func(interns: &Interns, func: &Func, args: Vec<Value>) -> Outcome {
    let hook = |callee: &DirectItemRef, _: Vec<Value>| -> Result<Value, Trap> {
        Err(Trap::Hook(format!(
            "unexpected call to {}",
            callee.link_name.0
        )))
    };
    let hooks = Hooks::new(&hook);
    run_func(func, &interns.types, interns, args, &hooks)
}

/// `fn arith(a: i32, b: i32) -> i32 { let (s, o) = a.overflowing_add(b); assert!(!o); s * 3 }`
/// (wrapping multiply), plus a `u8` shift and an `i64` mask.
fn arith_body() -> Body {
    // _0 ret, _1 a, _2 b, _3 (i32,bool), _4 bool, _5 i32
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Argument, I32),
        local(3, LocalRole::Temporary, OVERFLOW),
        local(4, LocalRole::Temporary, BOOL),
        local(5, LocalRole::Temporary, I32),
    ];
    let field = |base: u32, index: u32, ty: TypeId| {
        place(
            base,
            vec![Projection::Field {
                field: FieldIdx(index),
                ty,
            }],
            ty,
        )
    };
    let entry = block(
        vec![
            assign(
                place(3, Vec::new(), OVERFLOW),
                Rvalue::Binary {
                    op: BinaryOp::AddWithOverflow,
                    left: copy(1, I32),
                    right: copy(2, I32),
                },
            ),
            assign(
                place(4, Vec::new(), BOOL),
                Rvalue::Use(copy_place(field(3, 1, BOOL))),
            ),
        ],
        Terminator::Assert {
            condition: copy(4, BOOL),
            expected: false,
            message: AssertMessage::Overflow {
                op: BinaryOp::Add,
                left: copy(1, I32),
                right: copy(2, I32),
            },
            target: BlockId(1),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        },
    );
    let rest = block(
        vec![
            assign(
                place(5, Vec::new(), I32),
                Rvalue::Use(copy_place(field(3, 0, I32))),
            ),
            assign(
                place(0, Vec::new(), I32),
                Rvalue::Binary {
                    op: BinaryOp::Mul,
                    left: copy(5, I32),
                    right: i32_const(3),
                },
            ),
        ],
        Terminator::Return,
    );
    body(signature(vec![I32, I32], I32), locals, vec![entry, rest])
}

#[test]
fn semantic_arith_wraps_and_asserts() {
    let interns = world();
    let arith = arith_body();
    arith.verify(&interns.types, &interns).unwrap();
    let outcome = no_calls(&interns, &arith, vec![i32_value(2), i32_value(5)]);
    assert_eq!(outcome.ret.unwrap(), i32_value(21));
    assert!(outcome.trace.is_empty());
    // (i32::MAX / 2 + 1) * 3 wraps.
    let outcome = no_calls(&interns, &arith, vec![i32_value(1 << 30), i32_value(0)]);
    assert_eq!(
        outcome.ret.unwrap(),
        i32_value((1_i32 << 30).wrapping_mul(3))
    );
    // Overflowing add trips the assert.
    let trap = no_calls(&interns, &arith, vec![i32_value(i32::MAX), i32_value(1)])
        .ret
        .unwrap_err();
    assert_eq!(trap, Trap::Assert(AssertKind::Overflow));
}

#[test]
fn integer_operators_have_rust_semantics() {
    let interns = world();
    let table = &interns.types;
    let u8v = |v: u8| Value::from_int(u128::from(v), IntWidth::W8, false);
    let i64v = |v: i64| Value::from_int(v as u64 as u128, IntWidth::W64, true);
    // u8 wrapping add and shift by a masked amount.
    let sum = eval::binary(BinaryOp::Add, &u8v(200), &u8v(100), U8, U8, table).unwrap();
    assert_eq!(sum, u8v(44));
    let shifted = eval::binary(BinaryOp::Shl, &u8v(3), &u8v(9), U8, U8, table).unwrap();
    assert_eq!(shifted, u8v(6));
    // i64 arithmetic stays exact and wraps at 64 bits.
    let product = eval::binary(BinaryOp::Mul, &i64v(i64::MAX), &i64v(2), I64, I64, table).unwrap();
    assert_eq!(product, i64v(-2));
    let overflow = eval::binary(
        BinaryOp::MulWithOverflow,
        &i64v(1 << 62),
        &i64v(4),
        I64,
        OVERFLOW,
        table,
    )
    .unwrap();
    assert_eq!(
        overflow,
        Value::Aggregate {
            ty: OVERFLOW,
            variant: 0,
            fields: vec![i64v(0), Value::Bool(true)]
        }
    );
    // Signed division rounds toward zero, remainder keeps the dividend's sign.
    let quotient = eval::binary(
        BinaryOp::Div,
        &i32_value(-7),
        &i32_value(2),
        I32,
        I32,
        table,
    )
    .unwrap();
    assert_eq!(quotient, i32_value(-3));
    let remainder = eval::binary(
        BinaryOp::Rem,
        &i32_value(-7),
        &i32_value(2),
        I32,
        I32,
        table,
    )
    .unwrap();
    assert_eq!(remainder, i32_value(-1));
    assert_eq!(
        eval::binary(BinaryOp::Div, &i32_value(1), &i32_value(0), I32, I32, table),
        Err(Trap::Ub("division by zero"))
    );
    // Cmp yields the Ordering variant.
    let less = eval::binary(
        BinaryOp::Cmp,
        &i32_value(1),
        &i32_value(2),
        I32,
        ORDERING,
        table,
    )
    .unwrap();
    assert_eq!(
        less,
        Value::Aggregate {
            ty: ORDERING,
            variant: 0,
            fields: Vec::new()
        }
    );
    // Unsigned shift right is logical.
    let shr = eval::binary(BinaryOp::Shr, &u8v(0x80), &u8v(7), U8, U8, table).unwrap();
    assert_eq!(shr, u8v(1));
    // f32 arithmetic rounds to single precision after every op.
    let heap = Heap::new();
    let third = eval::binary(
        BinaryOp::Div,
        &Value::Float(FloatVal::F32(1.0)),
        &Value::Float(FloatVal::F32(3.0)),
        F32,
        F32,
        table,
    )
    .unwrap();
    assert_eq!(third, Value::Float(FloatVal::F32(1.0_f32 / 3.0_f32)));
    // Casts: saturating float to int, sign extension, truncation.
    assert_eq!(
        eval::cast(
            CastKind::FloatToInt,
            &Value::Float(FloatVal::F64(1e10)),
            I32,
            table,
            &heap
        )
        .unwrap(),
        i32_value(i32::MAX)
    );
    assert_eq!(
        eval::cast(
            CastKind::FloatToInt,
            &Value::Float(FloatVal::F64(f64::NAN)),
            I32,
            table,
            &heap
        )
        .unwrap(),
        i32_value(0)
    );
    assert_eq!(
        eval::cast(CastKind::IntToInt, &i32_value(-1), U8, table, &heap).unwrap(),
        u8v(255)
    );
    assert_eq!(
        eval::cast(CastKind::IntToInt, &i32_value(-1), I64, table, &heap).unwrap(),
        i64v(-1)
    );
    assert_eq!(
        eval::cast(CastKind::IntToInt, &u8v(255), I32, table, &heap).unwrap(),
        i32_value(255)
    );
    assert_eq!(
        eval::unary(UnaryOp::Neg, &i32_value(i32::MIN)).unwrap(),
        i32_value(i32::MIN)
    );
    assert_eq!(eval::unary(UnaryOp::Not, &u8v(0x0f)).unwrap(), u8v(0xf0));
}

/// `fn unwrap_or_neg(o: Option<i32>) -> i32 { match o { Some(v) => v, None => -1 } }`.
fn enum_body() -> Body {
    // _0 ret, _1 o, _2 discr (i32 in this world), _3 v
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, OPTION),
        local(2, LocalRole::Temporary, I32),
        local(3, LocalRole::Temporary, I32),
    ];
    let entry = block(
        vec![assign(
            place(2, Vec::new(), I32),
            Rvalue::Discriminant(place(1, Vec::new(), OPTION)),
        )],
        Terminator::Switch {
            discriminant: copy(2, I32),
            targets: vec![(1, BlockId(1))],
            otherwise: BlockId(2),
        },
    );
    let some = block(
        vec![
            assign(
                place(3, Vec::new(), I32),
                Rvalue::Use(copy_place(place(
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
                ))),
            ),
            assign(place(0, Vec::new(), I32), Rvalue::Use(copy(3, I32))),
        ],
        Terminator::Return,
    );
    let none = block(
        vec![assign(
            place(0, Vec::new(), I32),
            Rvalue::Use(i32_const(-1)),
        )],
        Terminator::Return,
    );
    body(
        signature(vec![OPTION], I32),
        locals,
        vec![entry, some, none],
    )
}

fn some(value: i32) -> Value {
    Value::Aggregate {
        ty: OPTION,
        variant: 1,
        fields: vec![i32_value(value)],
    }
}

fn none() -> Value {
    Value::Aggregate {
        ty: OPTION,
        variant: 0,
        fields: Vec::new(),
    }
}

#[test]
fn semantic_enum_switch_and_downcast() {
    let interns = world();
    let enum_ = enum_body();
    enum_.verify(&interns.types, &interns).unwrap();
    assert_eq!(
        no_calls(&interns, &enum_, vec![some(7)]).ret.unwrap(),
        i32_value(7)
    );
    assert_eq!(
        no_calls(&interns, &enum_, vec![none()]).ret.unwrap(),
        i32_value(-1)
    );
}

/// `fn through_ref() -> i32 { let mut p = Point { x: 1, y: 2 }; let r = &mut p; r.y = 5; p.x + p.y
/// }`.
fn struct_ref_body() -> Body {
    // _0 ret, _1 p, _2 r
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Temporary, POINT),
        local(2, LocalRole::Temporary, REF_POINT),
    ];
    let point_def = DefinitionId {
        crate_id: 1,
        local_hash: 11,
    };
    let entry = block(
        vec![
            assign(
                place(1, Vec::new(), POINT),
                Rvalue::Aggregate {
                    kind: AggregateKind::Adt {
                        definition: point_def,
                        variant: VariantIdx(0),
                        active_field: None,
                    },
                    result: POINT,
                    operands: vec![i32_const(1), i32_const(2)],
                },
            ),
            assign(
                place(2, Vec::new(), REF_POINT),
                Rvalue::Reference {
                    kind: BorrowKind::Mutable,
                    place: place(1, Vec::new(), POINT),
                },
            ),
            assign(
                place(
                    2,
                    vec![
                        Projection::Deref,
                        Projection::Field {
                            field: FieldIdx(1),
                            ty: I32,
                        },
                    ],
                    I32,
                ),
                Rvalue::Use(i32_const(5)),
            ),
            assign(
                place(0, Vec::new(), I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy_place(place(
                        1,
                        vec![Projection::Field {
                            field: FieldIdx(0),
                            ty: I32,
                        }],
                        I32,
                    )),
                    right: copy_place(place(
                        1,
                        vec![Projection::Field {
                            field: FieldIdx(1),
                            ty: I32,
                        }],
                        I32,
                    )),
                },
            ),
        ],
        Terminator::Return,
    );
    body(signature(Vec::new(), I32), locals, vec![entry])
}

#[test]
fn semantic_struct_field_write_through_reference() {
    let interns = world();
    let struct_ref = struct_ref_body();
    struct_ref.verify(&interns.types, &interns).unwrap();
    assert_eq!(
        no_calls(&interns, &struct_ref, Vec::new()).ret.unwrap(),
        i32_value(6)
    );
}

/// `fn index(i: usize) -> i32 { let a = [10, 20, 30, 40]; let s: &[i32] = &a; s[i] }` with the
/// bounds assert MIR emits.
fn slice_body() -> Body {
    // _0 ret, _1 i, _2 a, _3 &[i32;4], _4 &[i32], _5 len, _6 in-bounds
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, USIZE),
        local(2, LocalRole::Temporary, ARRAY),
        local(3, LocalRole::Temporary, REF_ARRAY),
        local(4, LocalRole::Temporary, REF_SLICE),
        local(5, LocalRole::Temporary, USIZE),
        local(6, LocalRole::Temporary, BOOL),
    ];
    let entry = block(
        vec![
            assign(
                place(2, Vec::new(), ARRAY),
                Rvalue::Aggregate {
                    kind: AggregateKind::Array(I32),
                    result: ARRAY,
                    operands: vec![i32_const(10), i32_const(20), i32_const(30), i32_const(40)],
                },
            ),
            assign(
                place(3, Vec::new(), REF_ARRAY),
                Rvalue::Reference {
                    kind: BorrowKind::Shared,
                    place: place(2, Vec::new(), ARRAY),
                },
            ),
            assign(
                place(4, Vec::new(), REF_SLICE),
                Rvalue::Cast {
                    kind: CastKind::PointerCoercion,
                    value: copy(3, REF_ARRAY),
                    result: REF_SLICE,
                },
            ),
            assign(
                place(5, Vec::new(), USIZE),
                Rvalue::Unary {
                    op: UnaryOp::PtrMetadata,
                    value: copy(4, REF_SLICE),
                },
            ),
            assign(
                place(6, Vec::new(), BOOL),
                Rvalue::Binary {
                    op: BinaryOp::Lt,
                    left: copy(1, USIZE),
                    right: copy(5, USIZE),
                },
            ),
        ],
        Terminator::Assert {
            condition: copy(6, BOOL),
            expected: true,
            message: AssertMessage::BoundsCheck {
                length: copy(5, USIZE),
                index: copy(1, USIZE),
            },
            target: BlockId(1),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        },
    );
    let read = block(
        vec![assign(
            place(0, Vec::new(), I32),
            Rvalue::Use(copy_place(place(
                4,
                vec![Projection::Deref, Projection::Index(LocalId(1))],
                I32,
            ))),
        )],
        Terminator::Return,
    );
    body(signature(vec![USIZE], I32), locals, vec![entry, read])
}

#[test]
fn semantic_slice_index_with_bounds_check() {
    let interns = world();
    let slice = slice_body();
    slice.verify(&interns.types, &interns).unwrap();
    assert_eq!(
        no_calls(&interns, &slice, vec![Value::usize(2)])
            .ret
            .unwrap(),
        i32_value(30)
    );
    assert_eq!(
        no_calls(&interns, &slice, vec![Value::usize(4)])
            .ret
            .unwrap_err(),
        Trap::Assert(AssertKind::BoundsCheck)
    );
}

/// `fn cell() -> i32 { let mut x = 1; let r = &mut x; *r = *r + 41; x }`.
fn cell_body() -> Body {
    // _0 ret, _1 x, _2 r
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Temporary, I32),
        local(2, LocalRole::Temporary, REF_I32),
    ];
    let deref = place(2, vec![Projection::Deref], I32);
    let entry = block(
        vec![
            assign(place(1, Vec::new(), I32), Rvalue::Use(i32_const(1))),
            assign(
                place(2, Vec::new(), REF_I32),
                Rvalue::Reference {
                    kind: BorrowKind::Mutable,
                    place: place(1, Vec::new(), I32),
                },
            ),
            assign(
                deref.clone(),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy_place(deref),
                    right: i32_const(41),
                },
            ),
            assign(place(0, Vec::new(), I32), Rvalue::Use(copy(1, I32))),
        ],
        Terminator::Return,
    );
    body(signature(Vec::new(), I32), locals, vec![entry])
}

#[test]
fn semantic_cell_write_through_reference() {
    let interns = world();
    let cell = cell_body();
    cell.verify(&interns.types, &interns).unwrap();
    assert_eq!(
        no_calls(&interns, &cell, Vec::new()).ret.unwrap(),
        i32_value(42)
    );
}

#[test]
fn semantic_traces_calls_and_drops() {
    let interns = world();
    let mut interns_mut = interns;
    let link = interns_mut.intern_str("callee$h1");
    let interns = interns_mut;
    // _0 ret, _1 arg, _2 point (dropped)
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, POINT),
    ];
    let entry = block(
        vec![assign(
            place(2, Vec::new(), POINT),
            Rvalue::Aggregate {
                kind: AggregateKind::Adt {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 11,
                    },
                    variant: VariantIdx(0),
                    active_field: None,
                },
                result: POINT,
                operands: vec![copy(1, I32), i32_const(0)],
            },
        )],
        Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: item(9),
                link_name: link,
            }),
            semantic: CallSemantic::Ordinary,
            arguments: vec![copy(1, I32)],
            destination: place(0, Vec::new(), I32),
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    );
    let drop = block(
        Vec::new(),
        Terminator::Drop {
            place: place(2, Vec::new(), POINT),
            target: BlockId(2),
            unwind: Unwind::Continue,
            replace: false,
            async_drop: None,
            glue: DropGlue::Direct(DirectItemRef {
                item: item(8),
                link_name: link,
            }),
        },
    );
    let ret = block(Vec::new(), Terminator::Return);
    let traced = body(signature(vec![I32], I32), locals, vec![entry, drop, ret]);
    let hook = |callee: &DirectItemRef, args: Vec<Value>| -> Result<Value, Trap> {
        assert_eq!(callee.link_name, link);
        let arg = args[0].as_int().unwrap();
        Ok(i32_value(arg as i32 * 2))
    };
    let hooks = Hooks::new(&hook);
    let outcome = run_body(
        &traced,
        &interns.types,
        &interns,
        vec![i32_value(21)],
        &hooks,
    );
    assert_eq!(outcome.ret.unwrap(), i32_value(42));
    assert_eq!(
        outcome.trace,
        vec![
            Event::Call {
                callee: DirectItemRef {
                    item: item(9),
                    link_name: link
                },
                args: vec![i32_value(21)],
                result: Ok(i32_value(42)),
            },
            Event::Drop {
                ty: POINT,
                value: Value::Aggregate {
                    ty: POINT,
                    variant: 0,
                    fields: vec![i32_value(21), i32_value(0)]
                },
            },
        ]
    );
}

#[test]
fn failed_hooks_remain_in_the_call_trace() {
    let mut interns = world();
    let name = interns.intern_str("throws");
    let callee = DirectItemRef {
        item: item(9),
        link_name: name,
    };
    let source = body(
        signature(vec![I32], I32),
        vec![
            local(0, LocalRole::Return, I32),
            local(1, LocalRole::Argument, I32),
        ],
        vec![
            block(
                Vec::new(),
                Terminator::Call(Call {
                    callee: Callee::Direct(callee),
                    arguments: vec![copy(1, I32)],
                    destination: place(0, vec![], I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            ),
            block(Vec::new(), Terminator::Return),
        ],
    );
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let arg = b.param(I32, ORIGIN);
    let result = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: callee.item,
                link_name: name,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        ORIGIN,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
    let func = b.finish();
    source.verify(&interns.types, &interns).unwrap();
    func.verify(&interns.types).unwrap();
    let hook = |_: &DirectItemRef, _: Vec<Value>| Err(Trap::Unwind);
    let hooks = Hooks::new(&hook);
    let semantic = run_body(
        &source,
        &interns.types,
        &interns,
        vec![i32_value(21)],
        &hooks,
    );
    let repr = run_func(&func, &interns.types, &interns, vec![i32_value(21)], &hooks);
    assert_eq!(
        Canon::new().canonical_outcome(&semantic),
        Canon::new().canonical_outcome(&repr)
    );
    assert_eq!(semantic.ret, Err(Trap::Unwind));
    assert_eq!(
        semantic.trace,
        vec![Event::Call {
            callee,
            args: vec![i32_value(21)],
            result: Err(Trap::Unwind),
        }]
    );
}

#[test]
fn memory_constants_reconstruct_transparent_wrappers() {
    let mut interns = world();
    let wrapper = TypeId(18);
    let name = interns.intern_str("Wrapper");
    let mut ty = descriptor(
        wrapper,
        TypeKind::Adt {
            def: item(18).definition,
            args: vec![OPTION],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: UNIT,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: OPTION,
                        offset: 0,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    ty.js.transparent = Some(TransparentField {
        field: FieldIdx(1),
        ty: OPTION,
    });
    ty.js.peeled = OPTION;
    interns.intern_type(ty);
    for (variant, fields) in [
        (0, vec![]),
        (
            1,
            vec![ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            }],
        ),
    ] {
        let tree = ConstTree::Variant {
            variant: VariantIdx(variant),
            fields,
        };
        let expected = Value::Aggregate {
            ty: wrapper,
            variant: 0,
            fields: vec![
                Value::Unit,
                Value::Aggregate {
                    ty: OPTION,
                    variant,
                    fields: if variant == 0 {
                        vec![]
                    } else {
                        vec![i32_value(42)]
                    },
                },
            ],
        };
        assert_eq!(
            eval::const_tree(&tree, wrapper, &interns.types, &interns),
            Ok(expected)
        );
    }
    assert!(matches!(
        eval::const_tree(
            &ConstTree::Variant {
                variant: VariantIdx(2),
                fields: vec![]
            },
            wrapper,
            &interns.types,
            &interns,
        ),
        Err(Trap::Malformed(_))
    ));
}

#[test]
fn heap_write_history_survives_same_values_and_restoration() {
    let interns = world();
    let mut heap = Heap::new();
    let original = Value::Aggregate {
        ty: POINT,
        variant: 0,
        fields: vec![i32_value(1), i32_value(2)],
    };
    let id = heap.alloc(original.clone());
    let root = Location::root(id);
    let field = root.child(Step::Field(0));
    let field_path = WritePath::root(id).child(Step::Field(0), Some((POINT, None)));
    let other = heap.alloc(i32_value(1));
    assert_eq!(heap.read(&root).unwrap(), original);
    {
        let slot = heap.slot_for_write(&field_path, &interns.types).unwrap();
        assert_eq!(slot.as_value(), Some(&i32_value(1)));
    }
    assert!(!heap.was_written(id));
    heap.write(&field, i32_value(1)).unwrap();
    assert!(heap.was_written(id));
    assert!(!heap.was_written(other));
    heap.write(&field, i32_value(42)).unwrap();
    heap.write(&field, i32_value(1)).unwrap();
    assert_eq!(heap.read(&root).unwrap(), original);
    assert!(heap.was_written(id));

    let uninitialized = heap.alloc_uninit();
    assert!(heap.read(&Location::root(uninitialized)).is_err());
    let field = Location::root(uninitialized).child(Step::Field(0));
    let uninit_path = WritePath::root(uninitialized).child(Step::Field(0), Some((POINT, None)));
    heap.slot_for_write(&uninit_path, &interns.types).unwrap();
    assert!(heap.was_written(uninitialized));
    assert_eq!(heap.read(&field).unwrap(), Value::Undef);

    let enum_id = heap.alloc(Value::Aggregate {
        ty: OPTION,
        variant: 0,
        fields: vec![],
    });
    let enum_location = Location::root(enum_id);
    {
        let mut slot = heap.slot(&enum_location).unwrap();
        eval::set_discriminant(&mut slot, 0, OPTION, &interns.types).unwrap();
    }
    assert!(heap.was_written(enum_id));

    let untouched = heap.alloc(original);
    let invalid = Location::root(untouched).child(Step::Field(9));
    assert!(heap.slot(&invalid).is_err());
    assert!(!heap.was_written(untouched));
}

// JIR-R.

const ORIGIN: OriginId = OriginId(0);

/// The JIR-R lowering of [`arith_body`].
fn arith_func() -> Func {
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, I32], I32));
    let entry = FuncBuilder::ENTRY;
    let a = b.param(I32, ORIGIN);
    let bb = b.param(I32, ORIGIN);
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::AddWithOverflow,
            l: a,
            r: bb,
            ty: I32,
        },
        OVERFLOW,
        ORIGIN,
    );
    let overflowed = b.op(
        entry,
        OpKind::Field {
            base: sum,
            variant: None,
            field: 1,
        },
        BOOL,
        ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Assert {
            cond: overflowed,
            expected: false,
            msg: RAssertMessage::Overflow {
                op: BinaryOp::Add,
                left: a,
                right: bb,
            },
            track_caller: CallerLocation::None,
        },
        ORIGIN,
    );
    let rest = b.block();
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(rest)));
    let value = b.op(
        rest,
        OpKind::Field {
            base: sum,
            variant: None,
            field: 0,
        },
        I32,
        ORIGIN,
    );
    let three = b.op(
        rest,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let product = b.op(
        rest,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: value,
            r: three,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    b.terminate(rest, RTerm::Return(Some(product)));
    b.finish()
}

/// The JIR-R lowering of [`enum_body`], with the result as a block argument.
fn enum_func() -> Func {
    let mut b = FuncBuilder::new(item(1), signature(vec![OPTION], I32));
    let entry = FuncBuilder::ENTRY;
    let o = b.param(OPTION, ORIGIN);
    let discr = b.op(entry, OpKind::Discriminant(o), I32, ORIGIN);
    let some = b.block();
    let none = b.block();
    let join = b.block();
    let result = b.block_param(join, I32, ORIGIN);
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, some)],
            default: BlockTarget::bare(none),
        },
    );
    let v = b.op(
        some,
        OpKind::Field {
            base: o,
            variant: Some(1),
            field: 0,
        },
        I32,
        ORIGIN,
    );
    b.terminate(some, RTerm::Goto(BlockTarget::new(join, vec![v])));
    let minus_one = b.op(
        none,
        OpKind::Const(ConstTree::Scalar {
            bits: u32::MAX as u128,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    b.terminate(none, RTerm::Goto(BlockTarget::new(join, vec![minus_one])));
    b.terminate(join, RTerm::Return(Some(result)));
    b.finish()
}

/// The JIR-R lowering of [`cell_body`]: `x` is a boxed cell.
fn cell_func() -> Func {
    let mut b = FuncBuilder::new(item(1), signature(Vec::new(), I32));
    let entry = FuncBuilder::ENTRY;
    let x = b.cell(I32, true, ORIGIN);
    b.effect(entry, OpKind::CellAlloc(x), ORIGIN);
    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    b.effect(entry, OpKind::CellStore { cell: x, v: one }, ORIGIN);
    let r = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(x),
            path: Vec::new(),
            mutable: true,
        },
        REF_I32,
        ORIGIN,
    );
    let current = b.op(entry, OpKind::Deref(r), I32, ORIGIN);
    let forty_one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 41,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: current,
            r: forty_one,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    b.effect(entry, OpKind::StoreThrough { ptr: r, v: sum }, ORIGIN);
    let result = b.op(entry, OpKind::CellLoad(x), I32, ORIGIN);
    b.terminate(entry, RTerm::Return(Some(result)));
    b.finish()
}

/// The JIR-R lowering of [`struct_ref_body`] with the struct as an SSA value written through
/// `SetField` on a borrow.
fn struct_ref_func() -> Func {
    let mut b = FuncBuilder::new(item(1), signature(Vec::new(), I32));
    let entry = FuncBuilder::ENTRY;
    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let two = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let p = b.op(
        entry,
        OpKind::Aggregate {
            ty: POINT,
            variant: 0,
            active_field: None,
            fields: vec![one, two],
        },
        POINT,
        ORIGIN,
    );
    let r = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(p),
            path: Vec::new(),
            mutable: true,
        },
        REF_POINT,
        ORIGIN,
    );
    let five = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let field_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(r),
            path: vec![Proj::Deref, Proj::Field { field: 1, ty: I32 }],
            mutable: true,
        },
        REF_I32,
        ORIGIN,
    );
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: field_ref,
            v: five,
        },
        ORIGIN,
    );
    let x = b.op(
        entry,
        OpKind::Field {
            base: p,
            variant: None,
            field: 0,
        },
        I32,
        ORIGIN,
    );
    let y = b.op(
        entry,
        OpKind::Field {
            base: p,
            variant: None,
            field: 1,
        },
        I32,
        ORIGIN,
    );
    let sum = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    b.terminate(entry, RTerm::Return(Some(sum)));
    b.finish()
}

#[test]
fn repr_and_semantic_interpreters_agree() {
    let interns = world();
    let cases: Vec<(Body, Func, Vec<Vec<Value>>)> = vec![
        (
            arith_body(),
            arith_func(),
            vec![
                vec![i32_value(2), i32_value(5)],
                vec![i32_value(1 << 30), i32_value(0)],
                vec![i32_value(i32::MAX), i32_value(1)],
            ],
        ),
        (enum_body(), enum_func(), vec![vec![some(7)], vec![none()]]),
        (cell_body(), cell_func(), vec![Vec::new()]),
        (struct_ref_body(), struct_ref_func(), vec![Vec::new()]),
    ];
    for (body_, func, arg_sets) in cases {
        body_.verify(&interns.types, &interns).unwrap();
        func.verify(&interns.types).unwrap();
        for args in arg_sets {
            let semantic = no_calls(&interns, &body_, args.clone());
            let repr = no_calls_func(&interns, &func, args);
            assert_eq!(
                Canon::new().canonical_outcome(&semantic),
                Canon::new().canonical_outcome(&repr)
            );
        }
    }
}

#[test]
fn repr_slice_view_and_moves() {
    let interns = world();
    // fn f(i: usize) -> i32 { let a = [10,20,30,40]; let s: &[i32] = &a; s[i] } with a Move.
    let mut b = FuncBuilder::new(item(1), signature(vec![USIZE], I32));
    let entry = FuncBuilder::ENTRY;
    let i = b.param(USIZE, ORIGIN);
    let elements: Vec<ValueId> = [10, 20, 30, 40]
        .into_iter()
        .map(|n| {
            b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: n,
                    width: IntWidth::W32,
                }),
                I32,
                ORIGIN,
            )
        })
        .collect();
    let array = b.op(
        entry,
        OpKind::Aggregate {
            ty: ARRAY,
            variant: 0,
            active_field: None,
            fields: elements,
        },
        ARRAY,
        ORIGIN,
    );
    let moved = b.op(entry, OpKind::Move(array), ARRAY, ORIGIN);
    let array_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(moved),
            path: Vec::new(),
            mutable: false,
        },
        REF_ARRAY,
        ORIGIN,
    );
    let slice = b.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: array_ref,
            from: REF_ARRAY,
            to: REF_SLICE,
        },
        REF_SLICE,
        ORIGIN,
    );
    let len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ty: REF_SLICE,
        },
        USIZE,
        ORIGIN,
    );
    let in_bounds = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: len,
            ty: USIZE,
        },
        BOOL,
        ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Assert {
            cond: in_bounds,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: i,
            },
            track_caller: CallerLocation::None,
        },
        ORIGIN,
    );
    let element_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![Proj::Deref, Proj::Index(i)],
            mutable: false,
        },
        REF_I32,
        ORIGIN,
    );
    let element = b.op(entry, OpKind::Deref(element_ref), I32, ORIGIN);
    b.terminate(entry, RTerm::Return(Some(element)));
    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let semantic = slice_body();
    for index in [0_u64, 2, 4] {
        assert_eq!(
            Canon::new().canonical_outcome(&no_calls_func(
                &interns,
                &func,
                vec![Value::usize(index)]
            )),
            Canon::new().canonical_outcome(&no_calls(
                &interns,
                &semantic,
                vec![Value::usize(index)]
            ))
        );
    }
    // A use of the moved-from array is rejected.
    let mut broken = func;
    broken.blocks[RBlockId(0)].plain_ops.push(Op {
        result: None,
        origin: ORIGIN,
        kind: OpKind::Drop {
            root: Root::Value(array),
            path: Vec::new(),
            glue: DropGlue::None,
        },
    });
    let error = broken.verify(&interns.types).unwrap_err();
    assert_eq!(error.kind, mires_object::jir::VerifyErrorKind::UseAfterMove);
    assert!(error.message.contains("after being moved"), "{error}");
}

#[test]
fn repr_loop_with_block_arguments() {
    let interns = world();
    // fn sum_to(n: i32) -> i32 { let mut acc = 0; let mut i = 0; while i < n { acc += i; i += 1 }
    // acc }
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let entry = FuncBuilder::ENTRY;
    let n = b.param(I32, ORIGIN);
    let zero = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let header = b.block();
    let acc = b.block_param(header, I32, ORIGIN);
    let i = b.block_param(header, I32, ORIGIN);
    let body_ = b.block();
    let exit = b.block();
    b.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
    );
    let cond = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i,
            r: n,
            ty: I32,
        },
        BOOL,
        ORIGIN,
    );
    b.terminate(
        header,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body_),
        },
    );
    let acc2 = b.op(
        body_,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: acc,
            r: i,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    let one = b.op(
        body_,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let i2 = b.op(
        body_,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i,
            r: one,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    b.terminate(body_, RTerm::Goto(BlockTarget::new(header, vec![acc2, i2])));
    b.terminate(exit, RTerm::Return(Some(acc)));
    let func = b.finish();
    func.verify(&interns.types).unwrap();
    assert_eq!(
        no_calls_func(&interns, &func, vec![i32_value(5)])
            .ret
            .unwrap(),
        i32_value(10)
    );
    let doms = Dominators::of(&func);
    assert_eq!(doms.rpo, vec![entry, header, body_, exit]);
    assert!(doms.dominates(header, exit));
    assert!(!doms.dominates(body_, exit));

    // A value defined in the loop body does not dominate the exit.
    let mut broken = func.clone();
    broken.blocks[exit].term = RTerm::Return(Some(acc2));
    let error = broken.verify(&interns.types).unwrap_err();
    assert!(error.message.contains("not dominated"), "{error}");

    // The step budget catches an endless loop.
    let mut endless = func;
    endless.blocks[body_].term = RTerm::Goto(BlockTarget::new(header, vec![acc2, i]));
    let hook = |_: &DirectItemRef, _: Vec<Value>| -> Result<Value, Trap> {
        Err(Trap::Hook(String::new()))
    };
    let hooks = Hooks {
        call: &hook,
        drop: None,
        step_limit: 1_000,
    };
    assert_eq!(
        run_func(
            &endless,
            &interns.types,
            &interns,
            vec![i32_value(5)],
            &hooks
        )
        .ret
        .unwrap_err(),
        Trap::Steps
    );
}

#[test]
fn repr_verifier_rejects_broken_functions() {
    let interns = world();
    let table = &interns.types;
    let good = enum_func();
    good.verify(table).unwrap();

    let expect = |mutate: &dyn Fn(&mut Func), needle: &str| {
        let mut func = good.clone();
        mutate(&mut func);
        let error = func.verify(table).unwrap_err();
        assert!(error.message.contains(needle), "{needle:?} not in {error}");
    };

    expect(
        &|f| f.values[ValueId(0)].carrier = Carrier::NativeBox,
        "no committed plan allows",
    );
    // The same function verifies once a plan says it committed that carrier, which is the one
    // door a non-baseline carrier comes through.
    {
        let mut func = good.clone();
        func.values[ValueId(0)].carrier = Carrier::NativeBox;
        func.verify_carriers(table, CarrierPolicy::BASELINE.with(Carrier::NativeBox))
            .unwrap();
    }

    let policy = CarrierPolicy::BASELINE.with(Carrier::FmtKernel);
    let with_policy = |mutate: &dyn Fn(&mut Func), needle: &str| {
        let mut func = good.clone();
        mutate(&mut func);
        let error = func.verify_carriers(table, policy).unwrap_err();
        assert!(error.message.contains(needle), "{needle:?} not in {error}");
    };
    with_policy(
        &|f| f.values[ValueId(2)].carrier = Carrier::FmtKernel,
        "as Baseline to v2 as FmtKernel",
    );
    expect(&|f| f.params_mut().clear(), "JavaScript parameters");
    expect(
        &|f| f.blocks[RBlockId(1)].term = RTerm::Goto(BlockTarget::bare(RBlockId(3))),
        "passes 0 arguments to 1",
    );
    expect(
        &|f| f.blocks[RBlockId(1)].term = RTerm::Goto(BlockTarget::bare(RBlockId(9))),
        "missing block",
    );
    expect(
        &|f| {
            if let RTerm::Switch { cases, .. } = &mut f.blocks[RBlockId(0)].term {
                cases.push(SwitchCase::bare(1, RBlockId(2)));
            }
        },
        "duplicate case",
    );
    expect(
        &|f| {
            if let RTerm::Switch { scrut_ty, .. } = &mut f.blocks[RBlockId(0)].term {
                *scrut_ty = BOOL;
            }
        },
        "switch scrutinee",
    );
    // A second definition of an existing value.
    expect(
        &|f| {
            let existing = f.blocks[RBlockId(1)].plain_ops[0].result;
            f.blocks[RBlockId(2)].plain_ops[0].result = existing;
        },
        "defined twice",
    );
    // A block argument of the wrong type.
    expect(
        &|f| {
            let bad = f.values.push(ValueDef {
                ty: BOOL,
                carrier: Carrier::Baseline,
                origin: ORIGIN,
            });
            f.blocks[RBlockId(2)].plain_ops.push(Op {
                result: Some(bad),
                origin: ORIGIN,
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
            });
            f.blocks[RBlockId(2)].term = RTerm::Goto(BlockTarget::new(RBlockId(3), vec![bad]));
        },
        "block argument",
    );
    // A cell used before its alloc.
    expect(
        &|f| {
            let cell = f.cells.push(CellDef {
                ty: I32,
                boxed: true,
                preserve_identity: false,
                origin: ORIGIN,
            });
            let v = f.values.push(ValueDef {
                ty: I32,
                carrier: Carrier::Baseline,
                origin: ORIGIN,
            });
            f.blocks[RBlockId(0)].plain_ops.push(Op {
                result: Some(v),
                origin: ORIGIN,
                kind: OpKind::CellLoad(cell),
            });
        },
        "before being allocated",
    );
    // A borrow of a direct SSA value.
    expect(
        &|f| {
            let v = f.values.push(ValueDef {
                ty: REF_I32,
                carrier: Carrier::Baseline,
                origin: ORIGIN,
            });
            f.blocks[RBlockId(1)].plain_ops.push(Op {
                result: Some(v),
                origin: ORIGIN,
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(1)),
                    path: Vec::new(),
                    mutable: false,
                },
            });
        },
        "address of a direct value",
    );
    // A value op without a result.
    expect(
        &|f| f.blocks[RBlockId(1)].plain_ops[0].result = None,
        "must define a value",
    );
    // Return type disagreement.
    expect(
        &|f| f.blocks[RBlockId(3)].term = RTerm::Return(Some(ValueId(0))),
        "return",
    );
}

#[test]
fn repr_copy_and_move_preserve_carriers() {
    let interns = world();
    let policy = CarrierPolicy::BASELINE.with(Carrier::NativeBox);
    for moved in [false, true] {
        for carrier in [Carrier::Baseline, Carrier::NativeBox] {
            let mut builder = FuncBuilder::new(item(1), signature(vec![REF_SLICE], REF_SLICE));
            let source = builder.param(REF_SLICE, ORIGIN);
            let op = if moved {
                OpKind::Move(source)
            } else {
                OpKind::Copy(source)
            };
            let result = builder.op(FuncBuilder::ENTRY, op, REF_SLICE, ORIGIN);
            builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
            let mut func = builder.finish();
            func.values[source].carrier = carrier;
            func.values[result].carrier = carrier;
            func.verify_carriers(&interns.types, policy).unwrap();

            func.values[result].carrier = if carrier == Carrier::Baseline {
                Carrier::NativeBox
            } else {
                Carrier::Baseline
            };
            let error = func.verify_carriers(&interns.types, policy).unwrap_err();
            assert!(error.message.contains("but writes v"), "{error}");
        }
    }
}

#[test]
fn repr_direct_callees_share_heap_budget_and_failures() {
    let mut interns = world();
    let name = interns.intern_str("callee");
    let make_caller = |ty| {
        let mut b = FuncBuilder::new(item(1), signature(vec![ty], ty));
        let arg = b.param(ty, ORIGIN);
        let result = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: name,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ty,
            ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
        b.finish()
    };
    let mut b = FuncBuilder::new(item(2), signature(vec![REF_I32], REF_I32));
    let pointer = b.param(REF_I32, ORIGIN);
    let value = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::StoreThrough {
            ptr: pointer,
            v: value,
        },
        ORIGIN,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(pointer)));
    let callee = b.finish();
    let caller = make_caller(REF_I32);
    caller.verify(&interns.types).unwrap();
    callee.verify(&interns.types).unwrap();
    let hook = |_: &DirectItemRef, _: Vec<Value>| Ok(i32_value(99));
    let hooks = Hooks::new(&hook);
    let callees = BTreeMap::from([(name, &callee)]);
    let mut heap = Heap::new();
    let location = Location::root(heap.alloc(i32_value(1)));
    let pointer = Value::Ptr(location.clone());
    let mut interpreter =
        ReprInterpreter::new(&caller, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&callees);
    assert_eq!(interpreter.run(vec![pointer.clone()]).unwrap(), pointer);
    assert!(
        matches!(interpreter.trace.last(), Some(Event::Call { result, .. }) if result == &Ok(pointer.clone()))
    );
    assert_eq!(heap.read(&location).unwrap(), i32_value(42));

    // A value-only hook can return the pointer but cannot perform the callee's write.
    let mut control = Heap::new();
    let old_location = Location::root(control.alloc(i32_value(1)));
    let forward = |_: &DirectItemRef, args: Vec<Value>| Ok(args[0].clone());
    let old_hooks = Hooks::new(&forward);
    let mut old = ReprInterpreter::new(&caller, &interns.types, &interns, &old_hooks, &mut control);
    assert_eq!(
        old.run(vec![Value::Ptr(old_location.clone())]).unwrap(),
        Value::Ptr(old_location.clone())
    );
    assert_eq!(control.read(&old_location).unwrap(), i32_value(1));

    let missing = BTreeMap::new();
    let mut interpreter =
        ReprInterpreter::new(&caller, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&missing);
    assert_eq!(
        interpreter.run(vec![pointer.clone()]),
        Err(Trap::Hook("callee body unavailable".to_owned()))
    );

    let mut throwing = callee.clone();
    throwing.blocks[RBlockId(0)].term = RTerm::Throw(None);
    let callees = BTreeMap::from([(name, &throwing)]);
    let mut interpreter =
        ReprInterpreter::new(&caller, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&callees);
    assert_eq!(interpreter.run(vec![pointer.clone()]), Err(Trap::Unwind));
    assert_eq!(
        interpreter.trace.last(),
        Some(&Event::Call {
            callee: DirectItemRef {
                item: item(2),
                link_name: name
            },
            args: vec![pointer],
            result: Err(Trap::Unwind),
        })
    );

    let scalar_caller = make_caller(I32);
    let mut b = FuncBuilder::new(item(2), signature(vec![I32], I32));
    let arg = b.param(I32, ORIGIN);
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arg)));
    let identity = b.finish();
    let callees = BTreeMap::from([(name, &identity)]);
    let mut interpreter =
        ReprInterpreter::new(&scalar_caller, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&callees);
    assert_eq!(interpreter.run(vec![i32_value(17)]).unwrap(), i32_value(17));
    let mut old = ReprInterpreter::new(&scalar_caller, &interns.types, &interns, &hooks, &mut heap);
    assert_eq!(old.run(vec![i32_value(17)]).unwrap(), i32_value(99));

    let recursive = make_caller(I32);
    let callees = BTreeMap::from([(name, &recursive)]);
    let mut hooks = Hooks::new(&hook);
    hooks.step_limit = 10;
    let mut interpreter =
        ReprInterpreter::new(&recursive, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&callees);
    assert_eq!(interpreter.run(vec![i32_value(1)]), Err(Trap::Steps));
    hooks.step_limit = 1_000_000;
    let mut interpreter =
        ReprInterpreter::new(&recursive, &interns.types, &interns, &hooks, &mut heap)
            .with_callees(&callees);
    assert_eq!(
        interpreter.run(vec![i32_value(1)]),
        Err(Trap::Unsupported("direct-call depth limit"))
    );
}

#[test]
fn repr_direct_calls_resume_loop_parameters_and_void_calls() {
    let mut interns = world();
    let name = interns.intern_str("increment");
    let mut b = FuncBuilder::new(item(2), signature(vec![I32], I32));
    let arg = b.param(I32, ORIGIN);
    let one = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let sum = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: arg,
            r: one,
            ty: I32,
        },
        I32,
        ORIGIN,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    let callee = b.finish();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let limit = b.param(I32, ORIGIN);
    let zero = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let header = b.block();
    let counter = b.block_param(header, I32, ORIGIN);
    let body = b.block();
    let exit = b.block();
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(header, vec![zero])),
    );
    let more = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: counter,
            r: limit,
            ty: I32,
        },
        BOOL,
        ORIGIN,
    );
    b.terminate(
        header,
        RTerm::Switch {
            scrut: more,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(body),
        },
    );
    let call = || OpKind::Call {
        callee: RCallee::Direct {
            item: item(2),
            link_name: name,
        },
        args: vec![counter],
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };
    b.effect(body, call(), ORIGIN);
    let next = b.op(body, call(), I32, ORIGIN);
    b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
    b.terminate(exit, RTerm::Return(Some(counter)));
    let caller = b.finish();
    caller.verify(&interns.types).unwrap();
    callee.verify(&interns.types).unwrap();
    let callees = BTreeMap::from([(name, &callee)]);
    let hook = |_: &DirectItemRef, _: Vec<Value>| Err(Trap::Hook("hook must not run".to_owned()));
    let hooks = Hooks::new(&hook);
    for n in [0, 1, 3, 16] {
        let mut heap = Heap::new();
        let mut interpreter =
            ReprInterpreter::new(&caller, &interns.types, &interns, &hooks, &mut heap)
                .with_callees(&callees);
        assert_eq!(interpreter.run(vec![i32_value(n)]).unwrap(), i32_value(n));
        assert_eq!(
            interpreter
                .trace
                .iter()
                .filter(|event| matches!(event, Event::Call { .. }))
                .count(),
            2 * n as usize
        );
    }
}

#[test]
fn repr_allows_move_of_loop_redefined_value_and_block_param_across_backedge() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let limit = b.param(I32, ORIGIN);
    let zero = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let header = b.block();
    let counter = b.block_param(header, I32, ORIGIN);
    let exit = b.block();
    let exit_val = b.block_param(exit, I32, ORIGIN);
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(header, vec![zero])),
    );

    let body_val = b.op(header, OpKind::Copy(counter), I32, ORIGIN);
    let moved_param = b.op(header, OpKind::Move(counter), I32, ORIGIN);
    let moved_val = b.op(header, OpKind::Move(body_val), I32, ORIGIN);
    let more = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: moved_param,
            r: limit,
            ty: I32,
        },
        BOOL,
        ORIGIN,
    );
    b.terminate(
        header,
        RTerm::Switch {
            scrut: more,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(0, BlockTarget::new(exit, vec![moved_val]))],
            default: BlockTarget::new(header, vec![moved_val]),
        },
    );
    b.terminate(exit, RTerm::Return(Some(exit_val)));
    let func = b.finish();
    func.verify(&interns.types).unwrap();
}

#[test]
fn repr_rejects_move_of_loop_invariant_outer_value_across_backedge() {
    let interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32, BOOL], I32));
    let outer = b.param(I32, ORIGIN);
    let cond = b.param(BOOL, ORIGIN);
    let header = b.block();
    let exit = b.block();
    let exit_val = b.block_param(exit, I32, ORIGIN);
    b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(header)));

    let moved = b.op(header, OpKind::Move(outer), I32, ORIGIN);
    b.terminate(
        header,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(0, BlockTarget::new(exit, vec![moved]))],
            default: BlockTarget::bare(header),
        },
    );
    b.terminate(exit, RTerm::Return(Some(exit_val)));
    let func = b.finish();
    let error = func.verify(&interns.types).unwrap_err();
    assert_eq!(error.kind, mires_object::jir::VerifyErrorKind::UseAfterMove);
    assert!(error.message.contains("after being moved"), "{error}");
}

#[test]
fn repr_invoke_verifies_and_executes_normal_and_unwind_paths() {
    let mut interns = world();
    let name = interns.intern_str("may_throw");
    let drop_name = interns.intern_str("drop_i32");
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let arg = b.param(I32, ORIGIN);
    let cell = b.cell(I32, false, ORIGIN);
    b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), ORIGIN);
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore { cell, v: arg },
        ORIGIN,
    );
    let normal = b.block();
    let unwind = b.block();
    let result = b.invoke_op(
        FuncBuilder::ENTRY,
        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: name,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        ORIGIN,
        BlockTarget::bare(normal),
        BlockTarget::bare(unwind),
    );
    b.terminate(normal, RTerm::Return(Some(result)));
    b.effect(
        unwind,
        OpKind::Drop {
            root: Root::Cell(cell),
            path: Vec::new(),
            glue: DropGlue::Direct(DirectItemRef {
                item: item(3),
                link_name: drop_name,
            }),
        },
        ORIGIN,
    );
    b.terminate(unwind, RTerm::Throw(None));
    let func = b.finish();
    func.verify(&interns.types).unwrap();

    // 1. Normal return skips unwind drops and delivers result in `normal`.
    let ok_hook =
        |_: &DirectItemRef, args: Vec<Value>| Ok(i32_value(args[0].as_int().unwrap() as i32 + 10));
    let ok_hooks = Hooks::new(&ok_hook);
    let ok_out = run_func(
        &func,
        &interns.types,
        &interns,
        vec![i32_value(5)],
        &ok_hooks,
    );
    assert_eq!(ok_out.ret, Ok(i32_value(15)));
    assert!(
        !ok_out
            .trace
            .iter()
            .any(|ev| matches!(ev, Event::Drop { .. })),
        "normal path must not run unwind cleanup drop"
    );

    // 2. Unwinding callee (via `with_callees` hitting `Assert`) transfers to `unwind`,
    //    executes the cleanup `Drop`, and `Throw(None)` rethrows the original `Trap::Assert`.
    let mut cb = FuncBuilder::new(item(2), signature(vec![I32], I32));
    let c_arg = cb.param(I32, ORIGIN);
    let c_zero = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        I32,
        ORIGIN,
    );
    let is_pos = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Gt,
            l: c_arg,
            r: c_zero,
            ty: I32,
        },
        BOOL,
        ORIGIN,
    );
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::Assert {
            cond: is_pos,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: c_zero,
                index: c_arg,
            },
            track_caller: CallerLocation::None,
        },
        ORIGIN,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_arg)));
    let callee = cb.finish();

    let callees = BTreeMap::from([(name, &callee)]);
    let mut heap = Heap::new();
    let unused_hook = |_: &DirectItemRef, _: Vec<Value>| Err(Trap::Hook("unused".to_owned()));
    let hooks = Hooks::new(&unused_hook);
    let mut interp = ReprInterpreter::new(&func, &interns.types, &interns, &hooks, &mut heap)
        .with_callees(&callees);
    let err = interp.run(vec![i32_value(-3)]).unwrap_err();
    assert_eq!(err, Trap::Assert(AssertKind::BoundsCheck));
    assert_eq!(
        interp.trace,
        vec![
            Event::Call {
                callee: DirectItemRef {
                    item: item(2),
                    link_name: name,
                },
                args: vec![i32_value(-3)],
                result: Err(Trap::Assert(AssertKind::BoundsCheck)),
            },
            Event::Drop {
                ty: I32,
                value: i32_value(-3),
            },
        ]
    );
}

#[test]
fn u128_overflow_comparisons_and_float_to_int_do_not_clamp_at_i128_max() {
    let mut interns = world();
    const U128: TypeId = TypeId(100);
    const PAIR_U128_BOOL: TypeId = TypeId(101);
    const F64: TypeId = TypeId(102);

    let mut u128_desc = descriptor(
        U128,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        },
        16,
    );
    u128_desc.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W128,
    });
    interns.intern_type(u128_desc);
    interns.intern_type(descriptor(
        PAIR_U128_BOOL,
        TypeKind::Tuple(vec![U128, BOOL]),
        24,
    ));
    interns.intern_type(descriptor(F64, TypeKind::Float(FloatWidth::F64), 8));

    let hi = Value::from_int(u128::MAX - 5, IntWidth::W128, false);
    let ten = Value::from_int(10, IntWidth::W128, false);
    let three = Value::from_int(3, IntWidth::W128, false);
    let i128_max_plus_1 = Value::from_int((i128::MAX as u128) + 1, IntWidth::W128, false);

    // `(i128::MAX as u128) + 1` MUST NOT overflow `u128`!
    let add_ok = eval::binary(
        BinaryOp::AddWithOverflow,
        &Value::from_int(i128::MAX as u128, IntWidth::W128, false),
        &Value::from_int(1, IntWidth::W128, false),
        U128,
        PAIR_U128_BOOL,
        &interns.types,
    )
    .unwrap();
    assert_eq!(
        add_ok,
        Value::Aggregate {
            ty: PAIR_U128_BOOL,
            variant: 0,
            fields: vec![i128_max_plus_1.clone(), Value::Bool(false)],
        }
    );

    // `(u128::MAX - 5) + 10` MUST overflow `u128` and wrap to `4`!
    let add_ovf = eval::binary(
        BinaryOp::AddWithOverflow,
        &hi,
        &ten,
        U128,
        PAIR_U128_BOOL,
        &interns.types,
    )
    .unwrap();
    assert_eq!(
        add_ovf,
        Value::Aggregate {
            ty: PAIR_U128_BOOL,
            variant: 0,
            fields: vec![Value::from_int(4, IntWidth::W128, false), Value::Bool(true)],
        }
    );

    // `(u128::MAX - 5) - 3` MUST NOT overflow `u128`!
    let sub_ok = eval::binary(
        BinaryOp::SubWithOverflow,
        &hi,
        &three,
        U128,
        PAIR_U128_BOOL,
        &interns.types,
    )
    .unwrap();
    assert_eq!(
        sub_ok,
        Value::Aggregate {
            ty: PAIR_U128_BOOL,
            variant: 0,
            fields: vec![
                Value::from_int(u128::MAX - 8, IntWidth::W128, false),
                Value::Bool(false)
            ],
        }
    );

    // `((i128::MAX as u128) + 1) * 1` MUST NOT overflow `u128`!
    let mul_ok = eval::binary(
        BinaryOp::MulWithOverflow,
        &i128_max_plus_1,
        &Value::from_int(1, IntWidth::W128, false),
        U128,
        PAIR_U128_BOOL,
        &interns.types,
    )
    .unwrap();
    assert_eq!(
        mul_ok,
        Value::Aggregate {
            ty: PAIR_U128_BOOL,
            variant: 0,
            fields: vec![i128_max_plus_1, Value::Bool(false)],
        }
    );

    // Unsigned comparison: `u128::MAX - 5 > 10` MUST be `true` (not signed `-6 < 10`)!
    assert_eq!(
        eval::binary(BinaryOp::Gt, &hi, &ten, U128, BOOL, &interns.types).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        eval::binary(BinaryOp::Lt, &hi, &ten, U128, BOOL, &interns.types).unwrap(),
        Value::Bool(false)
    );

    // `FloatToInt` for `f64::INFINITY as u128` clamps to `u128::MAX`, not `i128::MAX`!
    let heap = Heap::new();
    let clamped = eval::cast(
        CastKind::FloatToInt,
        &Value::Float(FloatVal::F64(f64::INFINITY)),
        U128,
        &interns.types,
        &heap,
    )
    .unwrap();
    assert_eq!(clamped, Value::from_int(u128::MAX, IntWidth::W128, false));
}

#[test]
fn intrinsics_convert_and_compare_funcs_work_end_to_end() {
    let mut interns = world();
    let mut u32_desc = descriptor(
        TypeId(110),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    );
    u32_desc.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    const U32: TypeId = TypeId(110);
    interns.intern_type(u32_desc);

    let s_wadd = interns.intern_str("wrapping_add");
    let s_sadd = interns.intern_str("saturating_add");
    let s_ctlz = interns.intern_str("ctlz");
    let s_cttz = interns.intern_str("cttz");
    let s_ctpop = interns.intern_str("ctpop");
    let s_bswap = interns.intern_str("bswap");
    let s_bitrev = interns.intern_str("bitreverse");
    let s_bb = interns.intern_str("black_box");
    let s_likely = interns.intern_str("likely");
    let s_assume = interns.intern_str("assume");
    let s_copy = interns.intern_str("copy_nonoverlapping");

    // Verify all pure bit/arithmetic intrinsics directly via `eval::intrinsic`.
    let mut heap = Heap::new();
    let u32v = |v: u32| Value::from_int(u128::from(v), IntWidth::W32, false);
    assert_eq!(
        eval::intrinsic(
            "wrapping_add",
            &[],
            &[u32v(u32::MAX), u32v(2)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(1)
    );
    assert_eq!(
        eval::intrinsic(
            "saturating_add",
            &[],
            &[u32v(u32::MAX), u32v(5)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(u32::MAX)
    );
    assert_eq!(
        eval::intrinsic(
            "ctlz",
            &[],
            &[u32v(0x0010_0000)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(11)
    );
    assert_eq!(
        eval::intrinsic(
            "cttz",
            &[],
            &[u32v(0x0010_0000)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(20)
    );
    assert_eq!(
        eval::intrinsic(
            "ctpop",
            &[],
            &[u32v(0b101101)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(4)
    );
    assert_eq!(
        eval::intrinsic(
            "bswap",
            &[],
            &[u32v(0x1234_5678)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(0x7856_3412)
    );
    assert_eq!(
        eval::intrinsic(
            "bitreverse",
            &[],
            &[u32v(0x8000_0001)],
            Some(U32),
            &interns.types,
            &mut heap
        )
        .unwrap(),
        u32v(0x8000_0001)
    );
    let _ = (
        s_wadd, s_sadd, s_ctlz, s_cttz, s_ctpop, s_bswap, s_bitrev, s_copy,
    );

    // Build two equivalent funcs: `before` uses `black_box` + `likely` + `assume`,
    // `after` computes the simplified result directly, and validate with `compare_funcs`!
    let mut b1 = FuncBuilder::new(item(10), signature(vec![U32], U32));
    let x1 = b1.param(U32, ORIGIN);
    let t_true = b1.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        BOOL,
        ORIGIN,
    );
    let lk = b1.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_likely,
            types: Vec::new(),
            args: vec![t_true],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        BOOL,
        ORIGIN,
    );
    b1.effect(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_assume,
            types: Vec::new(),
            args: vec![lk],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        ORIGIN,
    );
    let bb = b1.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_bb,
            types: vec![U32],
            args: vec![x1],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        U32,
        ORIGIN,
    );
    b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bb)));
    let f_before = b1.finish();

    let mut b2 = FuncBuilder::new(item(10), signature(vec![U32], U32));
    let x2 = b2.param(U32, ORIGIN);
    b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x2)));
    let f_after = b2.finish();

    let hook = |_: &DirectItemRef, _: Vec<Value>| Err(Trap::Hook("unused".to_owned()));
    let hooks = Hooks::new(&hook);
    let cases: Vec<InputCase> = vec![
        Box::new(|_| vec![Value::from_int(0, IntWidth::W32, false)]),
        Box::new(|_| vec![Value::from_int(42, IntWidth::W32, false)]),
        Box::new(|_| vec![Value::from_int(u32::MAX as u128, IntWidth::W32, false)]),
    ];
    compare_funcs(
        &f_before,
        &f_after,
        &interns.types,
        &interns,
        &hooks,
        &cases,
    )
    .expect("equivalent funcs must pass compare_funcs");

    // Divergent function MUST fail `compare_funcs`!
    let mut b3 = FuncBuilder::new(item(10), signature(vec![U32], U32));
    let _x3 = b3.param(U32, ORIGIN);
    let z = b3.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        ORIGIN,
    );
    b3.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
    let f_bad = b3.finish();
    assert!(compare_funcs(&f_before, &f_bad, &interns.types, &interns, &hooks, &cases).is_err());
}

#[test]
fn typed_widths_floats_canon_and_write_paths_uphold_invariants() {
    // 1. IntWidth covers all 5 Rust integer widths and rejects non-standard bit widths.
    assert_eq!(IntWidth::from_bits(0), None);
    assert_eq!(IntWidth::from_bits(24), None);
    assert_eq!(IntWidth::W8.normalize(0xff, true), -1);
    assert_eq!(IntWidth::W16.truncate(0x1_2345), 0x2345);
    assert_eq!(
        IntWidth::W128.range(false),
        IntRange::Unsigned(0, u128::MAX)
    );
    assert_eq!(
        Value::from_int(0xff, IntWidth::W8, true).int_width(),
        Some(IntWidth::W8)
    );

    // 2. Canon distinguishes f32::NAN vs f64::NAN cleanly and produces CanonicalOutcome.
    let nan32 = Value::from_float(FloatVal::F32(f32::NAN));
    let nan64 = Value::from_float(FloatVal::F64(f64::NAN));
    let out32 = Outcome {
        ret: Ok(nan32),
        trace: Vec::new(),
        pointees: Vec::new(),
    };
    let out64 = Outcome {
        ret: Ok(nan64),
        trace: Vec::new(),
        pointees: Vec::new(),
    };
    let canon32 = Canon::new().canonical_outcome(&out32);
    let canon32_b = Canon::new().canonical_outcome(&out32);
    let canon64 = Canon::new().canonical_outcome(&out64);
    assert_eq!(canon32, canon32_b);
    assert_ne!(canon32, canon64);
    assert_eq!(canon32.ret, Ok(Value::Opaque(OpaqueKind::Nan32)));
    assert_eq!(canon64.ret, Ok(Value::Opaque(OpaqueKind::Nan64)));

    // 3. AssertKind Display preserves exact diagnostics.
    assert_eq!(
        Trap::Assert(AssertKind::Overflow).to_string(),
        "assertion failed: arithmetic overflow"
    );
    assert_eq!(
        Trap::Assert(AssertKind::BoundsCheck).to_string(),
        "assertion failed: bounds check"
    );

    // 4. WritePath handles pre-existing prefix steps (e.g. from Deref of a field pointer)
    //    without step-to-type length mismatch.
    let interns = world();
    let mut heap = Heap::new();
    let outer = heap.alloc(Value::Aggregate {
        ty: POINT,
        variant: 0,
        fields: vec![Value::Undef, i32_value(9)],
    });
    let nested_ptr = heap.alloc(Value::Ptr(Location::root(outer).child(Step::Field(0))));
    let nav = heap
        .navigate(
            PlaceRef::Loc(Location::root(nested_ptr)),
            REF_POINT,
            [PathStep::Deref, PathStep::Field { field: 1 }],
            &interns.types,
            NavMode::WriteOrBorrow,
        )
        .unwrap();
    let NavigatedPlace::Loc(write_path) = nav.place else {
        panic!("expected Loc WritePath");
    };
    assert_eq!(write_path.steps.len(), 2);
    assert_eq!(write_path.steps[0].create, None);
    assert_eq!(write_path.steps[1].create, Some((POINT, None)));
    heap.slot_for_write(&write_path, &interns.types)
        .unwrap()
        .set(i32_value(77));
    assert_eq!(heap.read(&write_path.to_location()).unwrap(), i32_value(77));
}

#[test]
fn uninitialized_zst_array_partial_move_drop_agrees_between_semantic_and_repr() {
    let mut interns = world();
    let zst_ty = TypeId(90);
    let zst_arr3_ty = TypeId(91);
    let zst_arr1_ty = TypeId(92);
    interns
        .types
        .insert(descriptor(zst_ty, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(descriptor(
        zst_arr3_ty,
        TypeKind::Array {
            element: zst_ty,
            length: 3,
        },
        0,
    ));
    interns.types.insert(descriptor(
        zst_arr1_ty,
        TypeKind::Array {
            element: zst_ty,
            length: 1,
        },
        0,
    ));

    // Under `-Oz` MIR inlining, rustc can elide initializing a ZST `[Z; 3]` local while still
    // emitting `Drop` terminators for its remaining elements (`row[0..1]` subslice `[Z; 1]` and
    // `row[2]` constant index `Z`) after a partial move (`let [_, mid, _] = row;`).
    let drop_sub = Terminator::Drop {
        place: place(
            1,
            vec![Projection::Subslice {
                from: 0,
                to: 1,
                from_end: false,
            }],
            zst_arr1_ty,
        ),
        target: BlockId(1),
        unwind: Unwind::Continue,
        glue: DropGlue::Direct(DirectItemRef {
            item: item(900),
            link_name: StrId(0),
        }),
        replace: false,
        async_drop: None,
    };
    let drop_elem = Terminator::Drop {
        place: place(
            1,
            vec![Projection::ConstantIndex {
                offset: 2,
                min_length: 3,
                from_end: false,
            }],
            zst_ty,
        ),
        target: BlockId(2),
        unwind: Unwind::Continue,
        glue: DropGlue::Direct(DirectItemRef {
            item: item(900),
            link_name: StrId(0),
        }),
        replace: false,
        async_drop: None,
    };
    let sem_body = body(
        signature(vec![], UNIT),
        vec![
            local(0, LocalRole::Return, UNIT),
            local(1, LocalRole::Temporary, zst_arr3_ty),
        ],
        vec![
            block(vec![], drop_sub),
            block(vec![], drop_elem),
            block(vec![], Terminator::Return),
        ],
    );

    let mut b = FuncBuilder::new(item(901), signature(vec![], UNIT));
    let entry = FuncBuilder::ENTRY;
    let cell = b.cell(zst_arr3_ty, true, ORIGIN);
    b.effect(entry, OpKind::CellAlloc(cell), ORIGIN);
    b.effect(
        entry,
        OpKind::Drop {
            root: Root::Cell(cell),
            path: vec![Proj::Subslice {
                from: 0,
                to: 1,
                from_end: false,
            }],
            glue: DropGlue::Direct(DirectItemRef {
                item: item(900),
                link_name: StrId(0),
            }),
        },
        ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Drop {
            root: Root::Cell(cell),
            path: vec![Proj::ConstantIndex {
                offset: 2,
                min_length: 3,
                from_end: false,
            }],
            glue: DropGlue::Direct(DirectItemRef {
                item: item(900),
                link_name: StrId(0),
            }),
        },
        ORIGIN,
    );
    b.terminate(entry, RTerm::Return(None));
    let repr_func = b.finish();
    repr_func.verify(&interns.types).expect("repr verifies");

    let sem_out = no_calls(&interns, &sem_body, vec![]);
    let repr_out = no_calls_func(&interns, &repr_func, vec![]);
    assert_eq!(sem_out.ret, Ok(Value::Unit));
    assert_eq!(repr_out.ret, Ok(Value::Unit));
    assert_eq!(
        sem_out.trace,
        vec![
            Event::Drop {
                ty: zst_arr1_ty,
                value: Value::Undef,
            },
            Event::Drop {
                ty: zst_ty,
                value: Value::Undef,
            },
        ]
    );
    assert_eq!(
        Canon::new().canonical_outcome(&sem_out),
        Canon::new().canonical_outcome(&repr_out),
        "JIR-S and JIR-R must agree on partial-move ZST array subslice and index drops"
    );
}

#[test]
fn integer_min_max_intrinsics_cover_signed_and_unsigned_widths() {
    let interns = Interns::new();
    let mut heap = Heap::new();
    let eval_pair = |name: &str, a: Value, b: Value, heap: &mut Heap| {
        eval::intrinsic(name, &[], &[a, b], None, &interns.types, heap).unwrap()
    };

    let i8v = |v: i8| Value::from_int(v as u128, IntWidth::W8, true);
    let u8v = |v: u8| Value::from_int(u128::from(v), IntWidth::W8, false);
    let i32v = |v: i32| Value::from_int(v as u128, IntWidth::W32, true);
    let u32v = |v: u32| Value::from_int(u128::from(v), IntWidth::W32, false);
    let i64v = |v: i64| Value::from_int(v as u128, IntWidth::W64, true);
    let u64v = |v: u64| Value::from_int(u128::from(v), IntWidth::W64, false);
    let i128v = |v: i128| Value::from_int(v as u128, IntWidth::W128, true);
    let u128v = |v: u128| Value::from_int(v, IntWidth::W128, false);

    assert_eq!(
        eval_pair("integer_min", i8v(-128), i8v(127), &mut heap),
        i8v(-128)
    );
    assert_eq!(
        eval_pair("integer_max", i8v(-128), i8v(127), &mut heap),
        i8v(127)
    );
    assert_eq!(
        eval_pair("integer_min", u8v(255), u8v(0), &mut heap),
        u8v(0)
    );
    assert_eq!(
        eval_pair("integer_max", u8v(255), u8v(0), &mut heap),
        u8v(255)
    );
    assert_eq!(
        eval_pair("integer_min", i32v(-5), i32v(3), &mut heap),
        i32v(-5)
    );
    assert_eq!(
        eval_pair("integer_max", i32v(-5), i32v(3), &mut heap),
        i32v(3)
    );
    assert_eq!(
        eval_pair("integer_min", u32v(u32::MAX), u32v(1), &mut heap),
        u32v(1)
    );
    assert_eq!(
        eval_pair("integer_max", u32v(u32::MAX), u32v(1), &mut heap),
        u32v(u32::MAX)
    );
    assert_eq!(
        eval_pair("integer_min", i64v(i64::MIN), i64v(i64::MAX), &mut heap),
        i64v(i64::MIN)
    );
    assert_eq!(
        eval_pair("integer_max", i64v(i64::MIN), i64v(i64::MAX), &mut heap),
        i64v(i64::MAX)
    );
    assert_eq!(
        eval_pair("integer_min", u64v(u64::MAX), u64v(0), &mut heap),
        u64v(0)
    );
    assert_eq!(
        eval_pair("integer_max", u64v(u64::MAX), u64v(0), &mut heap),
        u64v(u64::MAX)
    );
    assert_eq!(
        eval_pair("integer_min", i128v(i128::MIN), i128v(0), &mut heap),
        i128v(i128::MIN)
    );
    assert_eq!(
        eval_pair("integer_max", i128v(i128::MIN), i128v(0), &mut heap),
        i128v(0)
    );
    assert_eq!(
        eval_pair("integer_min", u128v(u128::MAX), u128v(0), &mut heap),
        u128v(0)
    );
    assert_eq!(
        eval_pair("integer_max", u128v(u128::MAX), u128v(0), &mut heap),
        u128v(u128::MAX)
    );
}
