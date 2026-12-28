use std::collections::BTreeMap;

use mires_interp::{IntWidth, Value};

use super::check::{argument_sets, compare, Verdict};
use super::*;
use crate::jir::semantic::{
    AbiSignature, BasicBlock, BinaryOp, BodySemantic, DirectItemRef, DropGlue, FnBody, InlineHint,
    Local, Signature, Statement, StaticBody, Unwind,
};
use crate::jir::types::*;
use crate::lower::fuse;
use crate::lower::structure;
use crate::opts::Opts;

const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const I32: TypeId = TypeId(3);
const USIZE: TypeId = TypeId(5);
const OPTION: TypeId = TypeId(7);
const POINT: TypeId = TypeId(8);
const ARRAY: TypeId = TypeId(9);
const SLICE: TypeId = TypeId(10);
const REF_POINT: TypeId = TypeId(11);
const REF_I32: TypeId = TypeId(12);
const REF_SLICE: TypeId = TypeId(13);
const WRAP: TypeId = TypeId(14);

fn descriptor(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    let mut js = JsFacts::plain(id);
    js.is_indirect = size == 0;
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
        js,
    }
}

fn int(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
    let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
    let mut descriptor = descriptor(
        id,
        TypeKind::Integer { signed, width },
        u64::from(width.bytes()),
    );
    descriptor.js.shape = JsShape::Int(IntFacts { signed, width });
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

/// `()`, `bool`, `i32`, `usize`, `Option<i32>`, `Point { x, y }`, `[i32; 4]`, `[i32]`,
/// `Wrap(i32)` (`repr(transparent)`), `&mut Point`, `&mut i32`, `&mut [i32]`. `with_refs`
/// leaves the reference types out.
fn world(with_refs: bool) -> Interns {
    let mut interns = Interns::new();
    let def = |n: u64| crate::jir::semantic::DefinitionId {
        crate_id: 1,
        local_hash: n,
    };
    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let field_0 = interns.intern_str("_0");
    let x = interns.intern_str("x");
    let y = interns.intern_str("y");
    let point = interns.intern_str("Point");
    interns.intern_type(descriptor(UNIT, TypeKind::Tuple(Vec::new()), 0));
    interns.intern_type(descriptor(BOOL, TypeKind::Bool, 1));
    interns.intern_type(int(I32, true, 32));
    interns.intern_type(int(USIZE, false, 32));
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
                tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W32),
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
    interns.intern_type(array);
    let mut slice = descriptor(SLICE, TypeKind::Slice(I32), 0);
    slice.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    slice.js.is_indirect = true;
    interns.intern_type(slice);
    let wrap = interns.intern_str("Wrap");
    let mut wrap_ty = descriptor(
        WRAP,
        TypeKind::Adt {
            def: def(12),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: I32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    wrap_ty.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: I32,
    });
    wrap_ty.js.peeled = I32;
    interns.intern_type(wrap_ty);
    if with_refs {
        interns.intern_type(reference(REF_POINT, POINT, PointerForm::Thin));
        interns.intern_type(reference(REF_I32, I32, PointerForm::Slot));
        interns.intern_type(reference(REF_SLICE, SLICE, PointerForm::FatSlice));
    }
    interns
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

fn mv(local: u32, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Move(place(local, Vec::new(), ty)),
    }
}

fn copy_place(place: Place) -> Operand {
    Operand {
        ty: place.ty,
        kind: OperandKind::Copy(place),
    }
}

fn i32_const(value: i32) -> Operand {
    Operand {
        ty: I32,
        kind: OperandKind::Constant(Constant::Scalar {
            bits: value as u32 as u128,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    }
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
        item: crate::jir::semantic::ItemId {
            definition: crate::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(blocks),
        semantic: BodySemantic::Ordinary,
        signature: signature_of,
    })
}

fn switch_bool(local: u32, then_: u32, else_: u32) -> Terminator {
    Terminator::Switch {
        discriminant: copy(local, BOOL),
        targets: vec![(0, BlockId(else_))],
        otherwise: BlockId(then_),
    }
}

/// Builds, verifies, plans, structures, and compares on generated arguments. Returns the
/// function and the plan.
fn check_body(interns: &Interns, body: &Body) -> (Func, super::super::plan::Plan) {
    body.verify(&interns.types, interns).expect("body verifies");
    let func = build(body, None, &interns.types, interns).expect("builds");
    func.verify(&interns.types).expect("verifies");
    let plan = fuse::plan(&func, None, &interns.types, interns, &Opts::default());
    let structured = structure::structure(&func, &plan, &interns.types).expect("structures");
    let _ = structured.stats;
    let sets = argument_sets(&body.as_fn().unwrap().signature.arguments, &interns.types)
        .expect("argument samples");
    let mut agreed = 0;
    for set in &sets {
        match compare(
            body,
            &func,
            &interns.types,
            interns,
            &BTreeMap::new(),
            set,
            10_000,
        ) {
            Verdict::Agree => agreed += 1,
            Verdict::Skipped(why) => panic!("not comparable: {why}"),
            Verdict::Mismatch(why) => panic!("mismatch on {set:?}: {why}"),
        }
    }
    assert!(agreed > 0);
    (func.into_inner(), plan)
}

#[test]
fn failed_execution_preserves_effects_in_differentials() {
    let interns = world(true);
    let source = body(
        signature(vec![REF_I32, I32], I32),
        vec![
            local(0, LocalRole::Return, I32),
            local(1, LocalRole::Argument, REF_I32),
            local(2, LocalRole::Argument, I32),
        ],
        vec![block(
            vec![assign(
                place(1, vec![Projection::Deref], I32),
                Rvalue::Use(copy(2, I32)),
            )],
            Terminator::UnwindResume,
        )],
    );
    source.verify(&interns.types, &interns).unwrap();
    let original = build(&source, None, &interns.types, &interns).unwrap();
    original.verify(&interns.types).unwrap();
    let mut faulty = original.as_func().clone();
    let mut removed = 0;
    for block in &mut faulty.blocks {
        block.plain_ops.retain(|op| {
            if matches!(op.kind, OpKind::StoreThrough { .. }) {
                removed += 1;
                false
            } else {
                true
            }
        });
    }
    assert_eq!(removed, 1);
    faulty.verify(&interns.types).unwrap();
    let set = [
        (Value::Undef, Some(Value::from_int(0, IntWidth::W32, true))),
        (Value::from_int(7, IntWidth::W32, true), None),
    ];
    let compare = |func| {
        super::check::compare(
            &source,
            func,
            &interns.types,
            &interns,
            &BTreeMap::new(),
            &set,
            100,
        )
    };
    assert_eq!(compare(&original), Verdict::Agree);
    assert!(matches!(compare(&faulty), Verdict::Mismatch(_)));
    assert!(matches!(
        super::check::compare_funcs(
            &original,
            &faulty,
            &interns.types,
            &interns,
            &BTreeMap::new(),
            &set,
            100,
        ),
        Verdict::Mismatch(_)
    ));
    let undefined = [
        (Value::Undef, None),
        (Value::from_int(7, IntWidth::W32, true), None),
    ];
    assert!(matches!(
        super::check::compare_funcs(
            &original,
            &faulty,
            &interns.types,
            &interns,
            &BTreeMap::new(),
            &undefined,
            100,
        ),
        Verdict::Skipped(_)
    ));
    assert!(matches!(
        super::check::compare_funcs(
            &original,
            &original,
            &interns.types,
            &interns,
            &BTreeMap::new(),
            &[],
            100,
        ),
        Verdict::Mismatch(_)
    ));
}

#[test]
fn failed_execution_keeps_call_order_and_multiplicity() {
    use crate::jir::semantic::CallSemantic;

    let mut interns = world(false);
    let name = interns.intern_str("observed-call");
    let item = crate::jir::semantic::ItemId {
        definition: crate::jir::semantic::DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let origin = crate::jir::origin::OriginId(0);
    let mut b = FuncBuilder::new(item, signature(vec![I32, I32], I32));
    let first = b.param(I32, origin);
    let second = b.param(I32, origin);
    for arg in [first, second] {
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item,
                    link_name: name,
                },
                args: vec![arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            origin,
        );
    }
    b.terminate(FuncBuilder::ENTRY, RTerm::Throw(None));
    let original = b.finish();
    original.verify(&interns.types).unwrap();
    let results = BTreeMap::from([(name, I32)]);
    let set = [
        (Value::from_int(1, IntWidth::W32, true), None),
        (Value::from_int(2, IntWidth::W32, true), None),
    ];
    let compare = |func| {
        super::check::compare_funcs(
            &original,
            func,
            &interns.types,
            &interns,
            &results,
            &set,
            100,
        )
    };
    assert_eq!(compare(&original), Verdict::Agree);
    let mut omitted = original.clone();
    omitted.blocks[RBlockId(0)].plain_ops.remove(0);
    let mut duplicated = original.clone();
    duplicated.blocks[RBlockId(0)]
        .plain_ops
        .insert(0, original.blocks[RBlockId(0)].plain_ops[0].clone());
    let mut reversed = original.clone();
    reversed.blocks[RBlockId(0)].plain_ops.swap(0, 1);
    for faulty in &[omitted, duplicated, reversed] {
        faulty.verify(&interns.types).unwrap();
        assert!(matches!(compare(faulty), Verdict::Mismatch(_)));
    }
}

/// `fn sum_to(n: i32) -> i32 { let mut i = 0; let mut acc = 0; while i < n { acc += i;
/// i += 1 } acc }` — a loop with two carried locals.
fn sum_body() -> Body {
    // _0 ret, _1 n, _2 i, _3 acc, _4 bool
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, I32),
        local(3, LocalRole::Temporary, I32),
        local(4, LocalRole::Temporary, BOOL),
    ];
    let entry = block(
        vec![
            assign(place(2, vec![], I32), Rvalue::Use(i32_const(0))),
            assign(place(3, vec![], I32), Rvalue::Use(i32_const(0))),
        ],
        Terminator::Goto(BlockId(1)),
    );
    let header = block(
        vec![assign(
            place(4, vec![], BOOL),
            Rvalue::Binary {
                op: BinaryOp::Lt,
                left: copy(2, I32),
                right: copy(1, I32),
            },
        )],
        switch_bool(4, 2, 3),
    );
    let latch = block(
        vec![
            assign(
                place(3, vec![], I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy(3, I32),
                    right: copy(2, I32),
                },
            ),
            assign(
                place(2, vec![], I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy(2, I32),
                    right: i32_const(1),
                },
            ),
        ],
        Terminator::Goto(BlockId(1)),
    );
    let exit = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(3, I32)))],
        Terminator::Return,
    );
    body(
        signature(vec![I32], I32),
        locals,
        vec![entry, header, latch, exit],
    )
}

#[test]
fn a_loop_becomes_block_parameters_and_edge_copies() {
    let interns = world(true);
    let (func, plan) = check_body(&interns, &sum_body());
    // The header carries `i` and `acc` as parameters; the entry and the latch pass them.
    assert_eq!(func.blocks[RBlockId(1)].params.len(), 2);
    assert!(plan
        .copies
        .contains_key(&super::super::plan::EdgeKey::goto(RBlockId(0))));
    assert!(plan
        .copies
        .contains_key(&super::super::plan::EdgeKey::goto(RBlockId(2))));
    // The condition is inline into the switch; the increments are inline into the copies.
    let cond = func.blocks[RBlockId(1)]
        .plain_ops
        .last()
        .and_then(|op| op.result)
        .unwrap();
    assert!(plan.inline.contains(&cond));
    assert!(func.cells.is_empty());
}

/// `fn abs(x: i32) -> i32 { if x < 0 { -x } else { x } }`
fn abs_body() -> Body {
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, BOOL),
    ];
    let entry = block(
        vec![assign(
            place(2, vec![], BOOL),
            Rvalue::Binary {
                op: BinaryOp::Lt,
                left: copy(1, I32),
                right: i32_const(0),
            },
        )],
        switch_bool(2, 1, 2),
    );
    let neg = block(
        vec![assign(
            place(0, vec![], I32),
            Rvalue::Unary {
                op: crate::jir::semantic::UnaryOp::Neg,
                value: copy(1, I32),
            },
        )],
        Terminator::Goto(BlockId(3)),
    );
    let pos = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(1, I32)))],
        Terminator::Goto(BlockId(3)),
    );
    let exit = block(vec![], Terminator::Return);
    body(
        signature(vec![I32], I32),
        locals,
        vec![entry, neg, pos, exit],
    )
}

#[test]
fn a_merge_becomes_one_block_parameter() {
    let interns = world(true);
    let (func, _) = check_body(&interns, &abs_body());
    assert_eq!(func.blocks[RBlockId(3)].params.len(), 1);
    assert!(matches!(
        func.blocks[RBlockId(3)].term,
        RTerm::Return(Some(_))
    ));
}

/// `fn f(a: i32) -> i32 { let mut p = Point { x: 1, y: 2 }; p.x = a; p.x + p.y }`
fn field_write_body() -> Body {
    let x = |ty| Projection::Field {
        field: FieldIdx(0),
        ty,
    };
    let y = |ty| Projection::Field {
        field: FieldIdx(1),
        ty,
    };
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, POINT),
    ];
    let entry = block(
        vec![
            assign(
                place(2, vec![], POINT),
                Rvalue::Aggregate {
                    kind: AggregateKind::Adt {
                        definition: crate::jir::semantic::DefinitionId {
                            crate_id: 1,
                            local_hash: 11,
                        },
                        variant: VariantIdx(0),
                        active_field: None,
                    },
                    result: POINT,
                    operands: vec![i32_const(1), i32_const(2)],
                },
            ),
            assign(place(2, vec![x(I32)], I32), Rvalue::Use(copy(1, I32))),
            assign(
                place(0, vec![], I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy_place(place(2, vec![x(I32)], I32)),
                    right: copy_place(place(2, vec![y(I32)], I32)),
                },
            ),
        ],
        Terminator::Return,
    );
    body(signature(vec![I32], I32), locals, vec![entry])
}

#[test]
fn a_field_write_mutates_the_reaching_value() {
    let interns = world(true);
    let (func, _) = check_body(&interns, &field_write_body());
    assert!(func.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .any(|op| matches!(op.kind, OpKind::SetField { .. })));
    assert!(func.cells.is_empty());
}

/// `fn f(a: Wrap) -> i32 { let mut b = a; b.0 = 99; a.0 }`, `Wrap` a transparent `i32`.
fn transparent_write_body() -> Body {
    let inner = Projection::Field {
        field: FieldIdx(0),
        ty: I32,
    };
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, WRAP),
        local(2, LocalRole::Temporary, WRAP),
    ];
    let entry = block(
        vec![
            assign(place(2, vec![], WRAP), Rvalue::Use(copy(1, WRAP))),
            assign(place(2, vec![inner], I32), Rvalue::Use(i32_const(99))),
            assign(
                place(0, vec![], I32),
                Rvalue::Use(copy_place(place(1, vec![inner], I32))),
            ),
        ],
        Terminator::Return,
    );
    body(signature(vec![WRAP], I32), locals, vec![entry])
}

#[test]
fn a_write_into_a_copy_that_shares_its_source_value_writes_a_value_of_its_own() {
    // A copy of a type that does not `needs_clone` is the source value itself, so `b` and
    // `a` reach one value; the write into `b.0` must not land in it, or `a.0` reads 99.
    let interns = world(true);
    let (func, _) = check_body(&interns, &transparent_write_body());
    let a = func.params()[0];
    let written: Vec<ValueId> = func.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::SetField { base, .. } => Some(base),
            _ => None,
        })
        .collect();
    assert_eq!(written.len(), 1);
    assert_ne!(written[0], a);
}

/// `fn f(s: &[i32], i: usize) -> i32 { s[i] }` with the bounds check.
fn slice_body() -> Body {
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, REF_SLICE),
        local(2, LocalRole::Argument, USIZE),
        local(3, LocalRole::Temporary, USIZE),
        local(4, LocalRole::Temporary, BOOL),
    ];
    let entry = block(
        vec![
            assign(
                place(3, vec![], USIZE),
                Rvalue::Unary {
                    op: crate::jir::semantic::UnaryOp::PtrMetadata,
                    value: copy(1, REF_SLICE),
                },
            ),
            assign(
                place(4, vec![], BOOL),
                Rvalue::Binary {
                    op: BinaryOp::Lt,
                    left: copy(2, USIZE),
                    right: copy(3, USIZE),
                },
            ),
        ],
        Terminator::Assert {
            condition: copy(4, BOOL),
            expected: true,
            message: AssertMessage::BoundsCheck {
                length: copy(3, USIZE),
                index: copy(2, USIZE),
            },
            target: BlockId(1),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        },
    );
    let read = block(
        vec![assign(
            place(0, vec![], I32),
            Rvalue::Use(copy_place(place(
                1,
                vec![Projection::Deref, Projection::Index(LocalId(2))],
                I32,
            ))),
        )],
        Terminator::Return,
    );
    body(
        signature(vec![REF_SLICE, USIZE], I32),
        locals,
        vec![entry, read],
    )
}

#[test]
fn an_element_read_is_a_view_and_a_deref() {
    let interns = world(true);
    let (func, plan) = check_body(&interns, &slice_body());
    let view = func.blocks[RBlockId(1)]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::BorrowView { .. }))
        .expect("a view");
    // The table has `&mut i32`, so the view is typed with it and inline.
    assert_eq!(func.ty(view.result.unwrap()), Some(REF_I32));
    assert!(plan.inline.contains(&view.result.unwrap()));
}

#[test]
fn a_view_without_a_reference_type_is_typed_with_the_pointee() {
    // Without `&mut i32` in the table the view carries the element type itself.
    let mut interns = world(false);
    interns.intern_type(reference(REF_SLICE, SLICE, PointerForm::FatSlice));
    let (func, _) = check_body(&interns, &slice_body());
    let view = func.blocks[RBlockId(1)]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::BorrowView { .. }))
        .expect("a view");
    assert_eq!(func.ty(view.result.unwrap()), Some(I32));
    assert_eq!(super::super::plan::view_pointee(&interns.types, I32), I32);
}

/// `fn f(a: i32) -> i32 { let mut x = a; let r = &mut x; *r = 5; x }`
fn boxed_body() -> Body {
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, I32),
        local(3, LocalRole::Temporary, REF_I32),
    ];
    let entry = block(
        vec![
            assign(place(2, vec![], I32), Rvalue::Use(copy(1, I32))),
            assign(
                place(3, vec![], REF_I32),
                Rvalue::Reference {
                    kind: BorrowKind::Mutable,
                    place: place(2, vec![], I32),
                },
            ),
            assign(
                place(3, vec![Projection::Deref], I32),
                Rvalue::Use(i32_const(5)),
            ),
            assign(place(0, vec![], I32), Rvalue::Use(copy(2, I32))),
        ],
        Terminator::Return,
    );
    body(signature(vec![I32], I32), locals, vec![entry])
}

#[test]
fn an_address_taken_primitive_is_a_boxed_cell() {
    let interns = world(true);
    let (func, plan) = check_body(&interns, &boxed_body());
    assert_eq!(func.cells.len(), 1);
    assert!(func.cells[CellId(0)].boxed);
    // Without origins the cell cannot be told apart from the parameter's own, and the
    // parameter is read nowhere else: the cell shares its name (`a = [a]`).
    assert_eq!(plan.param_cells.get(&CellId(0)), Some(&func.params()[0]));
    assert_eq!(plan.cell_names[&CellId(0)], plan.names[&func.params()[0]]);
    // The write through the reference is a `StoreThrough` on the borrowed cell.
    assert!(func.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .any(|op| matches!(op.kind, OpKind::StoreThrough { .. })));
}

/// A drop guarded by a drop flag: `let p; if c { p = Point{..}; flag = true }; if flag {
/// drop(p) }` — `p` has no definition on one path into the drop.
fn drop_flag_body() -> Body {
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, BOOL),
        local(2, LocalRole::Temporary, POINT),
        local(3, LocalRole::Temporary, BOOL),
    ];
    let entry = block(
        vec![assign(
            place(3, vec![], BOOL),
            Rvalue::Use(Operand {
                ty: BOOL,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
            }),
        )],
        switch_bool(1, 1, 2),
    );
    let init = block(
        vec![
            assign(
                place(2, vec![], POINT),
                Rvalue::Aggregate {
                    kind: AggregateKind::Adt {
                        definition: crate::jir::semantic::DefinitionId {
                            crate_id: 1,
                            local_hash: 11,
                        },
                        variant: VariantIdx(0),
                        active_field: None,
                    },
                    result: POINT,
                    operands: vec![i32_const(1), i32_const(2)],
                },
            ),
            assign(
                place(3, vec![], BOOL),
                Rvalue::Use(Operand {
                    ty: BOOL,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                }),
            ),
        ],
        Terminator::Goto(BlockId(2)),
    );
    let merge = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(i32_const(7)))],
        switch_bool(3, 3, 4),
    );
    let drop = block(
        vec![],
        Terminator::Drop {
            place: place(2, vec![], POINT),
            target: BlockId(4),
            unwind: Unwind::Continue,
            replace: false,
            async_drop: None,
            glue: DropGlue::Direct(DirectItemRef {
                item: crate::jir::semantic::ItemId {
                    definition: crate::jir::semantic::DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 99,
                },
                link_name: StrId(0),
            }),
        },
    );
    let exit = block(vec![], Terminator::Return);
    body(
        signature(vec![BOOL], I32),
        locals,
        vec![entry, init, merge, drop, exit],
    )
}

#[test]
fn a_local_read_without_a_definition_is_demoted_to_a_cell() {
    let interns = world(true);
    let (func, _) = check_body(&interns, &drop_flag_body());
    assert_eq!(func.cells.len(), 1);
    assert!(!func.cells[CellId(0)].boxed);
    assert!(func.blocks[RBlockId(3)].plain_ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Drop {
            root: Root::Cell(_),
            ..
        }
    )));
}

/// `fn f(o: Option<i32>) -> i32 { match o { Some(v) => v, None => 0 } }`: a tag switch.
fn option_body() -> Body {
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, OPTION),
        local(2, LocalRole::Temporary, I32),
    ];
    let entry = block(
        vec![assign(
            place(2, vec![], I32),
            Rvalue::Discriminant(place(1, vec![], OPTION)),
        )],
        Terminator::Switch {
            discriminant: mv(2, I32),
            targets: vec![(1, BlockId(1))],
            otherwise: BlockId(2),
        },
    );
    let some = block(
        vec![assign(
            place(0, vec![], I32),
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
        )],
        Terminator::Return,
    );
    let none = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(i32_const(0)))],
        Terminator::Return,
    );
    body(
        signature(vec![OPTION], I32),
        locals,
        vec![entry, some, none],
    )
}

#[test]
fn a_discriminant_only_switched_on_reads_the_tag() {
    let interns = world(true);
    let (func, plan) = check_body(&interns, &option_body());
    let discr = func.blocks[RBlockId(0)].plain_ops[0].result.unwrap();
    assert!(plan.tag_values.contains(&discr));
    assert!(matches!(
        plan.scrutinees[&RBlockId(0)],
        super::super::plan::RScrut::Value {
            tag_enum: Some(OPTION),
            ..
        }
    ));
    assert!(plan.inline.contains(&discr));
}

#[test]
fn a_static_body_declines() {
    let interns = world(true);
    let abs = abs_body();
    let static_body = Body::Static(StaticBody {
        item: abs.item(),
        ty: UNIT,
        init: ConstTree::Unit,
        mutable: false,
    });
    assert!(build(&static_body, None, &interns.types, &interns).is_err());
}

/// `fn take(p: &mut Point) -> i32 { let v = (*p).x; (*p).x = 0; v }`: the read must not
/// move past the store that follows it (`Option::take`'s shape).
#[test]
fn a_read_is_not_inlined_past_a_later_store() {
    let interns = world(true);
    let x = |ty| Projection::Field {
        field: FieldIdx(0),
        ty,
    };
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, REF_POINT),
        local(2, LocalRole::Temporary, I32),
    ];
    let entry = block(
        vec![
            assign(
                place(2, vec![], I32),
                Rvalue::Use(copy_place(place(1, vec![Projection::Deref, x(I32)], I32))),
            ),
            assign(
                place(1, vec![Projection::Deref, x(I32)], I32),
                Rvalue::Use(i32_const(0)),
            ),
            assign(place(0, vec![], I32), Rvalue::Use(copy(2, I32))),
        ],
        Terminator::Return,
    );
    let body = body(signature(vec![REF_POINT], I32), locals, vec![entry]);
    let (func, plan) = check_body(&interns, &body);
    let RTerm::Return(Some(returned)) = func.blocks[RBlockId(0)].term else {
        panic!("returns a value");
    };
    assert!(!plan.inline.contains(&returned));
    assert!(plan.declared_order.contains(&returned));
}

/// `fn g(p: &mut Point) -> i32 { let v = (*p).x; h(); v }`: a read before a call cannot cross
/// the call's effects, so `v` is declared, not inlined into the return.
#[test]
fn a_read_is_not_inlined_past_a_call() {
    let interns = world(true);
    let x = |ty| Projection::Field {
        field: FieldIdx(0),
        ty,
    };
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, REF_POINT),
        local(2, LocalRole::Temporary, I32),
        local(3, LocalRole::Temporary, UNIT),
    ];
    let entry = block(
        vec![assign(
            place(2, vec![], I32),
            Rvalue::Use(copy_place(place(1, vec![Projection::Deref, x(I32)], I32))),
        )],
        Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: crate::jir::semantic::ItemId {
                    definition: crate::jir::semantic::DefinitionId {
                        crate_id: 1,
                        local_hash: 51,
                    },
                    instantiation: 51,
                },
                link_name: StrId(0),
            }),
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
            arguments: vec![],
            destination: place(3, vec![], UNIT),
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    );
    let rest = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(2, I32)))],
        Terminator::Return,
    );
    let body = body(signature(vec![REF_POINT], I32), locals, vec![entry, rest]);
    let func = build(&body, None, &interns.types, &interns).expect("builds");
    func.verify(&interns.types).expect("verifies");
    let plan = fuse::plan(&func, None, &interns.types, &interns, &Opts::default());
    let RTerm::Return(Some(returned)) = func.blocks[RBlockId(1)].term else {
        panic!("returns a value");
    };
    assert!(!plan.inline.contains(&returned));
    assert!(plan.declared_order.contains(&returned));
    let mut results = BTreeMap::new();
    results.insert(StrId(0), UNIT);
    for set in &argument_sets(&[REF_POINT], &interns.types).unwrap() {
        assert_eq!(
            compare(&body, &func, &interns.types, &interns, &results, set, 1000),
            Verdict::Agree
        );
    }
}

/// A `SwitchInt` on `ub_checks` (a `RuntimeCheck(false)` operand): folded, the check's arm
/// is unreachable and its block stays empty; unfolded, it is an ordinary switch.
#[test]
fn a_runtime_check_switch_folds_when_asked() {
    let interns = world(true);
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
    ];
    let entry = block(
        vec![],
        Terminator::Switch {
            discriminant: Operand {
                ty: BOOL,
                kind: OperandKind::RuntimeCheck(false),
            },
            targets: vec![(0, BlockId(2))],
            otherwise: BlockId(1),
        },
    );
    let checked = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(i32_const(-1)))],
        Terminator::Return,
    );
    let fast = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(1, I32)))],
        Terminator::Return,
    );
    let body = body(
        signature(vec![I32], I32),
        locals,
        vec![entry, checked, fast],
    );
    let folded = build_with(&body, None, &interns.types, &interns, true).expect("builds");
    folded.verify(&interns.types).expect("verifies");
    assert!(matches!(
        folded.blocks[RBlockId(0)].term,
        RTerm::Goto(ref t) if t.block == RBlockId(2)
    ));
    assert!(folded.blocks[RBlockId(1)].plain_ops.is_empty());
    assert!(matches!(
        folded.blocks[RBlockId(1)].term,
        RTerm::Unreachable
    ));
    let (unfolded, _) = check_body(&interns, &body);
    assert!(matches!(
        unfolded.blocks[RBlockId(0)].term,
        RTerm::Switch { .. }
    ));
    for set in &argument_sets(&[I32], &interns.types).unwrap() {
        assert_eq!(
            compare(
                &body,
                &folded,
                &interns.types,
                &interns,
                &BTreeMap::new(),
                set,
                1000
            ),
            Verdict::Agree
        );
    }
}

/// Rustc's `UnreachablePropagation` turns `if ub_checks() { precondition_check(); } unreachable()`
/// (used by `hint::unreachable_unchecked` and `NonZero::new_unchecked`) into
/// `assume(RuntimeCheck(b)); precondition_check() -> bb_unreach`. When `fold_runtime_checks` is
/// true and `b == false` (release builds), the block collapses to an empty `RTerm::Unreachable`
/// so dead `precondition_check` calls never reach SSA/JS; when `b == true` (dev builds) or when
/// folding is off, the check call is preserved.
#[test]
fn assume_runtime_check_false_folds_block_to_unreachable_and_preserves_true() {
    let interns = world(true);
    let callee = DirectItemRef {
        item: crate::jir::semantic::ItemId {
            definition: crate::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 99,
        },
        link_name: StrId(0),
    };
    let make_body = |ub_enabled: bool| {
        let locals = vec![
            local(0, LocalRole::Return, I32),
            local(1, LocalRole::Argument, I32),
            local(2, LocalRole::Temporary, UNIT),
        ];
        let entry = block(
            vec![],
            Terminator::Switch {
                discriminant: copy(1, I32),
                targets: vec![(0, BlockId(1))],
                otherwise: BlockId(2),
            },
        );
        let dead_ub = block(
            vec![
                assign(place(0, vec![], I32), Rvalue::Use(i32_const(-1))),
                Statement {
                    kind: StatementKind::Assume(Operand {
                        ty: BOOL,
                        kind: OperandKind::RuntimeCheck(ub_enabled),
                    }),
                },
            ],
            Terminator::Call(Call {
                callee: Callee::Direct(callee),
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
                arguments: vec![],
                destination: place(2, vec![], UNIT),
                target: Some(BlockId(3)),
                unwind: Unwind::Unreachable,
                track_caller: CallerLocation::None,
            }),
        );
        let fast = block(
            vec![assign(place(0, vec![], I32), Rvalue::Use(copy(1, I32)))],
            Terminator::Return,
        );
        let unreach = block(vec![], Terminator::Unreachable);
        body(
            signature(vec![I32], I32),
            locals,
            vec![entry, dead_ub, fast, unreach],
        )
    };

    let has_call = |func: &Func| {
        func.blocks
            .iter()
            .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Call { .. })))
    };

    // Release (`ub_checks = false`, `fold = true`): `bb1` collapses to empty `Unreachable`.
    let release_body = make_body(false);
    let folded = build_with(&release_body, None, &interns.types, &interns, true).expect("builds");
    folded.verify(&interns.types).expect("verifies");
    assert!(folded.blocks[RBlockId(1)].plain_ops.is_empty());
    assert!(matches!(
        folded.blocks[RBlockId(1)].term,
        RTerm::Unreachable
    ));
    assert!(
        !has_call(&folded),
        "folded release SSA must not retain dead precondition_check calls"
    );
    assert_eq!(
        compare(
            &release_body,
            &folded,
            &interns.types,
            &interns,
            &BTreeMap::new(),
            &[(Value::from_int(7, IntWidth::W32, true), None)],
            1000,
        ),
        Verdict::Agree
    );

    // Unfolded (`fold = false`): preserves the call.
    let unfolded =
        build_with(&release_body, None, &interns.types, &interns, false).expect("builds");
    unfolded.verify(&interns.types).expect("verifies");
    assert!(has_call(&unfolded));

    // Dev (`ub_checks = true`, `fold = true`): preserves the UB precondition check call.
    let dev_body = make_body(true);
    let dev = build_with(&dev_body, None, &interns.types, &interns, true).expect("builds");
    dev.verify(&interns.types).expect("verifies");
    assert!(
        has_call(&dev),
        "dev builds with RuntimeCheck(true) must preserve precondition_check calls"
    );
}

/// Intra-block `RuntimeCheck` local copies, `!RuntimeCheck(true)` negations, cleanup edges on
/// `Assume(false)` blocks, and entry-block `Assume(false)` (e.g. non-inlined
/// `hint::unreachable_unchecked`) all fold cleanly and pass SSA verification.
#[test]
fn runtime_check_local_copy_negation_and_entry_assume_false_fold_cleanly() {
    let interns = world(true);
    let callee = DirectItemRef {
        item: crate::jir::semantic::ItemId {
            definition: crate::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            instantiation: 100,
        },
        link_name: StrId(0),
    };

    // Case 1: `_2 = RuntimeCheck(true); _3 = !_2; assume(move _3); call f() [unwind: bb_clean]`
    // in the entry block (standalone `unreachable_unchecked` shape with a cleanup edge).
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, BOOL),
        local(3, LocalRole::Temporary, BOOL),
        local(4, LocalRole::Temporary, UNIT),
    ];
    let entry_assume = block(
        vec![
            assign(
                place(2, vec![], BOOL),
                Rvalue::Use(Operand {
                    ty: BOOL,
                    kind: OperandKind::RuntimeCheck(true),
                }),
            ),
            assign(
                place(3, vec![], BOOL),
                Rvalue::Unary {
                    op: crate::jir::semantic::UnaryOp::Not,
                    value: mv(2, BOOL),
                },
            ),
            Statement {
                kind: StatementKind::Assume(mv(3, BOOL)),
            },
        ],
        Terminator::Call(Call {
            callee: Callee::Direct(callee),
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
            arguments: vec![],
            destination: place(4, vec![], UNIT),
            target: Some(BlockId(1)),
            unwind: Unwind::Cleanup(BlockId(2)),
            track_caller: CallerLocation::None,
        }),
    );
    let ret_bb = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(1, I32)))],
        Terminator::Return,
    );
    let cleanup_bb = block(vec![], Terminator::UnwindResume);
    let entry_body = body(
        signature(vec![I32], I32),
        locals,
        vec![entry_assume, ret_bb, cleanup_bb],
    );
    let folded_entry =
        build_with(&entry_body, None, &interns.types, &interns, true).expect("builds");
    folded_entry.verify(&interns.types).expect("verifies");
    assert!(folded_entry.blocks[RBlockId(0)].plain_ops.is_empty());
    assert!(matches!(
        folded_entry.blocks[RBlockId(0)].term,
        RTerm::Unreachable
    ));
    assert!(
        folded_entry.blocks.iter().all(|b| b
            .all_ops()
            .all(|op| !matches!(op.kind, OpKind::Call { .. }))),
        "entry Assume(false) must drop call and cleanup edge"
    );

    // Case 2: `_2 = RuntimeCheck(false); switchInt(move _2) -> [0: bb2, otherwise: bb1]`.
    let sw_locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, BOOL),
    ];
    let sw_entry = block(
        vec![assign(
            place(2, vec![], BOOL),
            Rvalue::Use(Operand {
                ty: BOOL,
                kind: OperandKind::RuntimeCheck(false),
            }),
        )],
        Terminator::Switch {
            discriminant: mv(2, BOOL),
            targets: vec![(0, BlockId(2))],
            otherwise: BlockId(1),
        },
    );
    let sw_checked = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(i32_const(-1)))],
        Terminator::Return,
    );
    let sw_fast = block(
        vec![assign(place(0, vec![], I32), Rvalue::Use(copy(1, I32)))],
        Terminator::Return,
    );
    let sw_body = body(
        signature(vec![I32], I32),
        sw_locals,
        vec![sw_entry, sw_checked, sw_fast],
    );
    let folded_sw = build_with(&sw_body, None, &interns.types, &interns, true).expect("builds");
    folded_sw.verify(&interns.types).expect("verifies");
    assert!(matches!(
        folded_sw.blocks[RBlockId(0)].term,
        RTerm::Goto(ref t) if t.block == RBlockId(2)
    ));
    assert!(folded_sw.blocks[RBlockId(1)].plain_ops.is_empty());
    assert!(matches!(
        folded_sw.blocks[RBlockId(1)].term,
        RTerm::Unreachable
    ));
}

#[test]
fn a_direct_call_result_flows_to_its_destination() {
    // `fn f(a: i32) -> i32 { g(a) + 1 }` with `g` stubbed to return zero.
    let interns = world(true);
    let locals = vec![
        local(0, LocalRole::Return, I32),
        local(1, LocalRole::Argument, I32),
        local(2, LocalRole::Temporary, I32),
    ];
    let callee = DirectItemRef {
        item: crate::jir::semantic::ItemId {
            definition: crate::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: 50,
            },
            instantiation: 50,
        },
        link_name: StrId(0),
    };
    let entry = block(
        vec![],
        Terminator::Call(Call {
            callee: Callee::Direct(callee),
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
            arguments: vec![copy(1, I32)],
            destination: place(2, vec![], I32),
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    );
    let rest = block(
        vec![assign(
            place(0, vec![], I32),
            Rvalue::Binary {
                op: BinaryOp::Add,
                left: mv(2, I32),
                right: i32_const(1),
            },
        )],
        Terminator::Return,
    );
    let body = body(signature(vec![I32], I32), locals, vec![entry, rest]);
    let func = build(&body, None, &interns.types, &interns).expect("builds");
    func.verify(&interns.types).expect("verifies");
    // The call's result is defined at the end of the entry and used in the next block, a
    // straight-line chain, so it is inlined into the next statement.
    let plan = fuse::plan(&func, None, &interns.types, &interns, &Opts::default());
    let call = func.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .find(|op| matches!(op.kind, OpKind::Call { .. }))
        .and_then(|op| op.result)
        .expect("a call result");
    assert!(plan.inline.contains(&call));
    let mut results = BTreeMap::new();
    results.insert(StrId(0), I32);
    let sets = argument_sets(&[I32], &interns.types).unwrap();
    for set in &sets {
        assert_eq!(
            compare(&body, &func, &interns.types, &interns, &results, set, 1000),
            Verdict::Agree
        );
    }
    let _ = Value::Unit;
}

#[test]
fn address_taken_transparent_direct_local_promotes_to_boxed_cell() {
    let interns = world(true);
    let source = body(
        signature(vec![I32], I32),
        vec![
            local(0, LocalRole::Return, I32),
            local(1, LocalRole::Argument, I32),
            local(2, LocalRole::Temporary, WRAP),
            local(3, LocalRole::Temporary, REF_I32),
        ],
        vec![block(
            vec![
                assign(
                    place(2, Vec::new(), WRAP),
                    Rvalue::Aggregate {
                        kind: AggregateKind::Adt {
                            definition: crate::jir::semantic::DefinitionId {
                                crate_id: 1,
                                local_hash: 12,
                            },
                            variant: VariantIdx(0),
                            active_field: None,
                        },
                        result: WRAP,
                        operands: vec![copy(1, I32)],
                    },
                ),
                assign(
                    place(3, Vec::new(), REF_I32),
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable,
                        place: place(
                            2,
                            vec![Projection::Field {
                                field: FieldIdx(0),
                                ty: I32,
                            }],
                            I32,
                        ),
                    },
                ),
                assign(
                    place(3, vec![Projection::Deref], I32),
                    Rvalue::Use(i32_const(99)),
                ),
                assign(
                    place(0, Vec::new(), I32),
                    Rvalue::Use(copy_place(place(
                        2,
                        vec![Projection::Field {
                            field: FieldIdx(0),
                            ty: I32,
                        }],
                        I32,
                    ))),
                ),
            ],
            Terminator::Return,
        )],
    );
    source
        .verify(&interns.types, &interns)
        .expect("body verifies");
    let func = build(&source, None, &interns.types, &interns).expect("builds");
    func.verify(&interns.types).expect("verifies");
    let plan = fuse::plan(&func, None, &interns.types, &interns, &Opts::default());
    structure::structure(&func, &plan, &interns.types).expect("structures");
    assert!(
        func.cells.iter().any(|cell| cell.ty == WRAP && cell.boxed),
        "transparent wrapper over direct i32 with address-taken field must be a boxed cell"
    );
}

pub(crate) mod check {
    //! The dual-interpreter harness: evaluates a JIR-S body and the JIR-R function built from
    //! it on generated arguments and compares outcomes.

    use std::collections::BTreeMap;

    use mires_interp::{
        Canon, CanonicalOutcome, FloatVal, Heap, Hooks, Location, OpaqueKind, Outcome,
        ReprInterpreter, SemanticInterpreter, Trap, Value,
    };

    use crate::jir::interns::Interns;
    use crate::jir::repr::Func;
    use crate::jir::semantic::{Body, DirectItemRef, LocalRole, TypeId};
    use crate::jir::types::{TypeKind, TypeTable};

    /// One argument vector: each argument as the value to pass, or the pointee to allocate for a
    /// pointer argument.
    pub type ArgumentSet = Vec<(Value, Option<Value>)>;

    /// What the comparison of one argument vector found.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Verdict {
        /// Both sides agree on the result or trap, ordered trace and final pointees.
        Agree,
        /// One side hit something outside the interpreters' subset: not comparable.
        Skipped(String),
        /// The two sides disagree.
        Mismatch(String),
    }

    /// The zero of `ty`, for stubbing call results.
    pub fn zero_value(ty: TypeId, table: &TypeTable) -> Result<Value, Trap> {
        let descriptor = table.get(ty).ok_or(Trap::Hook("unknown type".to_owned()))?;
        Ok(match &descriptor.kind {
            TypeKind::Pattern(inner) => zero_value(*inner, table)?,
            TypeKind::Bool => Value::Bool(false),
            TypeKind::Char => Value::Char('\0'),
            TypeKind::Integer { signed, width } => Value::from_int(0, *width, *signed),
            TypeKind::Float(width) => {
                let float = FloatVal::from_bits(0.0, width.bits()).ok_or_else(|| {
                    Trap::Hook(format!("unsupported float width {}", width.bits()))
                })?;
                Value::from_float(float)
            }
            TypeKind::Str => Value::Str(String::new()),
            TypeKind::Tuple(elements) => {
                if elements.is_empty() {
                    Value::Unit
                } else {
                    Value::Aggregate {
                        ty,
                        variant: 0,
                        fields: elements
                            .iter()
                            .map(|element| zero_value(*element, table))
                            .collect::<Result<_, _>>()?,
                    }
                }
            }
            TypeKind::Array { element, length } => Value::Aggregate {
                ty,
                variant: 0,
                fields: vec![zero_value(*element, table)?; *length as usize],
            },
            TypeKind::Adt { kind, .. } => {
                let adt_fields = match kind {
                    mires_object::jir::types::AdtKind::Struct { fields, .. }
                    | mires_object::jir::types::AdtKind::Union { fields, .. } => fields.as_slice(),
                    mires_object::jir::types::AdtKind::Enum { variants, .. } => variants
                        .first()
                        .ok_or(Trap::Hook("uninhabited".to_owned()))?
                        .fields
                        .as_slice(),
                    mires_object::jir::types::AdtKind::Opaque => {
                        return Err(Trap::Hook("uninhabited".to_owned()));
                    }
                };
                Value::Aggregate {
                    ty,
                    variant: 0,
                    fields: adt_fields
                        .iter()
                        .map(|field| zero_value(field.ty, table))
                        .collect::<Result<_, _>>()?,
                }
            }
            TypeKind::Closure { upvars, .. } => Value::Aggregate {
                ty,
                variant: 0,
                fields: upvars
                    .iter()
                    .map(|upvar| zero_value(*upvar, table))
                    .collect::<Result<_, _>>()?,
            },
            TypeKind::FnDef { .. } => Value::Opaque(OpaqueKind::FnItem),
            _ => return Err(Trap::Hook(format!("no zero for {:?}", descriptor.kind))),
        })
    }

    /// Fails when a run loaded nothing and the environment asked for a non-empty corpus.
    ///
    /// The corpus is whatever `build/` holds, so a checkout that has not run the suites finds
    /// nothing and every property test passes without checking a thing. Setting
    /// `MIRES_SSA_FIXTURES_REQUIRED=1` — which `scripts/check.sh` does whenever the fixtures are
    /// there — turns that vacuous pass into a failure.
    pub fn require_fixtures(loaded: usize, what: &str) {
        assert!(
            loaded > 0
                || !crate::env::read_test_var("MIRES_SSA_FIXTURES_REQUIRED")
                    .is_some_and(|v| v == "1"),
            "{what}: MIRES_SSA_FIXTURES_REQUIRED=1 but the corpus loaded no bodies",
        );
    }

    /// The result a stubbed call returns: derived from the callee and its arguments.
    ///
    /// The zero of the result type would hide every transformation error that is only observable
    /// when a callee returns something other than the zero — a different enum variant, a nonzero
    /// field, a pointer-free payload the caller then reads back. The value here is a hash of the
    /// callee's link name and the scalar content of its arguments, spread over the result type's
    /// scalar fields and used to pick the variant of an enum, so it is stable for one call site
    /// and different between two. Heap identity is deliberately left out of the hash: it is
    /// run-local, and the two sides of a comparison allocate independently. A result the harness
    /// cannot represent still traps, as the zero did.
    pub fn stub_result(
        callee: &DirectItemRef,
        args: &[Value],
        ty: TypeId,
        table: &TypeTable,
    ) -> Result<Value, Trap> {
        let mut seed = 0xcbf2_9ce4_8422_2325_u64;
        mix(&mut seed, u64::from(callee.link_name.0));
        for arg in args {
            fold(arg, &mut seed);
        }
        stub_value(ty, seed, table)
    }

    /// One FNV-1a round.
    fn mix(seed: &mut u64, value: u64) {
        *seed = (*seed ^ value).wrapping_mul(0x0100_0000_01b3);
    }

    /// Folds the scalar content of `value` into `seed`, skipping heap identity.
    fn fold(value: &Value, seed: &mut u64) {
        match value {
            Value::Undef => mix(seed, 1),
            Value::Unit => mix(seed, 2),
            Value::Bool(bit) => mix(seed, 3 + u64::from(*bit)),
            Value::Int { value, width, .. } => {
                mix(seed, *value as u64);
                mix(seed, u64::from(width.bits()));
            }
            // Every `NaN` folds the same way, as it normalizes the same way.
            Value::Float(float) => mix(
                seed,
                if float.is_nan() {
                    5
                } else {
                    float.as_f64().to_bits()
                },
            ),
            Value::Char(c) => mix(seed, u64::from(u32::from(*c))),
            Value::Str(text) => {
                for byte in text.as_bytes() {
                    mix(seed, u64::from(*byte));
                }
            }
            Value::Aggregate {
                variant, fields, ..
            } => {
                mix(seed, u64::from(*variant));
                for field in fields {
                    fold(field, seed);
                }
            }
            Value::Ptr(_) => mix(seed, 6),
            Value::Slice { off, len, .. } => {
                mix(seed, *off);
                mix(seed, *len);
            }
            Value::Dyn { vtable, .. } => mix(seed, u64::from(vtable.0)),
            Value::Fn(name) => mix(seed, u64::from(name.0)),
            Value::Opaque(_) => mix(seed, 7),
        }
    }

    /// A value of `ty` derived from `seed`. Integers stay small and nonzero so a stubbed result
    /// used as a length or an index does not blow the step budget.
    fn stub_value(ty: TypeId, seed: u64, table: &TypeTable) -> Result<Value, Trap> {
        let descriptor = table.get(ty).ok_or(Trap::Hook("unknown type".to_owned()))?;
        Ok(match &descriptor.kind {
            TypeKind::Pattern(inner) => stub_value(*inner, seed, table)?,
            TypeKind::Bool => Value::Bool(seed & 1 == 1),
            TypeKind::Char => Value::Char(char::from(b'a' + (seed % 26) as u8)),
            TypeKind::Integer { signed, width } => {
                Value::from_int(u128::from(seed % 251 + 1), *width, *signed)
            }
            TypeKind::Float(width) => {
                let float = FloatVal::from_bits((seed % 251) as f64 + 0.5, width.bits())
                    .ok_or_else(|| {
                        Trap::Hook(format!("unsupported float width {}", width.bits()))
                    })?;
                Value::from_float(float)
            }
            TypeKind::Str => Value::Str(format!("s{}", seed % 251)),
            TypeKind::Tuple(elements) if elements.is_empty() => Value::Unit,
            TypeKind::Tuple(elements) => {
                stub_aggregate(ty, 0, elements.iter().copied(), seed, table)?
            }
            TypeKind::Array { element, length } => {
                stub_aggregate(ty, 0, (0..*length as usize).map(|_| *element), seed, table)?
            }
            TypeKind::Closure { upvars, .. } => {
                stub_aggregate(ty, 0, upvars.iter().copied(), seed, table)?
            }
            TypeKind::Adt { kind, .. } => match kind {
                mires_object::jir::types::AdtKind::Struct { fields, .. }
                | mires_object::jir::types::AdtKind::Union { fields, .. } => {
                    stub_aggregate(ty, 0, fields.iter().map(|f| f.ty), seed, table)?
                }
                mires_object::jir::types::AdtKind::Enum { variants, .. } => {
                    if variants.is_empty() {
                        return Err(Trap::Hook("uninhabited".to_owned()));
                    }
                    let start = (seed % variants.len() as u64) as usize;
                    (0..variants.len())
                        .map(|offset| (start + offset) % variants.len())
                        .find_map(|index| {
                            stub_aggregate(
                                ty,
                                index as u32,
                                variants[mires_object::jir::types::VariantIdx(index as u32)]
                                    .fields
                                    .iter()
                                    .map(|field| field.ty),
                                seed,
                                table,
                            )
                            .ok()
                        })
                        .ok_or(Trap::Hook("no representable variant".to_owned()))?
                }
                mires_object::jir::types::AdtKind::Opaque => {
                    return Err(Trap::Hook("uninhabited".to_owned()));
                }
            },
            TypeKind::FnDef { .. } => Value::Opaque(OpaqueKind::FnItem),
            _ => return Err(Trap::Hook(format!("no stub for {:?}", descriptor.kind))),
        })
    }

    fn stub_aggregate(
        ty: TypeId,
        variant: u32,
        fields: impl Iterator<Item = TypeId>,
        seed: u64,
        table: &TypeTable,
    ) -> Result<Value, Trap> {
        Ok(Value::Aggregate {
            ty,
            variant,
            fields: fields
                .enumerate()
                .map(|(index, field)| {
                    let mut seed = seed;
                    mix(&mut seed, index as u64);
                    stub_value(field, seed, table)
                })
                .collect::<Result<_, _>>()?,
        })
    }

    /// A few small values of `ty` to try, or `None` when the type has no in-heap sample.
    fn samples(ty: TypeId, table: &TypeTable) -> Option<Vec<Value>> {
        let descriptor = table.get(ty)?;
        Some(match &descriptor.kind {
            TypeKind::Bool => vec![Value::Bool(false), Value::Bool(true)],
            TypeKind::Char => vec![Value::Char('a'), Value::Char('\u{1F600}')],
            TypeKind::Integer { signed, width } => {
                let mut out = vec![
                    Value::from_int(0, *width, *signed),
                    Value::from_int(1, *width, *signed),
                ];
                out.push(Value::from_int(3, *width, *signed));
                if *signed {
                    out.push(Value::from_int((-2i128) as u128, *width, *signed));
                }
                out.push(Value::from_int(u128::MAX, *width, *signed));
                out
            }
            TypeKind::Float(width) => vec![
                Value::from_float(FloatVal::from_bits(0.0, width.bits())?),
                Value::from_float(FloatVal::from_bits(2.5, width.bits())?),
            ],
            TypeKind::Str => vec![Value::Str(String::new()), Value::Str("hi".to_owned())],
            TypeKind::Tuple(elements) if elements.is_empty() => vec![Value::Unit],
            TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Closure { .. } => {
                // The zero, and one with every scalar field bumped.
                let zero = zero_value(ty, table).ok()?;
                vec![zero.clone(), bump(&zero)]
            }
            _ => return None,
        })
    }

    fn bump(value: &Value) -> Value {
        match value {
            Value::Int {
                value,
                width,
                signed,
            } => Value::from_int((*value + 1) as u128, *width, *signed),
            Value::Bool(_) => Value::Bool(true),
            Value::Aggregate {
                ty,
                variant,
                fields,
            } => Value::Aggregate {
                ty: *ty,
                variant: *variant,
                fields: fields.iter().map(bump).collect(),
            },
            other => other.clone(),
        }
    }

    /// One argument vector per parameter combination (bounded), each with the heap objects
    /// pointer arguments need. `None` when a parameter type has no sample.
    pub fn argument_sets(params: &[TypeId], table: &TypeTable) -> Option<Vec<ArgumentSet>> {
        // Per parameter: the direct samples, or `(pointer, pointee)` pairs.
        let mut per_param: Vec<ArgumentSet> = Vec::new();
        for ty in params {
            let descriptor = table.get(*ty)?;
            let entries: Vec<(Value, Option<Value>)> = match &descriptor.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    let pointee_desc = table.get(*pointee)?;
                    match &pointee_desc.kind {
                        TypeKind::Str => vec![
                            (Value::Str(String::new()), None),
                            (Value::Str("hi".to_owned()), None),
                        ],
                        TypeKind::Slice(element) => {
                            let zero = zero_value(*element, table).ok()?;
                            let three = Value::Aggregate {
                                ty: *pointee,
                                variant: 0,
                                fields: vec![zero.clone(), bump(&zero), bump(&bump(&zero))],
                            };
                            let empty = Value::Aggregate {
                                ty: *pointee,
                                variant: 0,
                                fields: Vec::new(),
                            };
                            // The pointer half is filled in once the pointee is allocated.
                            vec![(Value::Undef, Some(three)), (Value::Undef, Some(empty))]
                        }
                        _ => samples(*pointee, table)?
                            .into_iter()
                            .map(|pointee| (Value::Undef, Some(pointee)))
                            .collect(),
                    }
                }
                _ => samples(*ty, table)?
                    .into_iter()
                    .map(|value| (value, None))
                    .collect(),
            };
            per_param.push(entries);
        }
        // The cartesian product, capped.
        let mut sets: Vec<ArgumentSet> = vec![Vec::new()];
        for entries in per_param {
            let mut next = Vec::new();
            for set in &sets {
                for entry in &entries {
                    let mut extended = set.clone();
                    extended.push(entry.clone());
                    next.push(extended);
                }
            }
            sets = next;
            if sets.len() > 64 {
                sets.truncate(64);
            }
        }
        Some(sets)
    }

    /// Allocates the pointees of one argument set and returns the values to pass.
    fn materialize(
        set: &[(Value, Option<Value>)],
        heap: &mut Heap,
        table: &TypeTable,
    ) -> Vec<Value> {
        set.iter()
            .map(|(value, pointee)| match pointee {
                None => value.clone(),
                Some(pointee) => {
                    let id = heap.alloc(pointee.clone());
                    let _ = table;
                    match pointee {
                        Value::Aggregate { fields, ty, .. }
                            if matches!(
                                table.get(*ty).map(|d| &d.kind),
                                Some(TypeKind::Slice(_))
                            ) =>
                        {
                            Value::Slice {
                                buf: Location::root(id),
                                off: 0,
                                len: fields.len() as u64,
                            }
                        }
                        _ => Value::Ptr(Location::root(id)),
                    }
                }
            })
            .collect()
    }

    /// Canonical heap identity for this comparison: per observation, not per run.
    ///
    /// The two sides model storage differently. JIR-S keeps one slot per local for the whole
    /// body; JIR-R makes a fresh object per evaluation, so a loop that re-creates a local passes
    /// the same address every iteration on one side and a new one on the other. Both are correct
    /// models of the same program, so identity *across* observations is not comparable here — but
    /// identity *within* one is: two arguments of one call alias or they do not, and two slice
    /// arguments share a backing buffer or they do not. So each event, and the result, gets its
    /// own numbering. (The single-model harnesses — PEA, DCE — number per run instead, and see
    /// the whole alias graph.)
    fn canonical(outcome: &Outcome) -> CanonicalOutcome {
        Canon::canonical_outcome_per_observation(outcome)
    }

    fn compare_outcomes(before: CanonicalOutcome, after: CanonicalOutcome) -> Verdict {
        match (&before.ret, &after.ret) {
            (Err(Trap::Malformed(_)), _) | (_, Err(Trap::Malformed(_))) => Verdict::Mismatch(
                format!("malformed execution: before {before:?} vs after {after:?}"),
            ),
            (Err(Trap::Unsupported(what)), _) | (_, Err(Trap::Unsupported(what))) => {
                Verdict::Skipped(format!("unsupported: {what}"))
            }
            (Err(Trap::Hook(what)), _) | (_, Err(Trap::Hook(what))) => {
                Verdict::Skipped(format!("hook: {what}"))
            }
            // The interpreters and optimized bodies count steps differently.
            (Err(Trap::Steps), _) | (_, Err(Trap::Steps)) => {
                Verdict::Skipped("step budget".to_owned())
            }
            // A transformation owes only defined executions of the original program.
            (Err(Trap::Ub(what)), _) => Verdict::Skipped(format!("original UB: {what}")),
            _ if before == after => Verdict::Agree,
            _ => Verdict::Mismatch(format!("before {before:?} vs after {after:?}")),
        }
    }

    /// Compares full JIR-R executions, including effects before a modeled failure.
    pub fn compare_funcs(
        before: &Func,
        after: &Func,
        table: &TypeTable,
        interns: &Interns,
        results: &BTreeMap<crate::jir::interns::StrId, TypeId>,
        set: &[(Value, Option<Value>)],
        step_limit: u64,
    ) -> Verdict {
        let hook = |callee: &DirectItemRef, args: Vec<Value>| -> Result<Value, Trap> {
            match results.get(&callee.link_name) {
                Some(ty) => stub_result(callee, &args, *ty, table),
                None => Err(Trap::Hook("callee outside the object".to_owned())),
            }
        };
        let mut hooks = Hooks::new(&hook);
        hooks.step_limit = step_limit;
        let run = |func: &Func| {
            let mut heap = Heap::new();
            let args = materialize(set, &mut heap, table);
            let tracked = args.clone();
            let (ret, trace) = {
                let mut interpreter = ReprInterpreter::new(func, table, interns, &hooks, &mut heap);
                (interpreter.run(args), interpreter.trace)
            };
            Canon::new().canonical_outcome(&Outcome {
                ret,
                trace,
                pointees: mires_interp::pointee_snapshots(&tracked, &heap),
            })
        };
        compare_outcomes(run(before), run(after))
    }

    /// Runs both interpreters on `body`/`func` for one argument set.
    pub fn compare(
        body: &Body,
        func: &Func,
        table: &TypeTable,
        interns: &Interns,
        results: &BTreeMap<crate::jir::interns::StrId, TypeId>,
        set: &[(Value, Option<Value>)],
        step_limit: u64,
    ) -> Verdict {
        // A `SetDiscriminant` through a pointer relies on the baseline carrier's aliasing
        // `Deref` (`ssa.rs::set_discriminant`), which the JIR-R interpreter's value semantics do
        // not model.
        if body.function_blocks().iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    crate::jir::semantic::StatementKind::SetDiscriminant { place, .. }
                        if !place.projection.is_empty() && table.is_indirect(place.ty)
                )
            })
        }) {
            return Verdict::Skipped("set_discriminant through a pointer".to_owned());
        }
        // A host marker call reads its arguments at lowering time (`ssa.rs`, consumed
        // arguments): the two sides pass them differently on purpose.
        if body.function_blocks().iter().any(|block| {
            matches!(
                &block.terminator,
                crate::jir::semantic::Terminator::Call(call)
                    if matches!(call.semantic, crate::jir::semantic::CallSemantic::Host(_))
            )
        }) {
            return Verdict::Skipped("host marker call".to_owned());
        }
        let hook = |callee: &DirectItemRef, args: Vec<Value>| -> Result<Value, Trap> {
            match results.get(&callee.link_name) {
                Some(ty) => stub_result(callee, &args, *ty, table),
                None => Err(Trap::Hook("callee outside the object".to_owned())),
            }
        };
        let mut hooks = Hooks::new(&hook);
        hooks.step_limit = step_limit;

        let mut heap_s = Heap::new();
        let args_s = materialize(set, &mut heap_s, table);
        // The pointer arguments, kept aside so the final pointees are compared after each run:
        // a store through a `&mut` parameter that is never read back is invisible in the result
        // and the trace. Captured before the spread expansion below so both sides track the same
        // list (`materialize` builds them from the same `set`).
        let tracked: Vec<Value> = args_s
            .iter()
            .filter(|arg| matches!(arg, Value::Ptr(_) | Value::Slice { .. }))
            .cloned()
            .collect();
        let semantic = {
            let (ret, trace) =
                match SemanticInterpreter::new(body, table, interns, &hooks, &mut heap_s, args_s) {
                    Ok(mut interpreter) => (interpreter.run(), interpreter.trace),
                    Err(trap) => (Err(trap), Vec::new()),
                };
            Outcome {
                ret,
                trace,
                pointees: mires_interp::pointee_snapshots(&tracked, &heap_s),
            }
        };

        let mut heap_r = Heap::new();
        let mut args_r = materialize(set, &mut heap_r, table);
        // This side's copies of the tracked pointers: same `set`, this heap's locations.
        let tracked: Vec<Value> = args_r
            .iter()
            .filter(|arg| matches!(arg, Value::Ptr(_) | Value::Slice { .. }))
            .cloned()
            .collect();
        // A spread tuple arrives at the function as its elements.
        let fn_body = body.as_fn().expect("compare expects a function body");
        if let Some(spread) = fn_body.signature.abi.spread {
            let position = fn_body
                .locals
                .iter_enumerated()
                .filter(|(_, local)| local.role == LocalRole::Argument)
                .position(|(id, _)| id == spread.local);
            if let Some(position) = position {
                match args_r.get(position).cloned() {
                    Some(Value::Aggregate { fields, .. }) => {
                        args_r.remove(position);
                        for (offset, field) in fields.into_iter().enumerate() {
                            args_r.insert(position + offset, field);
                        }
                    }
                    Some(Value::Unit) if spread.arity == 0 => {
                        // A zero-element spread tuple `()` (e.g. `FnOnce::call_once(self, ())`)
                        // materializes as `Value::Unit` and unpacks into zero parameters.
                        args_r.remove(position);
                    }
                    _ => {}
                }
            }
        }
        if fn_body.signature.abi.caller_location {
            args_r.push(Value::Opaque(OpaqueKind::CallerLocation));
        }
        let repr = {
            let (ret, trace) = {
                let mut interpreter =
                    ReprInterpreter::new(func, table, interns, &hooks, &mut heap_r);
                (interpreter.run(args_r), interpreter.trace)
            };
            Outcome {
                ret,
                trace,
                pointees: mires_interp::pointee_snapshots(&tracked, &heap_r),
            }
        };
        compare_outcomes(canonical(&semantic), canonical(&repr))
    }
}

/// The fixture corpus: every format 20 object under `build/` (the suites' `.o` files), and,
/// when `MIRES_SSA_FIXTURES=core`, the `libcore` rlibs of the built sysroots too. Every body is
/// built, verified, planned, structured, and — where the interpreters can run it — evaluated
/// against the JIR-S interpreter on generated arguments.
mod fixtures {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use super::check::{argument_sets, compare, Verdict};
    use crate::jir::interns::StrId;
    use crate::jir::semantic::TypeId;
    use crate::lower::{fuse, structure};
    use crate::opts::Opts;
    use mires_object::object;

    #[derive(Default)]
    struct Counts {
        objects: usize,
        bodies: usize,
        built: usize,
        declined: BTreeMap<String, usize>,
        planned: usize,
        structured: usize,
        structure_declined: usize,
        interpreted_bodies: usize,
        agreed_sets: usize,
        skipped: BTreeMap<String, usize>,
        no_arguments: usize,
        mismatches: Vec<String>,
        cells: usize,
        boxed: usize,
        params: usize,
        values: usize,
        inline: usize,
    }

    fn walk(dir: &Path, out: &mut Vec<PathBuf>, core: bool) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            if path.is_dir() {
                if matches!(
                    name.as_deref(),
                    Some("hostmacro-discover" | "sysroot-cache" | "target")
                ) {
                    continue;
                }
                if name.as_deref() == Some("sysroots") && !core {
                    continue;
                }
                walk(&path, out, core);
            } else if path.extension().is_some_and(|ext| ext == "o")
                || (core
                    && name.as_deref().is_some_and(|name| {
                        name.starts_with("libcore-") && name.ends_with(".rlib")
                    }))
            {
                out.push(path);
            }
        }
    }

    fn members(path: &Path) -> Vec<(String, Vec<u8>)> {
        let Ok(bytes) = std::fs::read(path) else {
            return Vec::new();
        };
        if !bytes.starts_with(b"!<arch>\n") {
            return vec![(path.display().to_string(), bytes)];
        }
        let Ok(archive) = ::object::read::archive::ArchiveFile::parse(&*bytes) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for member in archive.members().flatten() {
            if let Ok(data) = member.data(&*bytes) {
                out.push((
                    format!(
                        "{}({})",
                        path.display(),
                        String::from_utf8_lossy(member.name())
                    ),
                    data.to_vec(),
                ));
            }
        }
        out
    }

    fn check_object(label: &str, bytes: &[u8], counts: &mut Counts, seen: &mut BTreeMap<u128, ()>) {
        if !object::is_object(bytes) {
            return;
        }
        let Ok(Some(object)) = object::read(bytes) else {
            return;
        };
        counts.objects += 1;
        let interns = object.interns().expect("object interns should decode");
        let table = &interns.types;
        // Decode every body once: the result types of the object's own items stub the calls.
        let mut decoded = Vec::new();
        let mut results: BTreeMap<StrId, TypeId> = BTreeMap::new();
        for record in &object.records {
            let item = &record.summary;
            let Ok(Some((body, origins))) = object.decode_verified(item) else {
                continue;
            };
            let Some(fn_body) = body.as_fn() else {
                continue;
            };
            let link_name = interns.str_id(item.key.link_name.as_str());
            if let Some(link_name) = link_name {
                results.insert(link_name, fn_body.signature.result);
            }
            decoded.push((item.key.link_name.clone(), body, origins));
        }
        for (name, body, origins) in decoded {
            // The same item shows up in several objects; count it once.
            let key = crate::jir::summary::semantic_hash(&body, interns);
            let key = u128::from(key.lo) ^ (u128::from(key.hi) << 64);
            if seen.insert(key, ()).is_some() {
                continue;
            }
            counts.bodies += 1;
            let func = match super::super::build(&body, Some(&origins), table, interns) {
                Ok(func) => func,
                Err(decline) => {
                    let detail = match &decline {
                        crate::jir::decline::Decline::Lower(
                            crate::jir::decline::LowerDecline::Other { detail, .. },
                        ) => detail.clone(),
                        other => other.to_string(),
                    };
                    // Group verifier messages by their leading words.
                    let key: String = detail
                        .split(':')
                        .next()
                        .unwrap_or("")
                        .split_whitespace()
                        .take(8)
                        .collect::<Vec<_>>()
                        .join(" ");
                    *counts.declined.entry(key).or_insert(0) += 1;
                    if crate::env::read_test_var("MIRES_SSA_VERBOSE").is_some() {
                        eprintln!("declined {label} {name}: {detail}");
                        if detail.contains("takes the address") {
                            for block in body.function_blocks() {
                                for statement in &block.statements {
                                    if let crate::jir::semantic::StatementKind::Assign {
                                        destination,
                                        value:
                                            crate::jir::semantic::Rvalue::Reference { place, .. }
                                            | crate::jir::semantic::Rvalue::RawPointer { place, .. },
                                    } = &statement.kind
                                    {
                                        if !table.is_indirect(place.ty) {
                                            eprintln!(
                                                "    {:?} = &{:?} : {:?} (indirect {})",
                                                destination.local,
                                                place,
                                                table.get(place.ty).map(|d| &d.kind),
                                                table.is_indirect(place.ty),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            };
            counts.built += 1;
            counts.cells += func.cells.len();
            counts.boxed += func.cells.iter().filter(|cell| cell.boxed).count();
            counts.values += func.values.len();
            counts.params += func
                .blocks
                .iter()
                .skip(1)
                .map(|block| block.params.len())
                .sum::<usize>();
            let plan = fuse::plan(&func, Some(&origins), table, interns, &Opts::default());
            counts.planned += 1;
            counts.inline += plan.inline.len();
            match structure::structure(&func, &plan, table) {
                Ok(_) => counts.structured += 1,
                Err(_) => counts.structure_declined += 1,
            }
            let Some(sets) = argument_sets(&body.as_fn().unwrap().signature.arguments, table)
            else {
                counts.no_arguments += 1;
                continue;
            };
            let mut ran = false;
            for set in &sets {
                match compare(&body, &func, table, interns, &results, set, 20_000) {
                    Verdict::Agree => {
                        ran = true;
                        counts.agreed_sets += 1;
                    }
                    Verdict::Skipped(why) => {
                        *counts.skipped.entry(why).or_insert(0) += 1;
                    }
                    Verdict::Mismatch(why) => {
                        counts.mismatches.push(format!("{label} {name}: {why}"));
                    }
                }
            }
            if ran {
                counts.interpreted_bodies += 1;
            }
        }
    }

    #[test]
    fn fixture_bodies_build_verify_and_agree_with_the_semantic_interpreter() {
        // A deep body recurses through the merge points on its way up; the harness thread's
        // default stack is small.
        std::thread::Builder::new()
            .stack_size(512 << 20)
            .spawn(run_fixtures)
            .expect("spawn")
            .join()
            .expect("fixture thread");
    }

    fn run_fixtures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
        let core = crate::env::read_test_var("MIRES_SSA_FIXTURES").is_some_and(|v| v == "core");
        let mut paths = Vec::new();
        walk(&root, &mut paths, core);
        let mut counts = Counts::default();
        let mut seen = BTreeMap::new();
        for path in &paths {
            for (label, bytes) in members(path) {
                check_object(&label, &bytes, &mut counts, &mut seen);
            }
        }
        eprintln!(
            "ssa fixtures: {} objects, {} distinct bodies, {} built ({} declined), {} planned, \
             {} structured ({} declined), {} bodies interpreted, {} argument sets agreed, \
             {} bodies without argument samples, {} mismatches; {} values, {} block params, \
             {} inline, {} cells ({} boxed)",
            counts.objects,
            counts.bodies,
            counts.built,
            counts.bodies - counts.built,
            counts.planned,
            counts.structured,
            counts.structure_declined,
            counts.interpreted_bodies,
            counts.agreed_sets,
            counts.no_arguments,
            counts.mismatches.len(),
            counts.values,
            counts.params,
            counts.inline,
            counts.cells,
            counts.boxed,
        );
        let mut declined: Vec<_> = counts.declined.iter().collect();
        declined.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (reason, count) in declined {
            eprintln!("  declined {count:>5}  {reason}");
        }
        let mut skipped: Vec<_> = counts.skipped.iter().collect();
        skipped.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (reason, count) in skipped.iter().take(20) {
            eprintln!("  skipped  {count:>5}  {reason}");
        }
        for mismatch in counts.mismatches.iter().take(20) {
            eprintln!("  MISMATCH {mismatch}");
        }
        super::check::require_fixtures(counts.bodies, "ssa fixtures");
        assert!(
            counts.mismatches.is_empty(),
            "{} dual-interpreter mismatches",
            counts.mismatches.len()
        );
    }
}
