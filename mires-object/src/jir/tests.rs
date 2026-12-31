//! Schema round-trip, verification, type-table query, and core-doc freshness tests.

use std::num::NonZeroU64;

use crate::index_vec::IndexVec;

use super::interns::Interns;
use super::origin::{
    CallerLocation, Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId,
};
use super::semantic::*;
use super::summary::NormalizedBody;
use super::types::*;

fn scalar(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
    let shape = match kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
        _ => JsShape::Plain,
    };
    let mut js = JsFacts::plain(TypeId(id));
    js.is_indirect = size == 0;
    js.byte_element = matches!(kind_bits(id), 8);
    js.shape = shape;
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("non-zero align")),
        js,
    }
}

fn kind_bits(id: u128) -> u32 {
    match id {
        2 => 8,
        _ => 0,
    }
}

const UNIT: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const I32: TypeId = TypeId(3);
const OPTION_I32: TypeId = TypeId(4);
const DYN: TypeId = TypeId(5);
const REF_I32: TypeId = TypeId(6);
const NONZERO_I32: TypeId = TypeId(7);
const CORO: TypeId = TypeId(8);

/// A small world: `()`, `u8`, `i32`, `Option<i32>`, `dyn Trait`, `&i32`, `NonZero<i32>`, and a
/// two-state coroutine.
fn build_interns() -> Interns {
    let mut interns = Interns::new();
    let none = interns.intern_str("None");
    let some = interns.intern_str("Some");
    let s0 = interns.intern_str("$s0");
    let s1 = interns.intern_str("$s1");
    let empty = interns.intern_str("");
    let def = |n: u64| DefinitionId {
        crate_id: 1,
        local_hash: n,
    };

    interns.intern_type(scalar(1, TypeKind::Tuple(Vec::new()), 0));
    interns.intern_type(scalar(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.intern_type(scalar(
        3,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));

    let mut option = scalar(4, TypeKind::Opaque, 8);
    option.kind = TypeKind::Adt {
        def: def(10),
        args: vec![I32],
        abi: NominalAbi::Rust,
        boundary: PinnedBoundary::None,
        kind: AdtKind::Enum {
            variants: IndexVec::from(vec![
                VariantDescriptor {
                    name: none,
                    fields: IndexVec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: some,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str("_0")),
                        ty: I32,
                        offset: 4,
                    }]),
                    logical_discr: 1,
                },
            ]),
            tag_layout: EnumTagLayout::Direct(IntWidth::W32),
            result_ok_variant: None,
            tag_key: None,
            meta: EnumMeta::default(),
        },
    };
    option.js.is_indirect = true;
    option.js.needs_clone = true;
    option.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(option);

    let mut dynamic = scalar(5, TypeKind::Opaque, 0);
    dynamic.kind = TypeKind::Dynamic {
        principal: Some(TraitRefKey::non_generic(def(20))),
        auto: Vec::new(),
    };
    dynamic.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
    dynamic.js.is_indirect = true;
    interns.intern_type(dynamic);

    let mut reference = scalar(6, TypeKind::Opaque, 4);
    reference.kind = TypeKind::Reference {
        pointee: I32,
        mutable: false,
    };
    reference.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(reference);

    let mut nonzero = scalar(7, TypeKind::Opaque, 4);
    nonzero.kind = TypeKind::Adt {
        def: def(30),
        args: vec![I32],
        abi: NominalAbi::Transparent,
        boundary: PinnedBoundary::None,
        kind: AdtKind::Struct {
            name: empty,
            fields: IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Transparent,
                ty: I32,
                offset: 0,
            }]),
            meta: StructMeta::default(),
        },
    };
    nonzero.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: I32,
    });
    nonzero.js.peeled = I32;
    nonzero.js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.intern_type(nonzero);

    let mut coroutine = scalar(8, TypeKind::Opaque, 16);
    coroutine.kind = TypeKind::Coroutine(CoroutineDesc {
        def: def(40),
        upvars: vec![I32],
        saved_locals: IndexVec::from(vec![
            SavedLocal { key: s0, ty: I32 },
            SavedLocal { key: s1, ty: U8 },
        ]),
        states: vec![vec![], vec![SavedLocalId(0), SavedLocalId(1)]],
    });
    coroutine.js.is_indirect = true;
    coroutine.js.needs_clone = true;
    coroutine.js.shape = JsShape::Coroutine {
        upvar_fields: IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        }]),
    };
    interns.intern_type(coroutine);
    interns
}

fn place(local: u32, ty: TypeId) -> Place {
    Place {
        local: LocalId(local),
        projection: Vec::new(),
        ty,
    }
}

fn constant_i32(value: u128) -> Operand {
    Operand {
        ty: I32,
        kind: OperandKind::Constant(Constant::Scalar {
            bits: value,
            width: IntWidth::W32,
        }),
    }
}

/// `fn f(x: i32) -> Option<i32>`: switches on `x`, calls a direct item, calls a virtual method,
/// drops, and returns.
fn build_body(interns: &mut Interns) -> Body {
    let link = interns.intern_str("callee$h1");
    let member = interns.intern_str("map_get");
    let file = interns.intern_str("src/lib.rs");
    let location = interns.intern_source_fact(SourceFact {
        file,
        line: 3,
        col: 4,
    });
    let item = |n: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: n,
        },
        instantiation: n as u128,
    };
    Body::Function(FnBody {
        item: item(100),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![I32],
            result: OPTION_I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                ..AbiSignature::default()
            },
        },
        locals: crate::index_vec::IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: OPTION_I32,
            },
            Local {
                role: LocalRole::Argument,
                ty: I32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: I32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: DYN,
            },
            Local {
                role: LocalRole::Temporary,
                ty: UNIT,
            },
        ]),
        blocks: crate::index_vec::IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::StorageLive(LocalId(2)),
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(2, I32),
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: Operand {
                                    ty: I32,
                                    kind: OperandKind::Copy(place(1, I32)),
                                },
                                right: constant_i32(1),
                            },
                        },
                    },
                ],
                terminator: Terminator::Switch {
                    discriminant: Operand {
                        ty: I32,
                        kind: OperandKind::Copy(place(2, I32)),
                    },
                    targets: vec![(0, BlockId(1))],
                    otherwise: BlockId(2),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, OPTION_I32),
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 10,
                                },
                                variant: VariantIdx(0),
                                active_field: None,
                            },
                            result: OPTION_I32,
                            operands: Vec::new(),
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(200),
                        link_name: link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        ty: I32,
                        kind: OperandKind::Move(place(2, I32)),
                    }],
                    destination: place(0, OPTION_I32),
                    target: Some(BlockId(3)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Site(location),
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Virtual {
                        slot: 3,
                        receiver: DYN,
                    },
                    semantic: CallSemantic::Host(HostPayload::Map { marker: member }),
                    arguments: vec![Operand {
                        ty: DYN,
                        kind: OperandKind::Move(place(3, DYN)),
                    }],
                    destination: place(4, UNIT),
                    target: Some(BlockId(4)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Drop {
                    place: place(0, OPTION_I32),
                    target: BlockId(1),
                    unwind: Unwind::Continue,
                    replace: false,
                    async_drop: None,
                    glue: DropGlue::None,
                },
            },
        ]),
    })
}

fn build_origins(interns: &mut Interns, body: &Body) -> OriginTable {
    let path = interns.intern_str("demo::f");
    let name = interns.intern_str("x");
    let file = interns.intern_str("src/lib.rs");
    let fact = interns.intern_source_fact(SourceFact {
        file,
        line: 1,
        col: 0,
    });
    let origins = vec![
        Origin {
            kind: OriginKind::Statement,
            source: Some(fact),
            local_name: None,
            inline_stack: Vec::new(),
        },
        Origin {
            kind: OriginKind::Local,
            source: Some(fact),
            local_name: Some(name),
            inline_stack: vec![OriginId(0)],
        },
    ];
    use crate::index_vec::IndexVec;
    OriginTable {
        origins: IndexVec::from(origins),
        statements: vec![OriginId(0); body.statement_count()],
        terminators: IndexVec::from_elem(OriginId(0), body.function_blocks().len()),
        locals: IndexVec::from_elem(OriginId(1), body.function_locals().len()),
        item_path: path,
        root: Some(fact),
    }
}

#[test]
fn body_round_trips_and_verifies() {
    let mut interns = build_interns();
    let body = build_body(&mut interns);
    interns.types.verify().expect("type table verifies");
    body.verify(&interns.types, &interns)
        .expect("hand-built body verifies");

    let bytes = postcard::to_allocvec(&body).expect("serialize body");
    let decoded: Body = postcard::from_bytes(&bytes).expect("deserialize body");
    assert_eq!(decoded, body);
    decoded
        .verify(&interns.types, &interns)
        .expect("decoded body verifies");

    let table_bytes = postcard::to_allocvec(&interns).expect("serialize interns");
    let mut decoded_interns: Interns =
        postcard::from_bytes(&table_bytes).expect("deserialize interns");
    assert_eq!(decoded_interns.types, interns.types);
    assert_eq!(decoded_interns.strings, interns.strings);
    assert_eq!(
        decoded_interns.intern_str("callee$h1"),
        interns.intern_str("callee$h1")
    );
    assert_eq!(decoded_interns.types.len(), 8);
    decoded_interns
        .types
        .verify()
        .expect("decoded table verifies");
}

#[test]
fn origins_are_outside_equality_and_check_lengths() {
    let mut interns = build_interns();
    let body = build_body(&mut interns);
    let origins = build_origins(&mut interns, &body);
    body.verify_origins(&origins).expect("origins match");

    let bytes = postcard::to_allocvec(&origins).expect("serialize origins");
    let decoded: OriginTable = postcard::from_bytes(&bytes).expect("deserialize origins");
    assert_eq!(decoded, origins);

    let mut short = origins;
    short.statements.pop();
    assert!(body.verify_origins(&short).is_err());

    // A second body with the same semantic content is equal regardless of its origins.
    let same = build_body(&mut interns);
    assert_eq!(same, body);
}

#[test]
fn verify_rejects_broken_bodies() {
    let mut interns = build_interns();
    let body = build_body(&mut interns);

    let mut swapped = body.clone();
    swapped
        .as_fn_mut()
        .unwrap()
        .locals
        .as_mut_slice()
        .swap(0, 1);
    assert!(swapped.verify(&interns.types, &interns).is_err());

    let mut missing_type = body.clone();
    missing_type.as_fn_mut().unwrap().locals[LocalId(2)].ty = TypeId(999);
    let error = missing_type
        .verify(&interns.types, &interns)
        .expect_err("missing type");
    assert_eq!(
        error.message,
        format!("late-IR local references missing type {:032x}", 999)
    );

    let mut bad_block = body.clone();
    bad_block.function_blocks_mut().unwrap()[BlockId(0)].terminator = Terminator::Goto(BlockId(42));
    assert_eq!(
        bad_block
            .verify(&interns.types, &interns)
            .expect_err("bad block")
            .message,
        "late-IR references missing block 42"
    );

    let mut bad_receiver = body.clone();
    if let Terminator::Call(call) =
        &mut bad_receiver.function_blocks_mut().unwrap()[BlockId(3)].terminator
    {
        call.callee = Callee::Virtual {
            slot: 3,
            receiver: I32,
        };
    }
    assert_eq!(
        bad_receiver
            .verify(&interns.types, &interns)
            .expect_err("bad receiver")
            .message,
        "late-IR virtual call receiver is not a trait object"
    );

    let mut bad_string = body;
    if let Terminator::Call(call) =
        &mut bad_string.function_blocks_mut().unwrap()[BlockId(2)].terminator
    {
        call.callee = Callee::Runtime {
            member: super::interns::StrId(4242),
            sysroot: true,
        };
    }
    assert!(bad_string.verify(&interns.types, &interns).is_err());
}

#[test]
fn static_and_vtable_bodies_verify() {
    let mut interns = build_interns();
    let drop = interns.intern_str("drop$h");
    let method = interns.intern_str("method$h");
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 7,
        },
        instantiation: 7,
    };
    let static_body = Body::Static(StaticBody {
        item,
        ty: I32,
        init: ConstTree::Scalar {
            bits: 5,
            width: IntWidth::W32,
        },
        mutable: true,
    });
    static_body
        .verify(&interns.types, &interns)
        .expect("static verifies");

    let vtable = Body::Vtable(VtableBody {
        item,
        concrete: I32,
        trait_ref: None,
        drop_in_place: Some(DirectItemRef {
            item,
            link_name: drop,
        }),
        size: 4,
        align: NonZeroU64::new(4).unwrap(),
        methods: vec![
            VtableMethod::Method(DirectItemRef {
                item,
                link_name: method,
            }),
            VtableMethod::Vacant,
        ],
    });
    vtable
        .verify(&interns.types, &interns)
        .expect("vtable verifies");
    let bytes = postcard::to_allocvec(&vtable).expect("serialize vtable");
    let decoded: Body = postcard::from_bytes(&bytes).expect("deserialize vtable");
    assert_eq!(decoded, vtable);
}

#[test]
fn type_table_helpers_answer_like_v1() {
    let interns = build_interns();
    let types = &interns.types;
    assert!(types.is_indirect(OPTION_I32));
    assert!(!types.is_indirect(I32));
    assert!(!types.is_indirect(REF_I32));
    assert!(types.needs_clone(OPTION_I32));
    assert!(!types.needs_clone(REF_I32));
    assert!(types.is_zst(UNIT));
    assert_eq!(types.peeled(NONZERO_I32), I32);
    assert_eq!(types.int_info(NONZERO_I32), Some((true, 32)));
    assert_eq!(types.int_repr(I32), IntRepr::Number);
    assert_eq!(types.int_repr(OPTION_I32), IntRepr::Number);
    assert_eq!(
        types.enum_repr(OPTION_I32),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
    assert_eq!(
        types.enum_repr(CORO),
        Some(EnumRepr::Wire(WireEnumRepr::State))
    );
    assert!(types.byte_element(U8));
    assert_eq!(types.pointer_form(REF_I32), Some(PointerForm::Slot));
    assert_eq!(types.variants(OPTION_I32).len(), 2);
    assert_eq!(
        types.variant_with_discriminant(OPTION_I32, 1),
        Some(VariantIdx(1))
    );
    assert_eq!(types.variant_with_discriminant(OPTION_I32, 9), None);

    // Field keys: an enum reads its downcast variant, a transparent wrapper is its field, a
    // coroutine reads upvars by index and saved locals by `$sN`.
    let some_payload = types
        .field(OPTION_I32, Some(VariantIdx(1)), FieldIdx(0))
        .expect("Some._0");
    assert_eq!(some_payload.ty, I32);
    assert!(matches!(some_payload.key, FieldKey::Name(_)));
    assert_eq!(
        types
            .field(NONZERO_I32, None, FieldIdx(0))
            .map(|field| field.key),
        Some(FieldKey::Transparent)
    );
    assert_eq!(
        types.field(UNIT, None, FieldIdx(0)).map(|field| field.key),
        Some(FieldKey::Transparent)
    );
    assert_eq!(
        types.field(CORO, None, FieldIdx(0)).map(|field| field.key),
        Some(FieldKey::Index(0))
    );
    let saved = types
        .field(CORO, Some(VariantIdx(1)), FieldIdx(1))
        .expect("state 1 field 1");
    assert_eq!(saved.ty, U8);
    assert_eq!(
        saved.key,
        FieldKey::Name(interns.string_index_for_test("$s1"))
    );
}

#[test]
fn type_table_is_canonical_regardless_of_insertion_order() {
    let mut forward = TypeTable::new();
    let mut backward = TypeTable::new();
    let descriptors: Vec<_> = (1..=5).map(|id| scalar(id, TypeKind::Bool, 1)).collect();
    for descriptor in &descriptors {
        forward.insert(descriptor.clone());
    }
    for descriptor in descriptors.iter().rev() {
        backward.insert(descriptor.clone());
    }
    assert_eq!(forward, backward);
    assert!(!forward.insert(descriptors[0].clone()));
    forward.verify().expect("verifies");
    let bytes = postcard::to_allocvec(&forward).expect("serialize");
    let decoded: TypeTable = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(decoded, forward);
    assert_eq!(decoded.get(TypeId(3)).map(|d| d.id), Some(TypeId(3)));
}

#[test]
fn interns_dedup_and_keep_ids_stable() {
    let mut interns = Interns::new();
    let a = interns.intern_str("a");
    let b = interns.intern_str("b");
    assert_ne!(a, b);
    assert_eq!(interns.intern_str("a"), a);
    let bytes = interns.intern_bytes(b"xyz");
    assert_eq!(interns.intern_bytes(b"xyz"), bytes);
    assert_eq!(interns.bytes(bytes), Some(&b"xyz"[..]));
    let sig = SigDescriptor {
        inputs: vec![TypeId(1)],
        output: TypeId(2),
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: true,
    };
    let id = interns.intern_sig(sig.clone());
    assert_eq!(interns.intern_sig(sig.clone()), id);
    assert_eq!(interns.sig(id), Some(&sig));
}

#[test]
fn caller_location_inline_hint_and_dyn_upcast_verify_and_normalize() {
    assert!(CallerLocation::Forward.is_forward());
    assert!(!CallerLocation::Forward.is_not_tracked());
    assert!(CallerLocation::Forward.is_tracked());
    assert!(CallerLocation::NotTracked.is_not_tracked());
    assert!(!CallerLocation::NotTracked.is_forward());
    assert!(!CallerLocation::NotTracked.is_tracked());
    assert_eq!(
        CallerLocation::Site(SourceFactId(0)).site(),
        Some(SourceFactId(0))
    );

    let mut interns = build_interns();
    let callee_name = interns.intern_str("callee$h1");
    let def_id = |local_hash| DefinitionId {
        crate_id: 1,
        local_hash,
    };
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: def_id(90),
            instantiation: 0,
        },
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 2,
                caller_location: true,
                inline: InlineHint::Hint,
                ..AbiSignature::default()
            },
        },
        locals: crate::index_vec::IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: I32,
            },
            Local {
                role: LocalRole::Argument,
                ty: I32,
            },
        ]),
        blocks: crate::index_vec::IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, I32),
                        value: Rvalue::Cast {
                            kind: CastKind::DynUpcast { slot: Some(4) },
                            value: Operand {
                                ty: I32,
                                kind: OperandKind::Copy(place(1, I32)),
                            },
                            result: I32,
                        },
                    },
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: def_id(91),
                            instantiation: 0,
                        },
                        link_name: callee_name,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![constant_i32(1)],
                    destination: place(0, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: def_id(92),
                            instantiation: 0,
                        },
                        link_name: callee_name,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![constant_i32(2)],
                    destination: place(0, I32),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::Forward,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
    });

    body.verify(&interns.types, &interns)
        .expect("CallerLocation and DynUpcast verify");
    let encoded = postcard::to_allocvec(&body).expect("encode v27 body");
    let decoded: Body = postcard::from_bytes(&encoded).expect("decode v27 body");
    assert_eq!(decoded, body);

    let normalized = NormalizedBody::of(&body, &interns);
    assert!(normalized.source_facts.is_empty());
    let norm_blocks = normalized.body.function_blocks();
    match &norm_blocks[0].terminator {
        Terminator::Call(call) => assert_eq!(call.track_caller, CallerLocation::NotTracked),
        other => panic!("expected call, got {other:?}"),
    }
    match &norm_blocks[1].terminator {
        Terminator::Call(call) => assert_eq!(call.track_caller, CallerLocation::Forward),
        other => panic!("expected call, got {other:?}"),
    }
}

#[test]
fn boundary_kind_verifies_and_roundtrips() {
    let mut table = TypeTable::new();
    let i32_desc = scalar(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    );
    table.insert(i32_desc.clone());

    let mut box_desc = TypeDescriptor {
        id: TypeId(2),
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: vec![TypeId(1)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: super::interns::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(TypeId(2)),
    };
    table.insert(box_desc.clone());
    table.verify().expect("valid Box boundary_kind verifies");

    let encoded = postcard::to_allocvec(&table).expect("encode type table");
    let decoded: TypeTable = postcard::from_bytes(&encoded).expect("decode type table");
    assert_eq!(decoded, table);
    assert_eq!(
        decoded.get(TypeId(2)).map(TypeDescriptor::boundary_kind),
        Some(BoundaryKind::Box)
    );
    assert_eq!(
        decoded.get(TypeId(2)).map(TypeDescriptor::allocator),
        Some(AllocatorIdentity::Global)
    );

    // Conflicting heap allocators between StructCandidate and StructBoundaryKind must be rejected.
    box_desc
        .struct_meta_mut()
        .expect("struct meta")
        .boundary_kind = StructBoundaryKind::Box(HeapAllocator::Custom);
    let mut bad_alloc = TypeTable::new();
    bad_alloc.insert(i32_desc);
    bad_alloc.insert(box_desc);
    assert!(bad_alloc.verify().is_err());
}

#[test]
fn export_schemas_and_boundary_kinds_verify_and_roundtrip() {
    let mut interns = Interns::new();
    let i32_desc = scalar(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    );
    interns.intern_type(i32_desc);
    let host_box_name = interns.intern_str("HostBox");
    let variant_js = interns.intern_str("resize-view");
    let field_js = interns.intern_str("view-width");
    let def_link = interns.intern_str("default_i32$h01");
    let host_box_desc = TypeDescriptor {
        id: TypeId(2),
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: vec![TypeId(1)],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: host_box_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostBox,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(TypeId(2)),
    };
    interns.intern_type(host_box_desc);
    interns.intern_export_schema(
        TypeId(2),
        super::ExportSchema::try_new(
            vec![(VariantIdx(0), variant_js)],
            vec![(
                VariantIdx(0),
                FieldIdx(0),
                super::ExportFieldPolicy::Wire {
                    rename: Some(field_js),
                    default: super::ExportFieldDefault::Default(Some(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 99,
                            },
                            instantiation: 1,
                        },
                        link_name: def_link,
                    })),
                    skip_if_none: false,
                },
            )],
        )
        .expect("valid export schema"),
    );
    interns
        .types
        .verify()
        .expect("HostBox boundary_kind verifies");
    interns
        .verify_export_schemas()
        .expect("export_schemas verifies");
    let deps = interns.reachable_export_default_fns([TypeId(2)]);
    assert!(deps.contains(&def_link));

    let encoded = postcard::to_allocvec(&interns).expect("encode interns");
    let decoded: Interns = postcard::from_bytes(&encoded).expect("decode interns");
    assert_eq!(decoded, interns);
    assert_eq!(
        decoded
            .export_schema(TypeId(2))
            .and_then(|s| s.variant_name(VariantIdx(0))),
        Some(variant_js)
    );
}

#[test]
fn representation_candidates_linked_index_and_structural_eq_verify_and_roundtrip() {
    let mut table = TypeTable::new();
    let i32_desc = scalar(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    );
    table.insert(i32_desc);

    let mk_struct = |id: u128, candidate: StructCandidate| {
        let mut js = JsFacts::plain(TypeId(id));
        js.is_indirect = true;
        js.needs_clone = true;
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: id as u64,
                },
                args: vec![TypeId(1)],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: super::interns::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js,
        }
    };

    for (id, cand) in [
        (2, StructCandidate::Box(HeapAllocator::Global)),
        (3, StructCandidate::Vec(HeapAllocator::Global)),
        (4, StructCandidate::String),
        (5, StructCandidate::BTreeMap(HeapAllocator::Global)),
    ] {
        table.insert(mk_struct(id, cand));
    }

    let mut enum_js = JsFacts::plain(TypeId(6));
    enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: true });
    let enum_desc = TypeDescriptor {
        id: TypeId(6),
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 4,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![VariantDescriptor {
                    name: super::interns::StrId(0),
                    fields: IndexVec::new(),
                    logical_discr: 0,
                }]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: true,
                    boundary_kind: EnumBoundaryKind::None,
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: enum_js,
    };
    table.insert(enum_desc);
    table.verify().expect("valid new candidates verify");
    assert!(table.is_primitive_enum(TypeId(6)));
    assert_eq!(
        table.get(TypeId(6)).map(TypeDescriptor::candidate),
        Some(RepresentationCandidate::StructuralEqEnum)
    );
    assert_eq!(
        table.get(TypeId(4)).map(TypeDescriptor::allocator),
        Some(AllocatorIdentity::Global)
    );

    let encoded = postcard::to_allocvec(&table).expect("encode table");
    let decoded: TypeTable = postcard::from_bytes(&encoded).expect("decode table");
    assert_eq!(decoded, table);
}

#[test]
fn layout_enum_coroutine_and_export_invariants() {
    use super::interns::StrId;

    // LayoutShape + DropKind helpers and postcard round-trip.
    let layouts = [
        LayoutFacts::zst(),
        LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()).with_drop(DropKind::Structural),
        LayoutFacts::unsized_layout(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
        LayoutFacts::unknown(false),
        LayoutFacts::unknown(true),
    ];
    for layout in layouts {
        let bytes = postcard::to_allocvec(&layout).expect("encode LayoutFacts");
        let decoded: LayoutFacts = postcard::from_bytes(&bytes).expect("decode LayoutFacts");
        assert_eq!(decoded, layout);
    }
    assert!(layouts[0].is_zst() && layouts[0].is_sized() && !layouts[0].needs_drop());
    assert_eq!(layouts[1].size(), Some(16));
    assert_eq!(layouts[1].align(), Some(8));
    assert!(layouts[1].needs_drop() && !layouts[1].has_own_drop());
    assert!(
        !layouts[2].is_sized()
            && matches!(
                layouts[2].shape,
                LayoutShape::Unsized { prefix_size: 4, .. }
            )
    );
    assert!(layouts[2].needs_drop() && layouts[2].has_own_drop());
    assert!(!layouts[3].is_sized() && layouts[3].size().is_none() && layouts[3].align().is_none());
    assert!(layouts[4].is_sized() && layouts[4].size().is_none() && !layouts[4].is_zst());

    // Wire vs link-time EnumRepr split, derived is_primitive_enum,
    // IntWidth/FloatWidth round-trips, and out-of-range verifier rejections.
    for width in [
        IntWidth::W8,
        IntWidth::W16,
        IntWidth::W32,
        IntWidth::W64,
        IntWidth::W128,
    ] {
        assert_eq!(IntWidth::from_bits(width.bits()), Some(width));
        assert_eq!(IntWidth::from_bytes(width.bytes()), Some(width));
        let enc = postcard::to_allocvec(&width).expect("encode IntWidth");
        assert_eq!(
            postcard::from_bytes::<IntWidth>(&enc).expect("decode IntWidth"),
            width
        );
    }
    for width in [
        FloatWidth::F16,
        FloatWidth::F32,
        FloatWidth::F64,
        FloatWidth::F128,
    ] {
        assert_eq!(FloatWidth::from_bits(width.bits()), Some(width));
        let enc = postcard::to_allocvec(&width).expect("encode FloatWidth");
        assert_eq!(
            postcard::from_bytes::<FloatWidth>(&enc).expect("decode FloatWidth"),
            width
        );
    }

    // Link-time SpecializedEnumRepr overlay is never serialized on the wire.
    let mut interns = build_interns();
    assert_eq!(
        interns.types.enum_repr(OPTION_I32),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }))
    );
    assert!(!interns.types.is_primitive_enum(OPTION_I32));
    interns.types.set_specialized_enum_repr(
        OPTION_I32,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    interns.types.set_sentinel_none(Some("$sn".to_owned()));
    assert_eq!(
        interns.types.enum_repr(OPTION_I32),
        Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }))
    );
    let wire_bytes = postcard::to_allocvec(&interns.types).expect("encode TypeTable");
    let decoded_types: TypeTable = postcard::from_bytes(&wire_bytes).expect("decode TypeTable");
    assert_eq!(
        decoded_types.enum_repr(OPTION_I32),
        Some(EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })),
        "postcard round-trip must drop link-time SpecializedEnumRepr overlay"
    );
    assert_eq!(decoded_types.sentinel_none(), None);

    // Out-of-range result_ok_variant and Niche::untagged_variant are rejected.
    let mut bad_result_ok = interns.types.clone();
    if let TypeKind::Adt {
        kind: AdtKind::Enum {
            result_ok_variant, ..
        },
        ..
    } = &mut bad_result_ok.get_mut(OPTION_I32).unwrap().kind
    {
        *result_ok_variant = Some(VariantIdx(2));
    }
    assert!(bad_result_ok.verify().is_err());

    let mut bad_niche = interns.types.clone();
    if let TypeKind::Adt {
        kind: AdtKind::Enum { tag_layout, .. },
        ..
    } = &mut bad_niche.get_mut(OPTION_I32).unwrap().kind
    {
        *tag_layout = EnumTagLayout::Niche(Niche {
            untagged_variant: VariantIdx(5),
            niche_field: vec![FieldIdx(0)],
            niche_start: 0,
            valid_range: (1, 1),
        });
    }
    assert!(bad_niche.verify().is_err());

    // CoroutineDesc rejects out-of-range SavedLocalId in states.
    let mut bad_coro = interns.types.clone();
    if let TypeKind::Coroutine(coro) = &mut bad_coro.get_mut(CORO).unwrap().kind {
        coro.states[1].push(SavedLocalId(99));
    }
    assert!(bad_coro.verify().is_err());

    // Primitives carry no struct/enum meta; ExportSchema rejects duplicate keys & non-ADT targets.
    assert!(interns.types.get(I32).unwrap().struct_meta().is_none());
    assert!(interns.types.get(I32).unwrap().enum_meta().is_none());
    assert!(interns.types.get(OPTION_I32).unwrap().enum_meta().is_some());
    assert!(interns
        .types
        .get(OPTION_I32)
        .unwrap()
        .struct_meta()
        .is_none());

    let k_a = interns.intern_str("a");
    let k_b = interns.intern_str("b");
    assert!(super::ExportSchema::try_new(
        vec![(VariantIdx(0), k_a), (VariantIdx(0), k_b)],
        Vec::new(),
    )
    .is_err());
    assert!(super::ExportSchema::try_new(
        Vec::new(),
        vec![
            (
                VariantIdx(0),
                FieldIdx(0),
                super::ExportFieldPolicy::Omit { default_fn: None }
            ),
            (
                VariantIdx(0),
                FieldIdx(0),
                super::ExportFieldPolicy::Omit { default_fn: None }
            ),
        ],
    )
    .is_err());
    assert!(super::ExportSchema::try_new(
        Vec::new(),
        vec![
            (
                VariantIdx(0),
                FieldIdx(0),
                super::ExportFieldPolicy::Wire {
                    rename: Some(k_a),
                    default: super::ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            ),
            (
                VariantIdx(0),
                FieldIdx(1),
                super::ExportFieldPolicy::Wire {
                    rename: Some(k_a),
                    default: super::ExportFieldDefault::Required,
                    skip_if_none: true,
                },
            ),
        ],
    )
    .is_err());

    // Attaching an ExportSchema to a primitive (non-ADT) fails verification.
    let mut bad_export = build_interns();
    bad_export.intern_export_schema(
        I32,
        super::ExportSchema::try_new(vec![(VariantIdx(0), StrId(0))], Vec::new()).unwrap(),
    );
    assert!(bad_export.verify_export_schemas().is_err());

    // SigAbi::RustCall { spread_arity } round-trip and accessor.
    let sig_rc = SigDescriptor {
        inputs: vec![I32, U8],
        output: UNIT,
        abi: SigAbi::RustCall {
            spread_arity: Some(2),
        },
        track_caller: false,
        unwind: true,
    };
    assert_eq!(sig_rc.abi.spread_arity(), Some(2));
    assert_eq!(SigAbi::Rust.spread_arity(), None);
    let enc_sig = postcard::to_allocvec(&sig_rc).expect("encode SigDescriptor");
    let dec_sig: SigDescriptor = postcard::from_bytes(&enc_sig).expect("decode SigDescriptor");
    assert_eq!(dec_sig, sig_rc);
}

#[test]
fn vtable_body_roundtrip() {
    let mut interns = build_interns();
    let drop_name = interns.intern_str("drop_glue$h1");
    let method_name = interns.intern_str("method$h1");
    let super_vtable_name = interns.intern_str("super_vt$h1");

    let mk_item = |n: u64| ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: n,
        },
        instantiation: u128::from(n),
    };
    let drop_ref = DirectItemRef {
        item: mk_item(1),
        link_name: drop_name,
    };
    let method_ref = DirectItemRef {
        item: mk_item(2),
        link_name: method_name,
    };

    let trait_key = TraitRefKey::new(
        DefinitionId {
            crate_id: 2,
            local_hash: 21,
        },
        0xdead_beef,
    );
    let vtable = Body::Vtable(VtableBody {
        item: mk_item(20),
        concrete: I32,
        trait_ref: Some(trait_key),
        drop_in_place: Some(drop_ref),
        size: 4,
        align: NonZeroU64::new(4).unwrap(),
        methods: vec![
            VtableMethod::Method(method_ref),
            VtableMethod::Vacant,
            VtableMethod::TraitVPtr(super_vtable_name),
        ],
    });
    assert!(vtable.is_vtable());
    assert_eq!(vtable.kind_str(), "vtable");
    assert_eq!(vtable.item(), mk_item(20));
    let vt = vtable.as_vtable().expect("vtable body");
    assert_eq!(VtableBody::HEADER_SLOTS, 3);
    assert_eq!(vt.method_at_slot(0), None);
    assert_eq!(vt.method_at_slot(2), None);
    assert_eq!(
        vt.method_at_slot(3),
        Some(&VtableMethod::Method(method_ref))
    );
    assert_eq!(vt.method_at_slot(4), Some(&VtableMethod::Vacant));
    assert_eq!(
        vt.method_at_slot(5),
        Some(&VtableMethod::TraitVPtr(super_vtable_name))
    );
    assert_eq!(vt.method_at_slot(6), None);
    assert_eq!(
        vt.enumerated_methods()
            .map(|(slot, _)| slot)
            .collect::<Vec<_>>(),
        vec![3, 4, 5]
    );
    vtable
        .verify(&interns.types, &interns)
        .expect("vtable verifies");
    let vtable_enc = postcard::to_allocvec(&vtable).expect("encode vtable");
    assert_eq!(
        postcard::from_bytes::<Body>(&vtable_enc).expect("decode vtable"),
        vtable
    );
}

#[test]
fn vtables_static_paths_and_calls_roundtrip() {
    let mut interns = build_interns();
    let method_name = interns.intern_str("method$h1");
    let static_name = interns.intern_str("MY_STATIC$h1");
    let field_name = interns.intern_str("inner");
    let marker_section = interns.intern_str("mires.host.test");
    let helper_key = interns.intern_str("poll");
    let helper_name = interns.intern_str("poll_helper$h1");
    let block_bytes = interns.intern_bytes(b"return 1;");

    let mk_item = |n: u64| ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: n,
        },
        instantiation: u128::from(n),
    };
    let method_ref = DirectItemRef {
        item: mk_item(2),
        link_name: method_name,
    };
    let helper_ref = DirectItemRef {
        item: mk_item(3),
        link_name: helper_name,
    };
    let static_ref = StaticRef {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 10,
        },
        link_name: static_name,
    };

    // NonEmpty<StaticStep>, StaticRef, ConstTree::ConstSlot, StaticField, StaticSlice.
    assert!(NonEmpty::<StaticStep>::from_vec(Vec::new()).is_none());
    let static_path = NonEmpty::from_vec(vec![StaticStep::Field(field_name), StaticStep::Index(2)])
        .expect("non-empty path");
    assert_eq!(static_path.len(), 2);
    assert!(!static_path.is_empty());
    let (last, prefix) = static_path.split_last();
    assert_eq!(last, &StaticStep::Index(2));
    assert_eq!(
        prefix.copied().collect::<Vec<_>>(),
        vec![StaticStep::Field(field_name)]
    );

    let static_body = Body::Static(StaticBody {
        item: mk_item(30),
        ty: OPTION_I32,
        init: ConstTree::Aggregate(vec![
            ConstTree::ConstSlot {
                index: 1,
                elements: vec![
                    ConstTree::Scalar {
                        bits: 10,
                        width: IntWidth::W32,
                    },
                    ConstTree::Scalar {
                        bits: 20,
                        width: IntWidth::W32,
                    },
                ],
            },
            ConstTree::StaticField {
                target: static_ref,
                path: static_path,
            },
            ConstTree::StaticSlice {
                target: static_ref,
                path: Vec::new(),
                start: 0,
                length: 2,
            },
        ]),
        mutable: false,
    });
    assert!(static_body.is_static());
    assert_eq!(static_body.kind_str(), "static");
    static_body
        .verify(&interns.types, &interns)
        .expect("static body verifies");
    let static_enc = postcard::to_allocvec(&static_body).expect("encode static");
    assert_eq!(
        postcard::from_bytes::<Body>(&static_enc).expect("decode static"),
        static_body
    );

    // W5 + W6 + O9: Function body with CallSemantic::Host(HostPayload), Callee::Indirect,
    // BodySemantic::{DropGlue { loop_bound: BoundedStd }, StdContainerDrop}, and
    // StandardOperation::{TypeIdEq, TypeIdPartialEq, TypeIdPartialNe}.
    assert!(StandardOperation::TypeIdEq.is_type_id_cmp());
    assert!(StandardOperation::TypeIdPartialEq.is_type_id_cmp());
    assert!(StandardOperation::TypeIdPartialNe.is_type_id_cmp());
    assert!(!StandardOperation::StrLen.is_type_id_cmp());
    let bounded_drop = BodySemantic::DropGlue {
        ty: OPTION_I32,
        loop_bound: DropGlueLoop::BoundedStd,
    };
    assert_eq!(bounded_drop.drop_glue_ty(), Some(OPTION_I32));
    assert!(bounded_drop.is_bounded_drop_glue());
    assert!(!BodySemantic::drop_glue(OPTION_I32).is_bounded_drop_glue());

    let fn_body = Body::Function(FnBody {
        item: mk_item(40),
        semantic: bounded_drop,
        signature: Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: I32,
            },
            Local {
                role: LocalRole::Argument,
                ty: I32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(Operand {
                            ty: I32,
                            kind: OperandKind::Copy(place(1, I32)),
                        }),
                        signature: I32,
                    },
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: marker_section,
                        def: mk_item(41).definition,
                        helpers: vec![(helper_key, helper_ref)],
                    }),
                    arguments: vec![constant_i32(7)],
                    destination: place(0, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(method_ref),
                    semantic: CallSemantic::Host(HostPayload::Block(block_bytes)),
                    arguments: Vec::new(),
                    destination: place(0, I32),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(method_ref),
                    semantic: CallSemantic::Standard(StandardOperation::TypeIdEq),
                    arguments: Vec::new(),
                    destination: place(0, I32),
                    target: Some(BlockId(3)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
    });
    assert!(fn_body.is_function());
    assert_eq!(fn_body.kind_str(), "function");
    let fn_ref = fn_body.as_fn().expect("fn body");
    assert!(matches!(
        &fn_ref.blocks[BlockId(0)].terminator,
        Terminator::Call(call) if call.semantic.is_host() && !call.semantic.is_raw_js()
    ));
    assert!(matches!(
        &fn_ref.blocks[BlockId(1)].terminator,
        Terminator::Call(call) if call.semantic.is_host() && call.semantic.is_raw_js()
    ));
    fn_body
        .verify(&interns.types, &interns)
        .expect("fn body verifies");
    let fn_enc = postcard::to_allocvec(&fn_body).expect("encode fn body");
    assert_eq!(
        postcard::from_bytes::<Body>(&fn_enc).expect("decode fn body"),
        fn_body
    );

    let std_drop_sem = BodySemantic::StdContainerDrop;
    let std_drop_enc = postcard::to_allocvec(&std_drop_sem).expect("encode StdContainerDrop");
    assert_eq!(
        postcard::from_bytes::<BodySemantic>(&std_drop_enc).expect("decode StdContainerDrop"),
        std_drop_sem
    );
}

#[test]
fn standard_operation_iter_all_decodes_beyond_single_byte_varint() {
    let all_ops: Vec<StandardOperation> = StandardOperation::iter_all().collect();
    assert!(
        all_ops.len() > 128,
        "StandardOperation::iter_all() must decode 2-byte varint tags beyond 127 (got {})",
        all_ops.len()
    );
    assert!(all_ops.contains(&StandardOperation::TypeIdEq));
    assert!(all_ops.contains(&StandardOperation::TypeIdPartialEq));
    assert!(all_ops.contains(&StandardOperation::TypeIdPartialNe));
    assert!(all_ops.contains(&StandardOperation::RcNew));
    assert!(all_ops.contains(&StandardOperation::PanicHasCustomHook));
    assert!(all_ops.contains(&StandardOperation::PanicHookInstall));
    assert!(all_ops.contains(&StandardOperation::SliceRevSwap));
    assert!(all_ops.contains(&StandardOperation::SliceAlignTo));
    assert!(all_ops.contains(&StandardOperation::SliceCmp));
    assert!(all_ops.contains(&StandardOperation::PtrSwapNonOverlapping));
    assert!(all_ops.contains(&StandardOperation::PartialOrdLt));
    assert!(all_ops.contains(&StandardOperation::ZipNew));
    assert!(all_ops.contains(&StandardOperation::RcPtrEq));
    assert!(all_ops.contains(&StandardOperation::RcStrongCount));
    assert!(all_ops.contains(&StandardOperation::RcGetMut));
    assert!(all_ops.contains(&StandardOperation::RcMakeMut));
    assert!(all_ops.contains(&StandardOperation::RcTryUnwrap));
    assert!(all_ops.contains(&StandardOperation::VecInsert));
    assert!(all_ops.contains(&StandardOperation::VecSplitOff));
    assert!(all_ops.contains(&StandardOperation::CellSwap));
    assert!(all_ops.contains(&StandardOperation::VecAppend));
    assert!(all_ops.contains(&StandardOperation::SliceCopyFromSlice));
    assert!(all_ops.contains(&StandardOperation::ManagedDealloc));
    assert!(all_ops.contains(&StandardOperation::DropInPlace));
    assert!(all_ops.contains(&StandardOperation::NoAllocShimMarker));
    assert!(all_ops.contains(&StandardOperation::NativeRcNew));
    assert!(all_ops.contains(&StandardOperation::NativeRcNewCyclicInit));
    assert!(all_ops.contains(&StandardOperation::NativeRcDowncastUnchecked));
    assert!(all_ops.contains(&StandardOperation::NativeWeakNew));
    assert_eq!(all_ops.last(), Some(&StandardOperation::NativeWeakFromRaw));
    assert_eq!(
        all_ops.iter().filter(|op| op.is_native_rc()).count(),
        23,
        "expected 23 NativeRc* variants"
    );
    assert_eq!(
        all_ops.iter().filter(|op| op.is_native_weak()).count(),
        10,
        "expected 10 NativeWeak* variants"
    );
    assert!(!JsFacts::plain(TypeId(1)).is_freeze);
}

impl Interns {
    /// The id already interned for `value`, for tests that hold an immutable table.
    fn string_index_for_test(&self, value: &str) -> super::interns::StrId {
        self.str_id(value).expect("string was interned")
    }
}
