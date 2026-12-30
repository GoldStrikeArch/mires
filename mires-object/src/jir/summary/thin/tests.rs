use std::num::NonZeroU64;

use super::*;
use crate::index_vec::IndexVec;
use crate::jir::origin::CallerLocation;
use crate::jir::semantic::{
    AbiSignature, BasicBlock, BinaryOp, BlockId, BodySemantic, Call, CallSemantic, Callee,
    CastKind, ConstTree, Constant, DirectItemRef, DropGlueLoop, GlobalReference, HostPayload,
    ItemId, Local, LocalId, LocalRole, Operand, OperandKind, Place, Projection, RawPointerKind,
    Rvalue, Signature, StandardOperation, Statement, StatementKind, StaticBody, Terminator, Unwind,
    VtableBody,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{
    AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts,
    IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    StructCandidate, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
};

const UNIT: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const I32: TypeId = TypeId(3);
const USIZE: TypeId = TypeId(4);
const STR: TypeId = TypeId(5);
const REF_STR: TypeId = TypeId(6);
const PTR_U8: TypeId = TypeId(7);
const PTR_I32: TypeId = TypeId(8);
const DYN_TRAIT: TypeId = TypeId(9);
const REF_DYN_TRAIT: TypeId = TypeId(10);
const ENUM_TY: TypeId = TypeId(11);
const STRING_TY: TypeId = TypeId(12);
const VEC_TY: TypeId = TypeId(13);
const STRUCT_TY: TypeId = TypeId(14);
const REF_STRUCT: TypeId = TypeId(15);
const PTR_STRUCT: TypeId = TypeId(16);

const TRAIT_DEF: DefinitionId = DefinitionId {
    crate_id: 2,
    local_hash: 77,
};

fn def(local_hash: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 1,
        local_hash,
    }
}

fn item(n: u64) -> ItemId {
    ItemId {
        definition: def(n),
        instantiation: u128::from(n),
    }
}

fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    let shape = match kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
        _ => JsShape::Plain,
    };
    let mut js = JsFacts::plain(id);
    js.is_indirect = size == 0;
    js.shape = shape;
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("non-zero align")),
        js,
    }
}

fn test_interns() -> Interns {
    let mut interns = Interns::new();
    let none_s = interns.intern_str("None");
    let some_s = interns.intern_str("Some");
    let f0_s = interns.intern_str("_0");
    let vec_field = interns.intern_str("vec");
    let buf_field = interns.intern_str("buf");
    let s_name = interns.intern_str("MyStruct");
    let str_name = interns.intern_str("String");
    let vec_name = interns.intern_str("Vec");

    interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));

    let mut u8_desc = base_desc(
        U8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    u8_desc.js.byte_element = true;
    interns.intern_type(u8_desc);

    interns.intern_type(base_desc(
        I32,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));
    interns.intern_type(base_desc(
        USIZE,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));

    let mut str_desc = base_desc(STR, TypeKind::Str, 0);
    str_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
    str_desc.js.is_indirect = true;
    interns.intern_type(str_desc);

    let mut ref_str = base_desc(
        REF_STR,
        TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        8,
    );
    ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
    interns.intern_type(ref_str);

    let mut ptr_u8 = base_desc(
        PTR_U8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        4,
    );
    ptr_u8.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(ptr_u8);

    let mut ptr_i32 = base_desc(
        PTR_I32,
        TypeKind::RawPointer {
            pointee: I32,
            mutable: true,
        },
        4,
    );
    ptr_i32.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(ptr_i32);

    let mut dyn_desc = base_desc(
        DYN_TRAIT,
        TypeKind::Dynamic {
            principal: Some(crate::jir::semantic::TraitRefKey::non_generic(TRAIT_DEF)),
            auto: Vec::new(),
        },
        0,
    );
    dyn_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
    dyn_desc.js.is_indirect = true;
    interns.intern_type(dyn_desc);

    let mut ref_dyn = base_desc(
        REF_DYN_TRAIT,
        TypeKind::Reference {
            pointee: DYN_TRAIT,
            mutable: false,
        },
        8,
    );
    ref_dyn.js.shape = JsShape::Pointer(PointerForm::FatDyn);
    interns.intern_type(ref_dyn);

    let mut enum_desc = base_desc(
        ENUM_TY,
        TypeKind::Adt {
            def: def(11),
            args: vec![I32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_s,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_s,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_s),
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
        },
        8,
    );
    enum_desc.js.is_indirect = true;
    enum_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(enum_desc);

    let mut vec_desc = base_desc(
        VEC_TY,
        TypeKind::Adt {
            def: def(13),
            args: vec![U8],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vec_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(buf_field),
                    ty: PTR_U8,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
    );
    vec_desc.js.is_indirect = true;
    interns.intern_type(vec_desc);

    let mut string_desc = base_desc(
        STRING_TY,
        TypeKind::Adt {
            def: def(12),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: str_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(vec_field),
                    ty: VEC_TY,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
    );
    string_desc.js.is_indirect = true;
    interns.intern_type(string_desc);

    let mut struct_desc = base_desc(
        STRUCT_TY,
        TypeKind::Adt {
            def: def(14),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0_s),
                    ty: I32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
    );
    struct_desc.js.is_indirect = true;
    interns.intern_type(struct_desc);

    let mut ref_struct = base_desc(
        REF_STRUCT,
        TypeKind::Reference {
            pointee: STRUCT_TY,
            mutable: false,
        },
        4,
    );
    ref_struct.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(ref_struct);

    let mut ptr_struct = base_desc(
        PTR_STRUCT,
        TypeKind::RawPointer {
            pointee: STRUCT_TY,
            mutable: false,
        },
        4,
    );
    ptr_struct.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(ptr_struct);

    interns
}

fn place(local: u32, ty: TypeId) -> Place {
    Place {
        local: LocalId(local),
        projection: Vec::new(),
        ty,
    }
}

fn copy(local: u32, ty: TypeId) -> Operand {
    Operand {
        ty,
        kind: OperandKind::Copy(place(local, ty)),
    }
}

fn const_i32(bits: u128) -> Operand {
    Operand {
        ty: I32,
        kind: OperandKind::Constant(Constant::Scalar {
            bits,
            width: IntWidth::W32,
        }),
    }
}

fn mk_fn(
    semantic: BodySemantic,
    args: Vec<TypeId>,
    result: TypeId,
    inline: InlineHint,
    extra_locals: Vec<TypeId>,
    blocks: Vec<BasicBlock>,
) -> Body {
    let param_count = args.len() as u16;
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
    for ty in extra_locals {
        locals.push(Local {
            role: LocalRole::Temporary,
            ty,
        });
    }
    Body::Function(FnBody {
        item: item(1),
        semantic,
        signature: Signature {
            arguments: args,
            result,
            abi: AbiSignature {
                parameters: param_count,
                inline,
                ..AbiSignature::default()
            },
        },
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(blocks),
    })
}

#[test]
fn pure_leaf_function_and_postcard_round_trip() {
    let interns = test_interns();
    let body = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::Always,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::StorageLive(LocalId(1)),
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, I32),
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy(1, I32),
                            right: const_i32(1),
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Nop,
                },
            ],
            terminator: Terminator::Return,
        }],
    );
    let thin = ThinSummary::of(&body, &interns);
    assert_eq!(thin.format(), THIN_SUMMARY_FORMAT);
    assert!(thin.is_current_format());
    assert_eq!(thin.flags, ThinFlags::IS_PURE_LEAF);
    assert_eq!(thin.inline_hint(), InlineHint::Always);
    assert_eq!(thin.block_count(), 1);
    assert_eq!(thin.op_count(), 2);
    assert_eq!(thin.param_count(), 1);
    assert!(thin.est_bytes > 0);
    assert!(thin.call_edges().is_empty());
    assert!(thin.dyn_disqualified_traits().is_empty());
    assert!(thin.enum_escape_types().is_empty());
    assert_eq!(thin.as_vtable(), None);
    assert!(!thin.is_static());
    assert_eq!(thin.drop_glue_ty(), None);

    let encoded = postcard::to_allocvec(&thin).expect("serialize ThinSummary");
    let decoded: ThinSummary = postcard::from_bytes(&encoded).expect("deserialize ThinSummary");
    assert_eq!(decoded, thin);
}

#[test]
fn panic_hook_flags_and_stale_format_rejection() {
    let interns = test_interns();
    let install = mk_fn(
        BodySemantic::Standard(StandardOperation::PanicHookInstall),
        Vec::new(),
        UNIT,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }],
    );
    let install_thin = ThinSummary::of(&install, &interns);
    assert!(install_thin
        .flags
        .contains(ThinFlags::IS_PANIC_HOOK_INSTALL));
    assert!(!install_thin
        .flags
        .contains(ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK));

    let has_hook = mk_fn(
        BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
        Vec::new(),
        I32,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }],
    );
    let has_hook_thin = ThinSummary::of(&has_hook, &interns);
    assert!(has_hook_thin
        .flags
        .contains(ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK));
    assert!(!has_hook_thin
        .flags
        .contains(ThinFlags::IS_PANIC_HOOK_INSTALL));

    let mut summary = ItemSummary::synthetic_available(JsName::new("hook$h1".to_owned()), None)
        .with_thin(Some(install_thin.clone()));
    assert_eq!(summary.thin(), Some(&install_thin));
    assert_eq!(summary.raw_thin(), Some(&install_thin));

    let stale = install_thin.with_format(THIN_SUMMARY_FORMAT.saturating_sub(1));
    assert!(!stale.is_current_format());
    summary.set_thin(Some(stale.clone()));
    assert_eq!(summary.thin(), None, "stale thin summary must be hidden");
    assert_eq!(summary.thin_mut(), None);
    assert_eq!(summary.raw_thin(), Some(&stale));
}

#[test]
fn loop_detection_and_const_arg_masks_merge_call_edges() {
    let mut interns = test_interns();
    let callee_a = interns.intern_str("alpha$h1");
    let callee_b = interns.intern_str("beta$h2");
    let body = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::None,
        Vec::new(),
        vec![
            // bb0 (pre-header, not in loop): calls beta(arg0, const 1) -> bb1
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(2),
                        link_name: callee_b,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy(1, I32), const_i32(1)],
                    destination: place(0, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb1 (loop header): switches to bb2 (body) or bb3 (exit)
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: copy(0, I32),
                    targets: vec![(0, BlockId(3))],
                    otherwise: BlockId(2),
                },
            },
            // bb2 (loop body): calls alpha(const 7, arg0) and loops back to bb1
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(3),
                        link_name: callee_a,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![const_i32(7), copy(1, I32)],
                    destination: place(0, I32),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb3 (exit): calls alpha(arg0, const 9) -> bb4
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(3),
                        link_name: callee_a,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy(1, I32), const_i32(9)],
                    destination: place(0, I32),
                    target: Some(BlockId(4)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb4: return
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
            // bb5 (dead unreachable block): must not affect summary
            BasicBlock {
                cleanup: true,
                statements: Vec::new(),
                terminator: Terminator::UnwindResume,
            },
        ],
    );

    let thin = ThinSummary::of(&body, &interns);
    assert_eq!(thin.block_count(), 5, "unreachable bb5 excluded");
    assert!(!thin.flags.contains(ThinFlags::HAS_CLEANUP));
    assert!(thin.flags.contains(ThinFlags::MAY_THROW));
    assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
    assert!(!thin.flags.contains(ThinFlags::IS_DIVERGING));
    assert_eq!(
        thin.call_edges(),
        &[
            ThinCallEdge {
                callee: JsName::new("alpha$h1".to_owned()),
                in_loop: true,
                const_arg_mask: 0b11,
                call_count: 2,
            },
            ThinCallEdge {
                callee: JsName::new("beta$h2".to_owned()),
                in_loop: false,
                const_arg_mask: 0b10,
                call_count: 1,
            },
        ]
    );
}

#[test]
fn cleanup_panic_and_diverging_flags() {
    let mut interns = test_interns();
    let panic_err = interns.intern_str("js_panic_error");
    let body = mk_fn(
        BodySemantic::PanicImpl,
        vec![REF_STR],
        UNIT,
        InlineHint::Never,
        Vec::new(),
        vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Runtime {
                        member: panic_err,
                        sysroot: true,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy(1, REF_STR)],
                    destination: place(0, UNIT),
                    target: None,
                    unwind: Unwind::Cleanup(BlockId(1)),
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: true,
                statements: Vec::new(),
                terminator: Terminator::UnwindResume,
            },
        ],
    );
    let thin = ThinSummary::of(&body, &interns);
    assert!(thin.flags.contains(ThinFlags::HAS_CLEANUP));
    assert!(thin.flags.contains(ThinFlags::MAY_THROW));
    assert!(thin.flags.contains(ThinFlags::USES_JS_PANIC_ERROR));
    assert!(thin.flags.contains(ThinFlags::IS_DIVERGING));
    assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
    assert_eq!(thin.inline_hint(), InlineHint::Never);
}

#[test]
fn raw_alloc_byte_deref_str_prov_int_to_ptr_and_type_id_flags() {
    let mut interns = test_interns();
    let alloc_sym = interns.intern_str("__rust_alloc");
    let type_id_intr = interns.intern_str("type_id");
    let body = mk_fn(
        BodySemantic::Ordinary,
        vec![USIZE, PTR_I32, PTR_U8],
        PTR_U8,
        InlineHint::None,
        vec![PTR_U8, USIZE],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    // Cast *mut i32 -> *const u8 (PtrToPtr => box + raw byte deref)
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(4, PTR_U8),
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: copy(2, PTR_I32),
                                result: PTR_U8,
                            },
                        },
                    },
                    // Expose provenance on byte-ptr parameter (ptr -> usize => HAS_STR_PROV_SINK)
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(5, USIZE),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: copy(3, PTR_U8),
                                result: USIZE,
                            },
                        },
                    },
                    // With exposed provenance (usize -> *const u8 => HAS_INT_TO_PTR)
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, PTR_U8),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerWithExposedProvenance,
                                value: copy(1, USIZE),
                                result: PTR_U8,
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Foreign {
                        definition: def(50),
                        symbol: alloc_sym,
                    },
                    semantic: CallSemantic::GlobalAllocator,
                    arguments: vec![copy(1, USIZE)],
                    destination: place(0, PTR_U8),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: type_id_intr,
                        types: vec![I32],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: Vec::new(),
                    destination: place(5, USIZE),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );

    let thin = ThinSummary::of(&body, &interns);
    assert!(thin.flags.contains(ThinFlags::HAS_GLOBAL_ALLOC));
    assert!(thin.flags.contains(ThinFlags::HAS_NON_RC_ALLOC));
    assert!(thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
    assert!(thin.flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF));
    assert!(thin.flags.contains(ThinFlags::HAS_STR_PROV_SINK));
    assert!(thin.flags.contains(ThinFlags::HAS_INT_TO_PTR));
    assert!(thin.flags.contains(ThinFlags::HAS_TYPE_ID));
}

#[test]
fn container_internals_cha_disqualification_enum_escape_and_drop_glue() {
    let mut interns = test_interns();
    let host_block = interns.intern_bytes(b"return 0;");
    let body = mk_fn(
        BodySemantic::DropGlue {
            ty: ENUM_TY,
            loop_bound: DropGlueLoop::General,
        },
        vec![STRING_TY, REF_DYN_TRAIT, ENUM_TY, STRUCT_TY],
        UNIT,
        InlineHint::None,
        vec![PTR_U8, REF_DYN_TRAIT, PTR_STRUCT],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    // Field projection into String.vec.buf => touches both String & Vec internals
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(5, PTR_U8),
                            value: Rvalue::Use(Operand {
                                ty: PTR_U8,
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: vec![
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: VEC_TY,
                                        },
                                        Projection::Field {
                                            field: FieldIdx(0),
                                            ty: PTR_U8,
                                        },
                                    ],
                                    ty: PTR_U8,
                                }),
                            }),
                        },
                    },
                    // DynUpcast disqualifies TRAIT_DEF
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(6, REF_DYN_TRAIT),
                            value: Rvalue::Cast {
                                kind: CastKind::DynUpcast { slot: Some(3) },
                                value: copy(2, REF_DYN_TRAIT),
                                result: REF_DYN_TRAIT,
                            },
                        },
                    },
                    // RawPointer to indirect struct => HAS_BOX_OR_UNSIZE
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(7, PTR_STRUCT),
                            value: Rvalue::RawPointer {
                                kind: RawPointerKind::Const,
                                place: place(4, STRUCT_TY),
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    semantic: CallSemantic::Host(HostPayload::Block(host_block)),
                    arguments: vec![copy(3, ENUM_TY)],
                    destination: place(0, UNIT),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );

    let thin = ThinSummary::of(&body, &interns);
    assert!(thin.flags.contains(ThinFlags::TOUCHES_STRING_INTERNALS));
    assert!(thin.flags.contains(ThinFlags::TOUCHES_VEC_INTERNALS));
    assert!(thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
    assert!(thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
    assert!(thin.flags.contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL));
    assert_eq!(thin.dyn_disqualified_traits(), &[TRAIT_DEF]);
    assert_eq!(thin.enum_escape_types(), &[ENUM_TY]);
    assert_eq!(thin.drop_glue_ty(), Some(ENUM_TY));
}

#[test]
fn vtable_and_static_summaries() {
    let mut interns = test_interns();
    let method_a = interns.intern_str("impl_a$h1");
    let super_vt = interns.intern_str("super_vt$h2");
    let vt_body = Body::Vtable(VtableBody {
        item: item(10),
        concrete: STRUCT_TY,
        trait_ref: Some(crate::jir::semantic::TraitRefKey::non_generic(TRAIT_DEF)),
        drop_in_place: None,
        size: 4,
        align: NonZeroU64::new(4).expect("non-zero"),
        methods: vec![
            VtableMethod::Method(DirectItemRef {
                item: item(11),
                link_name: method_a,
            }),
            VtableMethod::Vacant,
            VtableMethod::TraitVPtr(super_vt),
        ],
    });
    let vt_thin = ThinSummary::of(&vt_body, &interns);
    assert!(vt_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
    assert_eq!(vt_thin.as_fn(), None);
    assert!(!vt_thin.is_static());
    assert_eq!(
        vt_thin.as_vtable(),
        Some(&ThinVtableFact {
            concrete: STRUCT_TY,
            trait_ref: Some(crate::jir::semantic::TraitRefKey::non_generic(TRAIT_DEF)),
            methods: vec![Some(JsName::new("impl_a$h1".to_owned())), None, None],
        })
    );

    let static_body = Body::Static(StaticBody {
        item: item(20),
        ty: REF_DYN_TRAIT,
        init: ConstTree::Dyn {
            data: Box::new(ConstTree::Global {
                target: GlobalReference::Function(DirectItemRef {
                    item: item(11),
                    link_name: method_a,
                }),
                offset: 0,
            }),
            concrete: STRUCT_TY,
            vtable: super_vt,
        },
        mutable: false,
    });
    let static_thin = ThinSummary::of(&static_body, &interns);
    assert!(static_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
    assert!(static_thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
    assert!(static_thin.is_static());
    assert_eq!(static_thin.as_vtable(), None);
    assert_eq!(static_thin.as_fn(), None);
}

#[test]
fn store_through_clears_pure_leaf() {
    let interns = test_interns();
    let body = mk_fn(
        BodySemantic::Ordinary,
        vec![PTR_I32],
        UNIT,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(1),
                        projection: vec![Projection::Deref],
                        ty: I32,
                    },
                    value: Rvalue::Use(const_i32(42)),
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    let thin = ThinSummary::of(&body, &interns);
    assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
    assert!(!thin.flags.contains(ThinFlags::IS_DIVERGING));
}

#[test]
fn normalization_noise_and_irreducible_cycles_are_canonical() {
    let mut interns = test_interns();
    let callee = interns.intern_str("cycle_callee$h1");
    let direct = DirectItemRef {
        item: item(9),
        link_name: callee,
    };

    // Irreducible cycle: bb0 -> Switch(bb1, bb2), bb1 -> Call(callee) -> bb2,
    // bb2 -> Switch(bb3, bb1), bb3 -> Return.
    let plain = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::Hint,
        Vec::new(),
        vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: copy(1, I32),
                    targets: vec![(0, BlockId(1))],
                    otherwise: BlockId(2),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(direct),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![const_i32(3)],
                    destination: place(0, I32),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: copy(0, I32),
                    targets: vec![(0, BlockId(3))],
                    otherwise: BlockId(1),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );

    // Same CFG with storage markers, nops, dead cleanup block at bb1, and renumbered blocks.
    let noisy = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::Hint,
        vec![I32],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::StorageLive(LocalId(2)),
                    },
                    Statement {
                        kind: StatementKind::Nop,
                    },
                ],
                terminator: Terminator::Switch {
                    discriminant: copy(1, I32),
                    targets: vec![(0, BlockId(3))],
                    otherwise: BlockId(2),
                },
            },
            BasicBlock {
                cleanup: true,
                statements: Vec::new(),
                terminator: Terminator::UnwindResume,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::StorageDead(LocalId(2)),
                }],
                terminator: Terminator::Switch {
                    discriminant: copy(0, I32),
                    targets: vec![(0, BlockId(4))],
                    otherwise: BlockId(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Nop,
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(direct),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![const_i32(3)],
                    destination: place(0, I32),
                    target: Some(BlockId(2)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );

    let plain_thin = ThinSummary::of(&plain, &interns);
    let noisy_thin = ThinSummary::of(&noisy, &interns);
    assert_eq!(plain_thin, noisy_thin);
    assert_eq!(plain_thin.call_edges().len(), 1);
    assert!(
        plain_thin.call_edges()[0].in_loop,
        "call inside irreducible cycle must be marked in_loop"
    );
}

#[test]
fn js_export_host_box_dangling_and_const_type_id() {
    let mut interns = test_interns();
    let box_new_sec = interns.intern_str("mires.host.boxnew");
    let helper_link = interns.intern_str("box_marker$h1");

    // Small dangling constant (< 4096) does not set HAS_INT_TO_PTR.
    let dangling = mk_fn(
        BodySemantic::Ordinary,
        Vec::new(),
        PTR_U8,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: place(0, PTR_U8),
                    value: Rvalue::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        value: Operand {
                            ty: USIZE,
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 4,
                                width: IntWidth::W32,
                            }),
                        },
                        result: PTR_U8,
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    let dangling_thin = ThinSummary::of(&dangling, &interns);
    assert!(!dangling_thin.flags.contains(ThinFlags::HAS_INT_TO_PTR));

    // JsExport boundary + HostIntrinsic::BoxNew + ConstTree::Global(Type)
    let exported = mk_fn(
        BodySemantic::JsExport,
        vec![REF_DYN_TRAIT],
        ENUM_TY,
        InlineHint::None,
        vec![USIZE],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(2, USIZE),
                        value: Rvalue::Use(Operand {
                            ty: USIZE,
                            kind: OperandKind::Constant(Constant::Memory(ConstTree::Global {
                                target: GlobalReference::Type(I32),
                                offset: 0,
                            })),
                        }),
                    },
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(30),
                        link_name: helper_link,
                    }),
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: box_new_sec,
                        def: def(30),
                        helpers: Vec::new(),
                    }),
                    arguments: Vec::new(),
                    destination: place(0, ENUM_TY),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );
    let exp_thin = ThinSummary::of(&exported, &interns);
    assert!(exp_thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
    assert!(exp_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
    assert!(exp_thin.flags.contains(ThinFlags::HAS_TYPE_ID));
    assert_eq!(exp_thin.dyn_disqualified_traits(), &[TRAIT_DEF]);
    assert_eq!(exp_thin.enum_escape_types(), &[ENUM_TY]);

    // ThinFlags operations
    let mut flags = ThinFlags::empty();
    assert!(flags.is_empty());
    assert_eq!(flags.bits(), 0);
    flags.insert(ThinFlags::HAS_CLEANUP);
    let both = flags.union(ThinFlags::MAY_THROW);
    assert!(both.contains(ThinFlags::HAS_CLEANUP));
    assert!(both.contains(ThinFlags::MAY_THROW));
    assert!(!both.is_empty());
}

struct StrProvTestWorld {
    interns: Interns,
    ref_string: TypeId,
    ptr_string: TypeId,
    ref_slice_u8: TypeId,
    ptr_slice_u8: TypeId,
    ptr_str: TypeId,
    ptr_unit: TypeId,
    ptr_ref_str: TypeId,
    ref_ref_slice_u8: TypeId,
    struct_with_string: TypeId,
    ptr_struct_with_string: TypeId,
    ref_slice_struct_with_string: TypeId,
    ref_vec_struct_with_string: TypeId,
    ref_vec_string: TypeId,
    ref_vec_ref_str: TypeId,
    tup_usize_usize: TypeId,
    tup_ref_str: TypeId,
    arr_u8_4: TypeId,
    nonnull_u8: TypeId,
    nonnull_struct: TypeId,
    ref_slice_string: TypeId,
    missing_ty: TypeId,
}

impl StrProvTestWorld {
    fn new() -> Self {
        const REF_STRING: TypeId = TypeId(101);
        const PTR_STRING: TypeId = TypeId(102);
        const SLICE_U8: TypeId = TypeId(103);
        const REF_SLICE_U8: TypeId = TypeId(104);
        const PTR_SLICE_U8: TypeId = TypeId(105);
        const PTR_STR: TypeId = TypeId(106);
        const PTR_UNIT: TypeId = TypeId(107);
        const PTR_REF_STR: TypeId = TypeId(108);
        const REF_REF_SLICE_U8: TypeId = TypeId(109);
        const STRUCT_WITH_STRING: TypeId = TypeId(110);
        const PTR_STRUCT_WITH_STRING: TypeId = TypeId(111);
        const SLICE_STRUCT_WITH_STRING: TypeId = TypeId(112);
        const REF_SLICE_STRUCT_WITH_STRING: TypeId = TypeId(113);
        const VEC_STRUCT_WITH_STRING: TypeId = TypeId(114);
        const REF_VEC_STRUCT_WITH_STRING: TypeId = TypeId(115);
        const VEC_STRING: TypeId = TypeId(116);
        const REF_VEC_STRING: TypeId = TypeId(117);
        const VEC_REF_STR: TypeId = TypeId(118);
        const REF_VEC_REF_STR: TypeId = TypeId(119);
        const TUP_USIZE_USIZE: TypeId = TypeId(120);
        const TUP_REF_STR: TypeId = TypeId(121);
        const ARR_U8_4: TypeId = TypeId(122);
        const NONNULL_U8: TypeId = TypeId(123);
        const NONNULL_STRUCT: TypeId = TypeId(124);
        const SLICE_STRING: TypeId = TypeId(125);
        const REF_SLICE_STRING: TypeId = TypeId(126);
        const MISSING_TY: TypeId = TypeId(9999);

        let mut interns = test_interns();
        let f_text = interns.intern_str("text");
        let f_buf = interns.intern_str("buf");
        let f_len = interns.intern_str("len");
        let sws_name = interns.intern_str("StructWithString");
        let vec_name = interns.intern_str("Vec");
        let nn_name = interns.intern_str("NonNull");

        let mk_ref = |id: TypeId, pointee: TypeId, form: PointerForm| {
            let mut d = base_desc(
                id,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                4,
            );
            d.js.shape = JsShape::Pointer(form);
            d
        };
        let mk_ptr = |id: TypeId, pointee: TypeId, form: PointerForm| {
            let mut d = base_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
                4,
            );
            d.js.shape = JsShape::Pointer(form);
            d
        };
        let mk_slice = |id: TypeId, elem: TypeId| {
            let mut d = base_desc(id, TypeKind::Slice(elem), 0);
            d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
            d.js.is_indirect = true;
            d
        };

        interns.intern_type(mk_ref(REF_STRING, STRING_TY, PointerForm::Thin));
        interns.intern_type(mk_ptr(PTR_STRING, STRING_TY, PointerForm::Slot));
        interns.intern_type(mk_slice(SLICE_U8, U8));
        interns.intern_type(mk_ref(REF_SLICE_U8, SLICE_U8, PointerForm::FatSlice));
        interns.intern_type(mk_ptr(PTR_SLICE_U8, SLICE_U8, PointerForm::FatSlice));
        interns.intern_type(mk_ptr(PTR_STR, STR, PointerForm::FatSlice));
        interns.intern_type(mk_ptr(PTR_UNIT, UNIT, PointerForm::Slot));
        interns.intern_type(mk_ptr(PTR_REF_STR, REF_STR, PointerForm::Slot));
        interns.intern_type(mk_ref(REF_REF_SLICE_U8, REF_SLICE_U8, PointerForm::Slot));

        let mut sws = base_desc(
            STRUCT_WITH_STRING,
            TypeKind::Adt {
                def: def(110),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sws_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_text),
                            ty: STRING_TY,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: USIZE,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            16,
        );
        sws.js.is_indirect = true;
        interns.intern_type(sws);
        interns.intern_type(mk_ptr(
            PTR_STRUCT_WITH_STRING,
            STRUCT_WITH_STRING,
            PointerForm::Slot,
        ));
        interns.intern_type(mk_slice(SLICE_STRUCT_WITH_STRING, STRUCT_WITH_STRING));
        interns.intern_type(mk_ref(
            REF_SLICE_STRUCT_WITH_STRING,
            SLICE_STRUCT_WITH_STRING,
            PointerForm::FatSlice,
        ));

        let mk_vec = |id: TypeId, hash: u64, elem: TypeId, ptr_elem: TypeId| {
            let mut d = base_desc(
                id,
                TypeKind::Adt {
                    def: def(hash),
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: vec_name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(f_buf),
                                ty: ptr_elem,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(f_len),
                                ty: USIZE,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                12,
            );
            d.js.is_indirect = true;
            d
        };
        interns.intern_type(mk_vec(
            VEC_STRUCT_WITH_STRING,
            114,
            STRUCT_WITH_STRING,
            PTR_STRUCT_WITH_STRING,
        ));
        interns.intern_type(mk_ref(
            REF_VEC_STRUCT_WITH_STRING,
            VEC_STRUCT_WITH_STRING,
            PointerForm::Thin,
        ));
        interns.intern_type(mk_vec(VEC_STRING, 116, STRING_TY, PTR_STRING));
        interns.intern_type(mk_ref(REF_VEC_STRING, VEC_STRING, PointerForm::Thin));
        interns.intern_type(mk_vec(VEC_REF_STR, 118, REF_STR, PTR_REF_STR));
        interns.intern_type(mk_ref(REF_VEC_REF_STR, VEC_REF_STR, PointerForm::Thin));

        interns.intern_type(base_desc(
            TUP_USIZE_USIZE,
            TypeKind::Tuple(vec![USIZE, USIZE]),
            8,
        ));
        interns.intern_type(base_desc(TUP_REF_STR, TypeKind::Tuple(vec![REF_STR]), 8));
        interns.intern_type(base_desc(
            ARR_U8_4,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        ));

        let mk_nonnull = |id: TypeId, hash: u64, inner_ptr: TypeId| {
            let mut d = base_desc(
                id,
                TypeKind::Adt {
                    def: def(hash),
                    args: vec![inner_ptr],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: nn_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner_ptr,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                4,
            );
            d.js.peeled = inner_ptr;
            d
        };
        interns.intern_type(mk_nonnull(NONNULL_U8, 123, PTR_U8));
        interns.intern_type(mk_nonnull(NONNULL_STRUCT, 124, PTR_STRUCT_WITH_STRING));
        interns.intern_type(mk_slice(SLICE_STRING, STRING_TY));
        interns.intern_type(mk_ref(
            REF_SLICE_STRING,
            SLICE_STRING,
            PointerForm::FatSlice,
        ));

        Self {
            interns,
            ref_string: REF_STRING,
            ptr_string: PTR_STRING,
            ref_slice_u8: REF_SLICE_U8,
            ptr_slice_u8: PTR_SLICE_U8,
            ptr_str: PTR_STR,
            ptr_unit: PTR_UNIT,
            ptr_ref_str: PTR_REF_STR,
            ref_ref_slice_u8: REF_REF_SLICE_U8,
            struct_with_string: STRUCT_WITH_STRING,
            ptr_struct_with_string: PTR_STRUCT_WITH_STRING,
            ref_slice_struct_with_string: REF_SLICE_STRUCT_WITH_STRING,
            ref_vec_struct_with_string: REF_VEC_STRUCT_WITH_STRING,
            ref_vec_string: REF_VEC_STRING,
            ref_vec_ref_str: REF_VEC_REF_STR,
            tup_usize_usize: TUP_USIZE_USIZE,
            tup_ref_str: TUP_REF_STR,
            arr_u8_4: ARR_U8_4,
            nonnull_u8: NONNULL_U8,
            nonnull_struct: NONNULL_STRUCT,
            ref_slice_string: REF_SLICE_STRING,
            missing_ty: MISSING_TY,
        }
    }

    fn has_sink_stmt(&self, args: Vec<TypeId>, res: TypeId, rvalue: Rvalue) -> bool {
        let body = mk_fn(
            BodySemantic::Ordinary,
            args,
            res,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, res),
                        value: rvalue,
                    },
                }],
                terminator: Terminator::Return,
            }],
        );
        ThinSummary::of(&body, &self.interns)
            .flags
            .contains(ThinFlags::HAS_STR_PROV_SINK)
    }

    fn has_sink_call(
        &self,
        callee: Callee,
        semantic: CallSemantic,
        arg_tys: Vec<TypeId>,
        res: TypeId,
    ) -> bool {
        let call_args: Vec<Operand> = arg_tys
            .iter()
            .enumerate()
            .map(|(i, &ty)| copy((i + 1) as u32, ty))
            .collect();
        let body = mk_fn(
            BodySemantic::Ordinary,
            arg_tys,
            res,
            InlineHint::None,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee,
                        semantic,
                        arguments: call_args,
                        destination: place(0, res),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );
        ThinSummary::of(&body, &self.interns)
            .flags
            .contains(ThinFlags::HAS_STR_PROV_SINK)
    }

    fn direct(&mut self, sym: &str) -> Callee {
        let link_name = self.interns.intern_str(sym);
        Callee::Direct(DirectItemRef {
            item: item(77),
            link_name,
        })
    }
}

#[test]
fn str_prov_sink_positive_cases_fail_closed() {
    let mut w = StrProvTestWorld::new();
    let sym_ptr_eq = w.direct("core$ptr$eq$h5");
    let sym_substr_range = w.direct("core$str$impl_str$substr_range$h6");
    let sym_new_pointer = w.direct("core$fmt$rt$Argument$new_pointer$h7");
    let sym_btree_insert = w.direct("alloc$collections$btree$set$BTreeSet$insert$h9");
    let intr_offset_from = w.interns.intern_str("ptr_offset_from");

    assert!(w.has_sink_call(
        sym_substr_range,
        CallSemantic::Ordinary,
        vec![REF_STR, REF_STR],
        w.tup_usize_usize,
    ));
    assert!(w.has_sink_call(
        sym_new_pointer,
        CallSemantic::Ordinary,
        vec![w.ref_ref_slice_u8],
        UNIT,
    ));
    // Passing `*const u8` / `NonNull<u8>` to a generic container/stdlib op (e.g. `BTreeSet::insert`).
    assert!(w.has_sink_call(
        sym_btree_insert.clone(),
        CallSemantic::Ordinary,
        vec![PTR_U8],
        UNIT,
    ));
    assert!(w.has_sink_call(
        sym_btree_insert,
        CallSemantic::Ordinary,
        vec![w.nonnull_u8],
        UNIT,
    ));

    for ptr_ty in [
        PTR_U8,
        w.ptr_str,
        w.ptr_unit,
        w.ptr_slice_u8,
        w.nonnull_u8,
        w.missing_ty,
    ] {
        assert!(
            w.has_sink_stmt(
                vec![ptr_ty],
                USIZE,
                Rvalue::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    value: copy(1, ptr_ty),
                    result: USIZE,
                },
            ),
            "PointerExposeProvenance on {ptr_ty:?} must set HAS_STR_PROV_SINK"
        );
        assert!(
            w.has_sink_call(
                sym_ptr_eq.clone(),
                CallSemantic::Ordinary,
                vec![ptr_ty, ptr_ty],
                I32,
            ),
            "ptr::eq on {ptr_ty:?} must set HAS_STR_PROV_SINK"
        );
    }

    // Non-null raw pointer comparison on `*const u8`, `*const str`, `*const ()`.
    for ptr_ty in [PTR_U8, w.ptr_str, w.ptr_unit, w.ptr_slice_u8] {
        assert!(
            w.has_sink_stmt(
                vec![ptr_ty, ptr_ty],
                I32,
                Rvalue::Binary {
                    op: BinaryOp::Eq,
                    left: copy(1, ptr_ty),
                    right: copy(2, ptr_ty),
                },
            ),
            "non-null BinaryOp::Eq on {ptr_ty:?} must set HAS_STR_PROV_SINK"
        );
    }

    // PtrToPtr smuggling `*const u8 -> *const StructWithString` and `*const () -> *const StructWithString`.
    assert!(w.has_sink_stmt(
        vec![PTR_U8],
        w.ptr_struct_with_string,
        Rvalue::Cast {
            kind: CastKind::PtrToPtr,
            value: copy(1, PTR_U8),
            result: w.ptr_struct_with_string,
        },
    ));
    assert!(w.has_sink_stmt(
        vec![w.ptr_unit],
        w.ptr_struct_with_string,
        Rvalue::Cast {
            kind: CastKind::PtrToPtr,
            value: copy(1, w.ptr_unit),
            result: w.ptr_struct_with_string,
        },
    ));

    // Transmute `&str -> (usize, usize)` and `(&str,) -> (usize, usize)`.
    assert!(w.has_sink_stmt(
        vec![REF_STR],
        w.tup_usize_usize,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, REF_STR),
            result: w.tup_usize_usize,
        },
    ));
    assert!(w.has_sink_stmt(
        vec![w.tup_ref_str],
        w.tup_usize_usize,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, w.tup_ref_str),
            result: w.tup_usize_usize,
        },
    ));

    // ptr_offset_from intrinsic on `*const u8`.
    assert!(w.has_sink_call(
        Callee::Intrinsic {
            name: intr_offset_from,
            types: vec![U8],
            fallback: None,
        },
        CallSemantic::Ordinary,
        vec![PTR_U8, PTR_U8],
        USIZE,
    ));

    // Indirect / virtual call passing `*const u8`.
    let fn_ptr_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
        inputs: vec![PTR_U8],
        output: UNIT,
        abi: crate::jir::types::SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let fn_ptr_ty = TypeId(150);
    w.interns
        .types
        .insert(base_desc(fn_ptr_ty, TypeKind::FnPtr { sig: fn_ptr_sig }, 8));
    assert!(w.has_sink_call(
        Callee::Indirect {
            function: Box::new(copy(2, fn_ptr_ty)),
            signature: fn_ptr_ty,
        },
        CallSemantic::Ordinary,
        vec![PTR_U8, fn_ptr_ty],
        UNIT,
    ));
    assert!(w.has_sink_call(
        Callee::Virtual {
            slot: 3,
            receiver: PTR_U8,
        },
        CallSemantic::Ordinary,
        vec![PTR_U8],
        UNIT,
    ));

    // PointerCoercion of `FnDef(<*const u8 as Pointer>::fmt)` (inlined `write!(w, "{:p}", p)`).
    let ref_ptr_u8 = TypeId(151);
    w.interns.types.insert(base_desc(
        ref_ptr_u8,
        TypeKind::Reference {
            pointee: PTR_U8,
            mutable: false,
        },
        8,
    ));
    let ptr_fmt_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
        inputs: vec![ref_ptr_u8],
        output: UNIT,
        abi: crate::jir::types::SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let ptr_fmt_name = w.interns.intern_str("core$fmt$impl_0_fmt$h1");
    let ptr_fmt_fndef = TypeId(152);
    w.interns.types.insert(base_desc(
        ptr_fmt_fndef,
        TypeKind::FnDef {
            def: def(91),
            sig: ptr_fmt_sig,
            instance: Some(DirectItemRef {
                item: item(91),
                link_name: ptr_fmt_name,
            }),
        },
        0,
    ));
    assert!(w.has_sink_stmt(
        vec![ptr_fmt_fndef],
        fn_ptr_ty,
        Rvalue::Cast {
            kind: CastKind::PointerCoercion,
            value: copy(1, ptr_fmt_fndef),
            result: fn_ptr_ty,
        },
    ));
}

#[test]
fn str_prov_sink_mixed_phi_and_fndef_fail_closed() {
    let w = StrProvTestWorld::new();
    // Mixed control-flow join: branch 1 casts `*const Struct -> *const ()`, branch 2 casts
    // `*const u8 -> *const ()`; exposing provenance on the joined `*const ()` must fail closed.
    let mixed_body = mk_fn(
        BodySemantic::Ordinary,
        vec![I32, w.ptr_struct_with_string, PTR_U8],
        USIZE,
        InlineHint::None,
        vec![w.ptr_unit],
        vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: copy(1, I32),
                    targets: vec![(0, BlockId(1))],
                    otherwise: BlockId(2),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(4, w.ptr_unit),
                        value: Rvalue::Cast {
                            kind: CastKind::PtrToPtr,
                            value: copy(2, w.ptr_struct_with_string),
                            result: w.ptr_unit,
                        },
                    },
                }],
                terminator: Terminator::Goto(BlockId(3)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(4, w.ptr_unit),
                        value: Rvalue::Cast {
                            kind: CastKind::PtrToPtr,
                            value: copy(3, PTR_U8),
                            result: w.ptr_unit,
                        },
                    },
                }],
                terminator: Terminator::Goto(BlockId(3)),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, USIZE),
                        value: Rvalue::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            value: copy(4, w.ptr_unit),
                            result: USIZE,
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
        ],
    );
    assert!(
        ThinSummary::of(&mixed_body, &w.interns)
            .flags
            .contains(ThinFlags::HAS_STR_PROV_SINK),
        "mixed `*const Struct` + `*const u8` -> `*const ()` -> `usize` must fail closed"
    );
}

#[test]
fn str_prov_sink_negative_cases_ignore_non_byte_pointers() {
    let mut w = StrProvTestWorld::new();
    let sym_vec_as_ptr = w.direct("alloc$vec$Vec$as_ptr$h4");
    let sym_slice_as_ptr = w.direct("core$slice$impl$as_ptr$h3");
    let sym_str_as_ptr = w.direct("core$str$impl_str$as_ptr$h1");
    let sym_slice_from_ref = w.direct("core$slice$from_ref$h8");
    let sym_nonnull_new = w.direct("core$ptr$non_null$impl_0_new_unchecked$h1");

    // Vec<StructWithString>::as_ptr, [StructWithString]::as_ptr, Vec<String>::as_ptr,
    // Vec<&str>::as_ptr, str::as_ptr (extraction alone), NonNull::new_unchecked.
    assert!(!w.has_sink_call(
        sym_vec_as_ptr.clone(),
        CallSemantic::Ordinary,
        vec![w.ref_vec_struct_with_string],
        w.ptr_struct_with_string,
    ));
    assert!(!w.has_sink_call(
        sym_slice_as_ptr.clone(),
        CallSemantic::Ordinary,
        vec![w.ref_slice_struct_with_string],
        w.ptr_struct_with_string,
    ));
    assert!(!w.has_sink_call(
        sym_vec_as_ptr.clone(),
        CallSemantic::Ordinary,
        vec![w.ref_vec_string],
        w.ptr_string,
    ));
    assert!(!w.has_sink_call(
        sym_vec_as_ptr,
        CallSemantic::Ordinary,
        vec![w.ref_vec_ref_str],
        w.ptr_ref_str,
    ));
    assert!(!w.has_sink_call(
        sym_slice_from_ref,
        CallSemantic::Ordinary,
        vec![w.ref_string],
        w.ref_slice_string,
    ));
    assert!(!w.has_sink_call(
        sym_str_as_ptr,
        CallSemantic::Ordinary,
        vec![REF_STR],
        PTR_U8,
    ));
    assert!(!w.has_sink_call(
        sym_nonnull_new,
        CallSemantic::Ordinary,
        vec![PTR_U8],
        w.nonnull_u8,
    ));

    // Inlined `Arguments::from_str`: `&raw const *s` (`*const str`) -> `*const u8` (`PtrToPtr`),
    // `RawParts` (`slice::from_raw_parts`), and `BinaryOp::Offset` on `*const u8`.
    assert!(!w.has_sink_stmt(
        vec![w.ptr_str],
        PTR_U8,
        Rvalue::Cast {
            kind: CastKind::PtrToPtr,
            value: copy(1, w.ptr_str),
            result: PTR_U8,
        },
    ));
    assert!(!w.has_sink_stmt(
        vec![REF_STR],
        w.ptr_str,
        Rvalue::RawPointer {
            kind: RawPointerKind::Const,
            place: Place {
                local: LocalId(1),
                projection: vec![Projection::Deref],
                ty: STR,
            },
        },
    ));
    assert!(!w.has_sink_call(
        sym_slice_as_ptr,
        CallSemantic::RawParts,
        vec![PTR_U8, USIZE],
        w.ref_slice_u8,
    ));
    assert!(!w.has_sink_stmt(
        vec![PTR_U8, USIZE],
        PTR_U8,
        Rvalue::Binary {
            op: BinaryOp::Offset,
            left: copy(1, PTR_U8),
            right: copy(2, USIZE),
        },
    ));

    // Null pointer comparison `p == 0 as *const u8`.
    assert!(!w.has_sink_stmt(
        vec![PTR_U8],
        I32,
        Rvalue::Binary {
            op: BinaryOp::Eq,
            left: copy(1, PTR_U8),
            right: Operand {
                ty: PTR_U8,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: 0,
                    width: IntWidth::W64,
                }),
            },
        },
    ));

    // Debug-mode `Box<StructWithString>` alignment check: `*const StructWithString -> *const () -> usize`
    // (even if the exposed address is passed to `panic_misaligned_pointer_dereference`!).
    let panic_misalign = w.direct("core$panicking$panic_misaligned_pointer_dereference$h1");
    let debug_align_body = mk_fn(
        BodySemantic::Ordinary,
        vec![w.ptr_struct_with_string],
        UNIT,
        InlineHint::None,
        vec![w.ptr_unit, USIZE],
        vec![
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(2, w.ptr_unit),
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: copy(1, w.ptr_struct_with_string),
                                result: w.ptr_unit,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(3, USIZE),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: copy(2, w.ptr_unit),
                                result: USIZE,
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: panic_misalign,
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy(3, USIZE)],
                    destination: place(0, UNIT),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );
    assert!(
        !ThinSummary::of(&debug_align_body, &w.interns)
            .flags
            .contains(ThinFlags::HAS_STR_PROV_SINK),
        "debug alignment check on `*const Struct -> *const () -> usize` must NOT set HAS_STR_PROV_SINK"
    );
}

#[test]
fn str_prov_sink_negative_align_identity_transmute_and_downcast() {
    let mut w = StrProvTestWorld::new();
    // Pure small-alignment check `(p as usize) & 7` on `*const u8`.
    let small_align_body = mk_fn(
        BodySemantic::Ordinary,
        vec![PTR_U8],
        USIZE,
        InlineHint::None,
        vec![USIZE],
        vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: place(2, USIZE),
                        value: Rvalue::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            value: copy(1, PTR_U8),
                            result: USIZE,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, USIZE),
                        value: Rvalue::Binary {
                            op: BinaryOp::BitAnd,
                            left: copy(2, USIZE),
                            right: Operand {
                                ty: USIZE,
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 7,
                                    width: IntWidth::W64,
                                }),
                            },
                        },
                    },
                },
            ],
            terminator: Terminator::Return,
        }],
    );
    assert!(
        !ThinSummary::of(&small_align_body, &w.interns)
            .flags
            .contains(ThinFlags::HAS_STR_PROV_SINK),
        "pure small-alignment mask `(p as usize) & 7` must NOT set HAS_STR_PROV_SINK"
    );

    // PointerCoercion of `FnDef(<&str as Display>::fmt)` (inlined `write!(w, "{}", s)`).
    let ref_ref_str = TypeId(153);
    w.interns.types.insert(base_desc(
        ref_ref_str,
        TypeKind::Reference {
            pointee: REF_STR,
            mutable: false,
        },
        8,
    ));
    let disp_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
        inputs: vec![ref_ref_str],
        output: UNIT,
        abi: crate::jir::types::SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let disp_name = w.interns.intern_str("core$fmt$impl_82_fmt$h1");
    let disp_fndef = TypeId(154);
    w.interns.types.insert(base_desc(
        disp_fndef,
        TypeKind::FnDef {
            def: def(92),
            sig: disp_sig,
            instance: Some(DirectItemRef {
                item: item(92),
                link_name: disp_name,
            }),
        },
        0,
    ));
    let disp_fnptr = TypeId(155);
    w.interns
        .types
        .insert(base_desc(disp_fnptr, TypeKind::FnPtr { sig: disp_sig }, 8));
    assert!(!w.has_sink_stmt(
        vec![disp_fndef],
        disp_fnptr,
        Rvalue::Cast {
            kind: CastKind::PointerCoercion,
            value: copy(1, disp_fndef),
            result: disp_fnptr,
        },
    ));
}

#[test]
fn str_prov_sink_negative_non_str_ptrs_and_identity_transmutes() {
    let mut w = StrProvTestWorld::new();
    let sym_slice_as_ptr = w.direct("core$slice$impl$as_ptr$h3");
    let sym_ptr_eq = w.direct("core$ptr$eq$h5");
    let intr_offset_from = w.interns.intern_str("ptr_offset_from");

    for non_str_ptr in [
        PTR_STRUCT,
        w.ptr_struct_with_string,
        w.ptr_string,
        w.ptr_ref_str,
        w.nonnull_struct,
    ] {
        assert!(
            !w.has_sink_stmt(
                vec![non_str_ptr, USIZE],
                non_str_ptr,
                Rvalue::Binary {
                    op: BinaryOp::Offset,
                    left: copy(1, non_str_ptr),
                    right: copy(2, USIZE),
                },
            ),
            "BinaryOp::Offset on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
        );
        assert!(
            !w.has_sink_stmt(
                vec![non_str_ptr, non_str_ptr],
                I32,
                Rvalue::Binary {
                    op: BinaryOp::Eq,
                    left: copy(1, non_str_ptr),
                    right: copy(2, non_str_ptr),
                },
            ),
            "BinaryOp::Eq on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
        );
        assert!(
            !w.has_sink_stmt(
                vec![non_str_ptr],
                USIZE,
                Rvalue::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    value: copy(1, non_str_ptr),
                    result: USIZE,
                },
            ),
            "PointerExposeProvenance on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
        );
        assert!(
            !w.has_sink_call(
                sym_ptr_eq.clone(),
                CallSemantic::Ordinary,
                vec![non_str_ptr, non_str_ptr],
                I32,
            ),
            "ptr::eq on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
        );
    }

    // RawParts on [StructWithString].
    assert!(!w.has_sink_call(
        sym_slice_as_ptr,
        CallSemantic::RawParts,
        vec![w.ptr_struct_with_string, USIZE],
        w.ref_slice_struct_with_string,
    ));

    // ptr_offset_from intrinsic on `*const StructWithString`.
    assert!(!w.has_sink_call(
        Callee::Intrinsic {
            name: intr_offset_from,
            types: vec![w.struct_with_string],
            fallback: None,
        },
        CallSemantic::Ordinary,
        vec![w.ptr_struct_with_string, w.ptr_struct_with_string],
        USIZE,
    ));

    // Transmutes unrelated to `&str` provenance (`[u8; 4] -> i32`, `*const MyStruct -> usize`).
    assert!(!w.has_sink_stmt(
        vec![w.arr_u8_4],
        I32,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, w.arr_u8_4),
            result: I32,
        },
    ));
    assert!(!w.has_sink_stmt(
        vec![w.ptr_struct_with_string],
        USIZE,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, w.ptr_struct_with_string),
            result: USIZE,
        },
    ));

    // Identity transmutes: `T -> [T; 1]` and `[MaybeUninit<T>; 3] -> [T; 3]`.
    let arr_sws_1 = TypeId(156);
    w.interns.types.insert(base_desc(
        arr_sws_1,
        TypeKind::Array {
            element: w.struct_with_string,
            length: 1,
        },
        24,
    ));
    assert!(!w.has_sink_stmt(
        vec![w.struct_with_string],
        arr_sws_1,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, w.struct_with_string),
            result: arr_sws_1,
        },
    ));
    let f_uninit = w.interns.intern_str("uninit");
    let f_value = w.interns.intern_str("value");
    let mu_name = w.interns.intern_str("MaybeUninit");
    let maybe_uninit_sws = TypeId(157);
    w.interns.types.insert(base_desc(
        maybe_uninit_sws,
        TypeKind::Adt {
            def: def(93),
            args: vec![w.struct_with_string],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: mu_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_uninit),
                        ty: UNIT,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: w.struct_with_string,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        24,
    ));
    let arr_uninit_3 = TypeId(158);
    w.interns.types.insert(base_desc(
        arr_uninit_3,
        TypeKind::Array {
            element: maybe_uninit_sws,
            length: 3,
        },
        72,
    ));
    let arr_sws_3 = TypeId(159);
    w.interns.types.insert(base_desc(
        arr_sws_3,
        TypeKind::Array {
            element: w.struct_with_string,
            length: 3,
        },
        72,
    ));
    assert!(!w.has_sink_stmt(
        vec![arr_uninit_3],
        arr_sws_3,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, arr_uninit_3),
            result: arr_sws_3,
        },
    ));

    // Safe `Box<dyn Trait>` argument to a direct call must NOT be mistaken for a raw byte ptr.
    let box_name = w.interns.intern_str("Box");
    let mut box_dyn = base_desc(
        TypeId(160),
        TypeKind::Adt {
            def: def(94),
            args: vec![DYN_TRAIT],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: box_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        16,
    );
    box_dyn.js.peeled = w.ptr_unit;
    w.interns.types.insert(box_dyn);
    let sym_resume = w.direct("std$panicking$resume_unwind$h1");
    assert!(!w.has_sink_call(sym_resume, CallSemantic::Ordinary, vec![TypeId(160)], UNIT,));

    // `Any::downcast_ref::<&str>`: `PtrToPtr(*const dyn Trait -> *const &str)` is clean,
    // while `PtrToPtr(*const dyn Trait -> *const StructWithString)` still fails closed.
    let ptr_dyn = TypeId(161);
    w.interns.types.insert(base_desc(
        ptr_dyn,
        TypeKind::RawPointer {
            pointee: DYN_TRAIT,
            mutable: false,
        },
        16,
    ));
    assert!(!w.has_sink_stmt(
        vec![ptr_dyn],
        w.ptr_ref_str,
        Rvalue::Cast {
            kind: CastKind::PtrToPtr,
            value: copy(1, ptr_dyn),
            result: w.ptr_ref_str,
        },
    ));
    assert!(w.has_sink_stmt(
        vec![ptr_dyn],
        w.ptr_struct_with_string,
        Rvalue::Cast {
            kind: CastKind::PtrToPtr,
            value: copy(1, ptr_dyn),
            result: w.ptr_struct_with_string,
        },
    ));

    // Soundness guard: transmuting a by-value struct containing `String` to `(usize, usize)`
    // MUST still set `HAS_STR_PROV_SINK` even though `direct_ty_may_be_str_or_byte_ptr` is false.
    assert!(w.has_sink_stmt(
        vec![w.struct_with_string],
        w.tup_usize_usize,
        Rvalue::Cast {
            kind: CastKind::Transmute,
            value: copy(1, w.struct_with_string),
            result: w.tup_usize_usize,
        },
    ));
}

#[test]
fn canonical_type_and_origin_hashes_round_trip_and_ignore_cgu_numbering() {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::item::{write_object, ItemKind, JirItem, JsItem, JsItemPayload, JsName, Linkage};
    use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
    use crate::jir::types::{
        ExportFieldDefault, ExportFieldPolicy, ExportSchema, SigAbi, SigDescriptor, VariantIdx,
    };

    const NODE_TY: TypeId = TypeId(200);
    const PTR_NODE_TY: TypeId = TypeId(201);
    const FN_PTR_TY: TypeId = TypeId(202);

    let build_cgu = |extra_padding: bool| {
        let mut interns = Interns::new();
        if extra_padding {
            // Shift every CGU-local StrId, SigId, SourceFactId, and unrelated TypeId.
            for idx in 0..7 {
                interns.intern_str(&format!("unrelated_cgu_padding_str_{idx}"));
            }
            let bogus_file = interns.intern_str("unrelated.rs");
            interns.intern_source_fact(SourceFact {
                file: bogus_file,
                line: 999,
                col: 1,
            });
            interns.intern_sig(SigDescriptor {
                inputs: vec![U8],
                output: U8,
                abi: SigAbi::C,
                track_caller: true,
                unwind: true,
            });
            interns.intern_type(base_desc(TypeId(999), TypeKind::Bool, 1));
        }

        interns.intern_type(base_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        let node_name = interns.intern_str("Node");
        let val_name = interns.intern_str("val");
        let next_name = interns.intern_str("next");
        let renamed_val = interns.intern_str("wireVal");
        interns.intern_type(base_desc(
            NODE_TY,
            TypeKind::Adt {
                def: def(200),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: node_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(val_name),
                            ty: I32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(next_name),
                            ty: PTR_NODE_TY,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
        ));
        interns.intern_type(base_desc(
            PTR_NODE_TY,
            TypeKind::RawPointer {
                pointee: NODE_TY,
                mutable: false,
            },
            4,
        ));
        let sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![PTR_NODE_TY],
            output: I32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(base_desc(FN_PTR_TY, TypeKind::FnPtr { sig: sig_id }, 4));
        let schema = ExportSchema::try_new(
            Vec::new(),
            vec![(
                VariantIdx(0),
                FieldIdx(0),
                ExportFieldPolicy::Wire {
                    rename: Some(renamed_val),
                    default: ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            )],
        )
        .expect("valid schema");
        interns.export_schemas.insert(NODE_TY, schema);

        let file_id = interns.intern_str("src/node.rs");
        let fact_fn = interns.intern_source_fact(SourceFact {
            file: file_id,
            line: 12,
            col: 5,
        });
        let arg_local = interns.intern_str("cb");
        let item_path = interns.intern_str("demo::use_node");

        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![FN_PTR_TY],
            I32,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, I32),
                        value: Rvalue::Use(const_i32(42)),
                    },
                }],
                terminator: Terminator::Return,
            }],
        );
        let origins = OriginTable {
            origins: IndexVec::from(vec![
                Origin {
                    kind: OriginKind::Statement,
                    source: Some(fact_fn),
                    local_name: None,
                    inline_stack: Vec::new(),
                },
                Origin {
                    kind: OriginKind::Local,
                    source: None,
                    local_name: None,
                    inline_stack: Vec::new(),
                },
                Origin {
                    kind: OriginKind::Argument,
                    source: Some(fact_fn),
                    local_name: Some(arg_local),
                    inline_stack: Vec::new(),
                },
            ]),
            statements: vec![OriginId(0)],
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(1), OriginId(2)]),
            item_path,
            root: Some(fact_fn),
        };

        let mut items = Vec::new();
        if extra_padding {
            // Extra item pushed before target shifts S4 origin blob byte offset.
            let pad_path = interns.intern_str("demo::pad");
            let pad_body = mk_fn(
                BodySemantic::Ordinary,
                Vec::new(),
                I32,
                InlineHint::None,
                Vec::new(),
                vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }],
            );
            items.push(JsItem::new_jir(
                JsName::new("pad_item".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "demo::pad".to_owned(),
                JsItemPayload::encoded(JirItem {
                    body: pad_body,
                    origins: OriginTable::empty(pad_path),
                }),
            ));
        }
        items.push(JsItem::new_jir(
            JsName::new("use_node".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "demo::use_node".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        ));
        let bytes = write_object(
            &items,
            "demo",
            &crate::item::ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let raw = crate::object::read(&bytes)
            .expect("read object")
            .expect("mires object");
        raw.records
            .into_iter()
            .find(|r| r.summary.key.link_name.as_str() == "use_node")
            .expect("target record")
            .summary
    };

    let sum_a = build_cgu(false);
    let sum_b = build_cgu(true);
    let thin_a = sum_a.thin().expect("thin summary A");
    let thin_b = sum_b.thin().expect("thin summary B");

    assert!(thin_a.has_canonical_hashes());
    assert_ne!(thin_a.types_hash, Hash128::default());
    assert_ne!(thin_a.origin_locals_hash, Hash128::default());
    assert_ne!(thin_a.origin_full_hash, Hash128::default());
    assert_ne!(
        sum_a.origin_blob().map(|b| b.offset),
        sum_b.origin_blob().map(|b| b.offset),
        "S4 origin byte offset must differ between CGU A and CGU B"
    );
    assert_eq!(thin_a.types_hash, thin_b.types_hash);
    assert_eq!(thin_a.origin_locals_hash, thin_b.origin_locals_hash);
    assert_eq!(thin_a.origin_full_hash, thin_b.origin_full_hash);

    // Postcard round-trip preserves all three canonical hashes and flags.
    let encoded = postcard::to_allocvec(thin_a).expect("encode ThinSummary");
    let decoded: ThinSummary = postcard::from_bytes(&encoded).expect("decode ThinSummary");
    assert_eq!(&decoded, thin_a);
}

#[test]
fn canonical_hashes_track_type_schema_sig_and_origin_mutations() {
    use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
    use crate::jir::types::{
        ExportFieldDefault, ExportFieldPolicy, ExportSchema, SigAbi, SigDescriptor, VariantIdx,
    };

    const S_TY: TypeId = TypeId(210);
    const FP_TY: TypeId = TypeId(211);

    let make = |field_name: &str,
                size: u64,
                wire_rename: &str,
                sig_unwind: bool,
                local_name: &str,
                line: u32| {
        let mut interns = Interns::new();
        interns.intern_type(base_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        let s_name = interns.intern_str("Boxed");
        let f_name = interns.intern_str(field_name);
        let r_name = interns.intern_str(wire_rename);
        interns.intern_type(base_desc(
            S_TY,
            TypeKind::Adt {
                def: def(210),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_name),
                        ty: I32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            size,
        ));
        let sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![S_TY],
            output: I32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: sig_unwind,
        });
        interns.intern_type(base_desc(FP_TY, TypeKind::FnPtr { sig: sig_id }, 4));
        interns.export_schemas.insert(
            S_TY,
            ExportSchema::try_new(
                Vec::new(),
                vec![(
                    VariantIdx(0),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(r_name),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                )],
            )
            .expect("valid schema"),
        );

        let file = interns.intern_str("src/lib.rs");
        let fact = interns.intern_source_fact(SourceFact { file, line, col: 1 });
        let lname = interns.intern_str(local_name);
        let item_path = interns.intern_str("demo::f");
        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![FP_TY],
            I32,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }],
        );
        let origins = OriginTable {
            origins: IndexVec::from(vec![
                Origin {
                    kind: OriginKind::Local,
                    source: Some(fact),
                    local_name: None,
                    inline_stack: Vec::new(),
                },
                Origin {
                    kind: OriginKind::Argument,
                    source: Some(fact),
                    local_name: Some(lname),
                    inline_stack: Vec::new(),
                },
            ]),
            statements: Vec::new(),
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0), OriginId(1)]),
            item_path,
            root: Some(fact),
        };
        ThinSummary::of_with_origins(&body, Some(&origins), &interns)
    };

    let base = make("x", 4, "wireX", false, "arg_a", 10);
    let field_diff = make("y", 4, "wireX", false, "arg_a", 10);
    let layout_diff = make("x", 8, "wireX", false, "arg_a", 10);
    let schema_diff = make("x", 4, "wireY", false, "arg_a", 10);
    let sig_diff = make("x", 4, "wireX", true, "arg_a", 10);
    let line_diff = make("x", 4, "wireX", false, "arg_a", 42);
    let local_diff = make("x", 4, "wireX", false, "arg_b", 10);

    assert_ne!(base.types_hash, field_diff.types_hash);
    assert_ne!(base.types_hash, layout_diff.types_hash);
    assert_ne!(base.types_hash, schema_diff.types_hash);
    assert_ne!(base.types_hash, sig_diff.types_hash);

    // Line-only shift mutates `origin_full_hash` while keeping `origin_locals_hash` stable.
    assert_eq!(base.types_hash, line_diff.types_hash);
    assert_eq!(base.origin_locals_hash, line_diff.origin_locals_hash);
    assert_ne!(base.origin_full_hash, line_diff.origin_full_hash);

    // Local rename mutates both `origin_locals_hash` and `origin_full_hash`.
    assert_eq!(base.types_hash, local_diff.types_hash);
    assert_ne!(base.origin_locals_hash, local_diff.origin_locals_hash);
    assert_ne!(base.origin_full_hash, local_diff.origin_full_hash);

    // Omitting `OriginTable` yields zero origin hashes and non-zero `types_hash`.
    let interns = test_interns();
    let plain_body = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }],
    );
    let no_origins = ThinSummary::of(&plain_body, &interns);
    assert_ne!(no_origins.types_hash, Hash128::default());
    assert_eq!(no_origins.origin_locals_hash, Hash128::default());
    assert_eq!(no_origins.origin_full_hash, Hash128::default());
}

#[test]
fn may_read_origin_spans_tracks_zombies_casts_and_untracked_spans() {
    use crate::jir::origin::SourceFact;
    use crate::jir::semantic::AssertMessage;

    let mut interns = test_interns();
    let file = interns.intern_str("src/main.rs");
    let site = interns.intern_source_fact(SourceFact {
        file,
        line: 5,
        col: 1,
    });
    let caller_loc_name = interns.intern_str("caller_location");
    let block_bytes = interns.intern_bytes(b"return 1;");

    // 1. Plain arithmetic function -> false.
    let plain = mk_fn(
        BodySemantic::Ordinary,
        vec![I32],
        I32,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: place(0, I32),
                    value: Rvalue::Use(copy(1, I32)),
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    assert!(!ThinSummary::of_with_origins(&plain, None, &interns)
        .flags
        .contains(ThinFlags::MAY_READ_ORIGIN_SPANS));
    // Producer zombie metadata -> true.
    let mut cache = TypeDescHashCache::new();
    assert!(
        ThinSummary::of_with_origins_cached(&plain, None, &interns, true, &mut cache)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS)
    );

    // 2. Tracked `CallerLocation::Site` assert -> false; untracked `CallerLocation::None` -> true.
    let assert_fn = |track_caller: CallerLocation| {
        mk_fn(
            BodySemantic::Ordinary,
            vec![I32],
            UNIT,
            InlineHint::None,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Assert {
                        condition: copy(1, I32),
                        expected: true,
                        message: AssertMessage::DivisionByZero(const_i32(0)),
                        target: BlockId(1),
                        unwind: Unwind::Unreachable,
                        track_caller,
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        )
    };
    assert!(
        !ThinSummary::of(&assert_fn(CallerLocation::Site(site)), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS)
    );
    assert!(ThinSummary::of(&assert_fn(CallerLocation::None), &interns)
        .flags
        .contains(ThinFlags::MAY_READ_ORIGIN_SPANS));

    // 3. Untracked `caller_location` intrinsic -> true; tracked `Site` -> false.
    let caller_loc_fn = |track_caller: CallerLocation| {
        mk_fn(
            BodySemantic::Ordinary,
            Vec::new(),
            PTR_U8,
            InlineHint::None,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Intrinsic {
                            name: caller_loc_name,
                            types: Vec::new(),
                            fallback: None,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: place(0, PTR_U8),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        )
    };
    assert!(
        !ThinSummary::of(&caller_loc_fn(CallerLocation::Site(site)), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS)
    );
    assert!(
        ThinSummary::of(&caller_loc_fn(CallerLocation::None), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS)
    );

    // 4. `CastKind::PtrToPtr` (covers `align_to` / cast zombies), `Transmute`, and `HostPayload::Block`.
    let cast_fn = |kind: CastKind| {
        mk_fn(
            BodySemantic::Ordinary,
            vec![PTR_U8],
            PTR_I32,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, PTR_I32),
                        value: Rvalue::Cast {
                            kind,
                            value: copy(1, PTR_U8),
                            result: PTR_I32,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }],
        )
    };
    assert!(ThinSummary::of(&cast_fn(CastKind::PtrToPtr), &interns)
        .flags
        .contains(ThinFlags::MAY_READ_ORIGIN_SPANS));
    assert!(ThinSummary::of(&cast_fn(CastKind::Transmute), &interns)
        .flags
        .contains(ThinFlags::MAY_READ_ORIGIN_SPANS));

    let host_block = mk_fn(
        BodySemantic::Ordinary,
        Vec::new(),
        UNIT,
        InlineHint::None,
        Vec::new(),
        vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Host(HostPayload::Block(block_bytes)),
                    arguments: Vec::new(),
                    destination: place(0, UNIT),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );
    assert!(ThinSummary::of(&host_block, &interns)
        .flags
        .contains(ThinFlags::MAY_READ_ORIGIN_SPANS));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "regression test exercises all three MAY_READ_ORIGIN_SPANS failure modes in one fixture"
)]
fn thin_summary_may_read_origin_spans_covers_fallible_intrinsics_raw_parts_and_nested_dst() {
    use crate::jir::interns::StrId;
    use crate::jir::semantic::AggregateKind;
    use crate::jir::types::{FieldIdx, TransparentField};

    let mut interns = test_interns();
    let const_eval_sel = interns.intern_str("const_eval_select");
    let type_id_eq = interns.intern_str("type_id_eq");
    let min_align_of = interns.intern_str("min_align_of");
    let size_of = interns.intern_str("size_of");
    let align_of = interns.intern_str("align_of");
    let raw_parts_sym = interns.intern_str("slice_from_raw_parts");

    // 1. Intrinsics that can emit `cx.zombie` (`const_eval_select`, `type_id_eq`, `min_align_of`)
    //    must set `MAY_READ_ORIGIN_SPANS`, while sized `size_of`/`align_of` stay clear.
    let intr_fn = |name: StrId, types: Vec<TypeId>| {
        mk_fn(
            BodySemantic::Ordinary,
            Vec::new(),
            USIZE,
            InlineHint::None,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Intrinsic {
                            name,
                            types,
                            fallback: None,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: place(0, USIZE),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        )
    };
    for (label, sym, tys) in [
        ("const_eval_select", const_eval_sel, vec![]),
        ("type_id_eq", type_id_eq, vec![]),
        ("min_align_of", min_align_of, vec![USIZE]),
    ] {
        assert!(
            ThinSummary::of(&intr_fn(sym, tys), &interns)
                .flags
                .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
            "intrinsic `{label}` can hit cx.zombie and must set MAY_READ_ORIGIN_SPANS"
        );
    }
    for (label, sym) in [("size_of", size_of), ("align_of", align_of)] {
        assert!(
            !ThinSummary::of(&intr_fn(sym, vec![USIZE]), &interns)
                .flags
                .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
            "sized intrinsic `{label}` must stay infallible (no MAY_READ_ORIGIN_SPANS)"
        );
    }

    // 2. `AggregateKind::RawPointer` and `CallSemantic::RawParts` call `cast_pointer_at` ->
    //    `zombie` / `is_slice_align_to_origin` and must set `MAY_READ_ORIGIN_SPANS`.
    let raw_ptr_agg = mk_fn(
        BodySemantic::Ordinary,
        vec![PTR_U8, USIZE],
        PTR_U8,
        InlineHint::None,
        Vec::new(),
        vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: place(0, PTR_U8),
                    value: Rvalue::Aggregate {
                        kind: AggregateKind::RawPointer {
                            pointee: U8,
                            mutable: false,
                        },
                        result: PTR_U8,
                        operands: vec![copy(1, PTR_U8), copy(2, USIZE)],
                    },
                },
            }],
            terminator: Terminator::Return,
        }],
    );
    assert!(
        ThinSummary::of(&raw_ptr_agg, &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
        "AggregateKind::RawPointer must set MAY_READ_ORIGIN_SPANS"
    );

    let raw_parts_call = mk_fn(
        BodySemantic::Ordinary,
        vec![PTR_U8, USIZE],
        PTR_U8,
        InlineHint::None,
        Vec::new(),
        vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: item(77),
                        link_name: raw_parts_sym,
                    }),
                    semantic: CallSemantic::RawParts,
                    arguments: vec![copy(1, PTR_U8), copy(2, USIZE)],
                    destination: place(0, PTR_U8),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
    );
    assert!(
        ThinSummary::of(&raw_parts_call, &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
        "CallSemantic::RawParts must set MAY_READ_ORIGIN_SPANS"
    );

    // 3. Nested DST `Projection::Deref`: `Outer<Inner<Foreign>>` must walk to the leaf unsized
    //    tail and set `MAY_READ_ORIGIN_SPANS`, whereas `Outer<Inner<[u8]>>` and `Outer<Inner<str>>`
    //    have supported leaf tails and must leave `MAY_READ_ORIGIN_SPANS` clear.
    const FOREIGN_TY: TypeId = TypeId(401);
    const INNER_FOREIGN: TypeId = TypeId(402);
    const OUTER_FOREIGN: TypeId = TypeId(403);
    const REF_OUTER_FOREIGN: TypeId = TypeId(404);
    const SLICE_U8_TY: TypeId = TypeId(405);
    const INNER_SLICE: TypeId = TypeId(406);
    const OUTER_SLICE: TypeId = TypeId(407);
    const REF_OUTER_SLICE: TypeId = TypeId(408);
    const INNER_STR: TypeId = TypeId(409);
    const OUTER_STR: TypeId = TypeId(410);
    const REF_OUTER_STR: TypeId = TypeId(411);

    let f_head = interns.intern_str("head");
    let f_tail = interns.intern_str("tail");
    let inner_name = interns.intern_str("Inner");
    let outer_name = interns.intern_str("Outer");

    let mut foreign_desc = base_desc(FOREIGN_TY, TypeKind::Foreign(def(401)), 0);
    foreign_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
    foreign_desc.js.is_indirect = true;
    interns.intern_type(foreign_desc);

    let mut slice_desc = base_desc(SLICE_U8_TY, TypeKind::Slice(U8), 0);
    slice_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
    slice_desc.js.is_indirect = true;
    interns.intern_type(slice_desc);

    let mk_dst_wrapper = |id: TypeId, def_hash: u64, name: StrId, tail_ty: TypeId| {
        let mut d = base_desc(
            id,
            TypeKind::Adt {
                def: def(def_hash),
                args: vec![tail_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_head),
                            ty: U8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_tail),
                            ty: tail_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            0,
        );
        d.layout = LayoutFacts::unsized_layout(4, NonZeroU64::new(4).unwrap());
        d.js.is_indirect = true;
        d.js.shape = JsShape::UnsizedTail(TransparentField {
            field: FieldIdx(1),
            ty: tail_ty,
        });
        d
    };
    let mk_fat_tail_ref = |id: TypeId, pointee: TypeId| {
        let mut d = base_desc(
            id,
            TypeKind::Reference {
                pointee,
                mutable: false,
            },
            8,
        );
        d.js.shape = JsShape::Pointer(PointerForm::FatTail);
        d
    };

    interns.intern_type(mk_dst_wrapper(INNER_FOREIGN, 402, inner_name, FOREIGN_TY));
    interns.intern_type(mk_dst_wrapper(
        OUTER_FOREIGN,
        403,
        outer_name,
        INNER_FOREIGN,
    ));
    interns.intern_type(mk_fat_tail_ref(REF_OUTER_FOREIGN, OUTER_FOREIGN));

    interns.intern_type(mk_dst_wrapper(INNER_SLICE, 406, inner_name, SLICE_U8_TY));
    interns.intern_type(mk_dst_wrapper(OUTER_SLICE, 407, outer_name, INNER_SLICE));
    interns.intern_type(mk_fat_tail_ref(REF_OUTER_SLICE, OUTER_SLICE));

    interns.intern_type(mk_dst_wrapper(INNER_STR, 409, inner_name, STR));
    interns.intern_type(mk_dst_wrapper(OUTER_STR, 410, outer_name, INNER_STR));
    interns.intern_type(mk_fat_tail_ref(REF_OUTER_STR, OUTER_STR));

    let deref_dst_fn = |ref_ty: TypeId| {
        mk_fn(
            BodySemantic::Ordinary,
            vec![ref_ty],
            U8,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, U8),
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: vec![
                                    Projection::Deref,
                                    Projection::Field {
                                        field: FieldIdx(0),
                                        ty: U8,
                                    },
                                ],
                                ty: U8,
                            }),
                            ty: U8,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }],
        )
    };
    assert!(
        ThinSummary::of(&deref_dst_fn(REF_OUTER_FOREIGN), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
        "nested DST Outer<Inner<Foreign>> deref must set MAY_READ_ORIGIN_SPANS"
    );
    assert!(
        !ThinSummary::of(&deref_dst_fn(REF_OUTER_SLICE), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
        "nested DST Outer<Inner<[u8]>> deref has supported leaf tail"
    );
    assert!(
        !ThinSummary::of(&deref_dst_fn(REF_OUTER_STR), &interns)
            .flags
            .contains(ThinFlags::MAY_READ_ORIGIN_SPANS),
        "nested DST Outer<Inner<str>> deref has supported leaf tail"
    );
}
